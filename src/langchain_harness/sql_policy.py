"""SQL policy gate: rewrite SQL so the WHERE ceiling is authored by policy.

The gate reviews the SQL argument of a generic SQL tool (e.g. a Databricks
query MCP) against the caller's entitlement scopes. Policy authoring lives in
``SqlPolicyConfig``: the protected tables, the policy column of each, and the
per-user entitlement values (from ``scope_url`` or ``dev_scopes``).

Pipeline: parse, require a single read-only SELECT, deny unknown functions,
deny any referenced table outside the user's scope, then inject an
``AND <policy_column> IN (...)`` conjunct for every protected table the query
reads. Conjuncts land on the nearest enclosing ``SELECT``, so CTE bodies and
derived subqueries are each covered where the table is actually read. Rewritten
SQL is built through the sqlglot AST — values are escaped by the renderer,
never string-formatted.

Fail closed: every parse failure, unknown construct, out-of-scope table, empty
scope, or unreachable scope service denies the query. Denial reasons are safe
to show the model (they name tables/operations, not internals); infra failures
use a generic message. No caching of scopes in v1: one fetch per gated tool
call, the named optimization for later.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_harness.config import SqlPolicyConfig

logger = logging.getLogger(__name__)


def _import_sqlglot() -> Any:
    """Import sqlglot lazily: a plain install may not have it."""
    try:
        import sqlglot
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "The SQL policy gate needs sqlglot. Install "
            "'langchain-harness[sql]' or 'sqlglot'."
        ) from exc
    return sqlglot


def _import_httpx() -> Any:
    """Import httpx lazily: needed only when ``scope_url`` is configured."""
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "The SQL policy scope service needs httpx. Install 'httpx' (it is "
            "included in the 'jwt' extra: pip install 'langchain-harness[jwt]')."
        ) from exc
    return httpx


class SqlPolicyGate:
    """Reviews one tool call's SQL against policy and the user's scopes."""

    def __init__(self, config: SqlPolicyConfig) -> None:
        self.config = config
        # Created lazily on the first scope fetch: dev_scopes-only deployments
        # never need httpx. One client per gate instance keeps its pool warm;
        # the instance dies with the user's agent, which releases it.
        self._client: Any = None

    def matches(self, tool_name: str) -> bool:
        return re.fullmatch(self.config.tool_pattern, tool_name) is not None

    async def review(
        self, user_id: str, tool: str, args: dict[str, Any]
    ) -> tuple[bool, str | None, dict[str, Any] | None]:
        """Return ``(allowed, reason, rewritten_args)``. Deny on every failure; never raises."""
        sqlglot = _import_sqlglot()
        exp = sqlglot.exp

        sql = args.get(self.config.sql_argument)
        if not isinstance(sql, str) or not sql.strip():
            return False, "query rejected: no SQL argument", None

        scope = await self._get_scope(user_id)
        if scope is None:
            # Fail closed. With scope_url the failure is infra-class and was
            # logged in _get_scope, so only a generic message reaches the
            # model; without it the user simply has no entitlement mapping.
            if self.config.scope_url is not None:
                return False, None, None
            return False, "no entitlement scope for user", None

        try:
            statements = sqlglot.parse(sql, read="databricks")
        except Exception:
            return False, "query could not be parsed", None
        # An empty statement parses as ``None`` (e.g. trailing semicolons on
        # an otherwise empty batch) and must count as "nothing to run".
        statements = [stmt for stmt in statements if stmt is not None]
        if not statements:
            return False, "query could not be parsed", None
        if len(statements) != 1:
            return False, "only a single statement is permitted", None
        stmt = statements[0]
        if not isinstance(stmt, (exp.Select, exp.Union)):
            return False, "only read-only SELECT statements are permitted", None

        # Defense in depth: the type check above is the front door, this walk
        # catches non-read operations nested anywhere (e.g. inside CTEs) and
        # vendor commands sqlglot models only as opaque nodes (USE/SET/CALL).
        non_read = (
            exp.Insert,
            exp.Update,
            exp.Delete,
            exp.Create,
            exp.Drop,
            exp.Alter,
            exp.Merge,
            exp.Command,
            exp.Transaction,
            exp.Use,
        )
        if next(stmt.find_all(*non_read), None) is not None:
            return False, "query contains a non-read operation", None
        if next(stmt.find_all(exp.Anonymous), None) is not None:
            # sqlglot cannot model this function (e.g. a table-valued
            # exfiltration helper), so its effects are unknown: fail closed.
            return False, "query contains an unsupported function", None

        cte_aliases = {cte.alias for cte in stmt.find_all(exp.CTE)}
        table_nodes = [
            node for node in stmt.find_all(exp.Table) if node.name not in cte_aliases
        ]
        for node in table_nodes:
            if node.name not in scope:
                return False, f"table '{node.name}' is not permitted", None

        injected_tables: list[str] = []
        for table_name, policy_column in self.config.protected_tables:
            nodes = [node for node in table_nodes if node.name == table_name]
            if not nodes:
                continue
            values = scope.get(table_name)
            if not values:
                # Empty scope on a protected table denies: it can never mean
                # unrestricted access.
                return False, f"no access to table '{table_name}'", None
            literals = [
                exp.Literal.string(v) if isinstance(v, str) else exp.Literal.number(v)
                for v in values
            ]
            for node in nodes:
                select_stmt = node.find_ancestor(exp.Select)
                if select_stmt is None:  # pragma: no cover - defensive
                    return False, None, None
                conjunct = exp.In(
                    this=exp.column(policy_column, table=node.alias_or_name),
                    expressions=literals,
                )
                # copy=False ANDs the conjunct into the statement tree itself;
                # sqlglot's default copy=True would return a detached clone and
                # silently drop the injection.
                select_stmt = select_stmt.where(conjunct, copy=False)
            injected_tables.append(table_name)

        rewritten = {**args, self.config.sql_argument: stmt.sql(dialect="databricks")}
        logger.info(
            "SQL policy gate: user %s tool %s: injected entitlement predicates "
            "for tables: %s",
            user_id,
            tool,
            ", ".join(sorted(injected_tables)) or "none",
        )
        return True, None, rewritten

    async def aclose(self) -> None:
        """Close the scope-service client, when one was created."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _get_scope(self, user_id: str) -> dict[str, tuple[Any, ...]] | None:
        """Return the user's table→values mapping, or ``None`` (fail closed).

        ``None`` covers both "no scope configured for this user" (dev_scopes
        path; the caller adds the specific denial) and infra failures
        (scope_url path; the caller keeps the message generic). Infra failures
        are logged here, once, with details.
        """
        if self.config.scope_url is None:
            wildcard: dict[str, tuple[Any, ...]] | None = None
            for user, tables in self.config.dev_scopes:
                if user == user_id:
                    return self._normalize_scope(tables)
                if user == "*" and wildcard is None:
                    # ``*`` grants the listed predicates to every unlisted
                    # user; an exact entry for the caller still wins.
                    wildcard = tables
            if wildcard is not None:
                return self._normalize_scope(wildcard)
            return None

        return await self._fetch_scope(user_id)

    def _normalize_scope(
        self, tables: dict[str, tuple[Any, ...]]
    ) -> dict[str, tuple[Any, ...]] | None:
        """Validate scope values are scalars; malformed data fails closed."""
        for values in tables.values():
            if not all(isinstance(v, (str, int, float)) for v in values):
                logger.warning("SQL policy gate: scope has non-scalar values; denying")
                return None
        return tables

    async def _fetch_scope(self, user_id: str) -> dict[str, tuple[Any, ...]] | None:
        """POST ``{"user_id": ...}`` to ``scope_url`` for the entitlement mapping.

        The service answers ``200`` with a JSON object mapping table names to
        arrays of scalar values. Anything else — status, transport, or shape —
        is a fail-closed denial.
        """
        if self._client is None:
            httpx = _import_httpx()
            self._client = httpx.AsyncClient(timeout=self.config.scope_timeout_seconds)
        try:
            response = await self._client.post(
                self.config.scope_url, json={"user_id": user_id}
            )
        except Exception as exc:  # noqa: BLE001 - connect/timeout/protocol all fail closed
            logger.warning(
                "SQL policy scope service unreachable at %s for user %s: %s",
                self.config.scope_url,
                user_id,
                exc,
            )
            return None

        if response.status_code != 200:
            logger.warning(
                "SQL policy scope service returned status %d for user %s",
                response.status_code,
                user_id,
            )
            return None

        try:
            body = response.json()
        except ValueError:
            logger.warning(
                "SQL policy scope service returned a non-JSON body for user %s",
                user_id,
            )
            return None
        if not isinstance(body, dict):
            logger.warning(
                "SQL policy scope service returned a non-object body for user %s",
                user_id,
            )
            return None

        normalized: dict[str, tuple[Any, ...]] = {}
        for table, values in body.items():
            if not isinstance(values, list) or not all(
                isinstance(v, (str, int, float)) for v in values
            ):
                logger.warning(
                    "SQL policy scope service returned malformed values for "
                    "user %s, table %s",
                    user_id,
                    table,
                )
                return None
            normalized[str(table)] = tuple(values)
        return normalized
