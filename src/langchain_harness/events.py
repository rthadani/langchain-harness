"""Shared streaming logic for REPL and SSE handlers.

Provides ``stream_turn_events`` — an async generator that yields normalized
event dicts from a deep agent's ``astream_events`` stream.  Both the REPL
runner and the SSE handler consume these events so they stay in sync.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, AsyncIterator
from uuid import uuid4

from langchain_core.messages import HumanMessage

from langchain_harness import prompts as _prompts
from langchain_harness.caching import _MAX_TOOL_TRACE_ENTRIES, bootstrap_prompt
from langchain_harness.context_middleware import HARNESS_REQUEST_CONTEXT_KEY
from langchain_harness.tracing import TurnMetricsHandler, app_version, record_metrics

logger = logging.getLogger(__name__)

COMPACT_PROMPT = _prompts.load("compact")


async def stream_turn_events(
    agent: Any,
    prompt: str,
    thread_id: str,
    *,
    user_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    cancel_outcome: str = "cancelled",
    metrics_path: Path | None = None,
    context: dict[str, Any] | None = None,
    answer_cache: Any | None = None,
    cache_scope: str | None = None,
    use_cache: bool = True,
) -> AsyncIterator[dict[str, Any]]:
    """Stream normalized events from a single agent turn.

    Yields dicts with ``type`` in:
    - ``cache`` — ``{"type": "cache", "mode": "bootstrap"}`` when an earlier
      turn is injected as a bootstrap reference
    - ``token`` — ``{"type": "token", "text": "..."}`` for text deltas
    - ``tool_start`` — ``{"type": "tool_start", "name": "...", "input": {...}}``
    - ``tool_end`` — ``{"type": "tool_end", "name": "...", "output": "..."}``
    - ``done`` — ``{"type": "done", "run_id": "..."}`` after the stream completes

    The turn is measured by a :class:`TurnMetricsHandler` callback, which logs one
    JSON line per turn on the ``langchain_harness.metrics`` logger. ``run_id`` is
    the root trace id for the turn; callers forward it so feedback can be joined
    to the turn later.

    When *metrics_path* is set, the turn is also appended to that JSONL sink, so
    a later process (``harness eval``) can read the metrics of this turn.

    When *answer_cache* and *cache_scope* are set and *use_cache* is true, a
    hit (exact or near match) injects the earlier turn's full work into the
    prompt as a bootstrap reference; the agent still runs and re-executes tools.
    """
    run_id = uuid4()
    handler = TurnMetricsHandler(run_id, thread_id, user_id)
    config: dict[str, Any] = {
        "configurable": {
            "thread_id": thread_id,
            **({HARNESS_REQUEST_CONTEXT_KEY: context} if context else {}),
        },
        "run_id": run_id,
        "run_name": "harness_turn",
        "callbacks": [handler],
        "tags": ["harness", *(tags or [])],
        "metadata": {
            **(metadata or {}),
            "thread_id": thread_id,
            "user_id": user_id,
            "app_version": app_version(),
        },
    }

    outcome = "ok"
    cache_enabled = bool(use_cache and answer_cache is not None and cache_scope)
    try:
        hit = None
        if cache_enabled:
            hit = await answer_cache.lookup(cache_scope, prompt)

        effective_prompt = prompt
        if hit is not None:
            handler.metrics.cache_mode = "bootstrap"
            effective_prompt = bootstrap_prompt(prompt, hit)
            yield {"type": "cache", "mode": "bootstrap"}

        messages = {"messages": [HumanMessage(content=effective_prompt)]}
        token_texts: list[str] = []
        tool_trace: list[dict[str, Any]] = []
        pending_tool_args: dict[Any, Any] = {}

        # Note: langchain pops ``run_id`` out of this dict, so never reuse it.
        async for event in agent.astream_events(
            messages,
            config,
            version="v2",
        ):
            kind = event.get("event")
            if kind == "on_chat_model_stream":
                node = event.get("metadata", {}).get("langgraph_node", "")
                if "SummarizationMiddleware" in node:
                    continue
                chunk = event.get("data", {}).get("chunk")
                content = getattr(chunk, "content", "")
                if content:
                    if isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "text":
                                text = block.get("text", "")
                                token_texts.append(text)
                                yield {"type": "token", "text": text}
                    else:
                        token_texts.append(content)
                        yield {"type": "token", "text": content}
            elif kind == "on_tool_start":
                data = event.get("data", {})
                input_data = data.get("input") if isinstance(data, dict) else None
                name = event.get("name", "unknown")
                if cache_enabled:
                    pending_tool_args[event.get("run_id") or name] = input_data
                yield {
                    "type": "tool_start",
                    "name": name,
                    "input": input_data,
                }
            elif kind == "on_tool_end":
                data = event.get("data", {})
                output = data.get("output") if isinstance(data, dict) else None
                text = _extract_tool_output_text(output)
                name = event.get("name", "unknown")
                if cache_enabled:
                    args = pending_tool_args.pop(event.get("run_id") or name, None)
                    if len(tool_trace) < _MAX_TOOL_TRACE_ENTRIES:
                        tool_trace.append({"name": name, "args": args, "result": text})
                yield {
                    "type": "tool_end",
                    "name": name,
                    "output": text,
                }

        yield {"type": "done", "run_id": str(run_id)}

        if cache_enabled:
            final = await _read_final_answer(agent, config)
            if not final:
                final = "".join(token_texts)
            await answer_cache.store(cache_scope, prompt, final, tool_trace=tool_trace)
    except asyncio.CancelledError:
        outcome = cancel_outcome
        raise
    except GeneratorExit:
        # Closing this generator early is a disconnect too, but GeneratorExit is
        # neither an Exception nor a CancelledError.
        outcome = cancel_outcome
        raise
    except Exception:
        outcome = "error"
        raise
    finally:
        # finish() is the only call that runs outside the callback manager's
        # exception guard, so a metrics failure must not mask the real error.
        try:
            record_metrics(handler.finish(outcome), metrics_path)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to record turn metrics", exc_info=True)


def _extract_tool_output_text(output: Any) -> str | None:
    """Extract a string representation of a tool's output, if present."""
    if output is None:
        return None
    content = getattr(output, "content", output)
    if isinstance(content, list):
        return "\n".join(str(block) for block in content)
    return str(content)


async def _read_final_answer(agent: Any, config: dict[str, Any]) -> str | None:
    """Return the last AI message text from agent state, if present. Never raises."""
    try:
        state = await agent.aget_state(config)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read final answer state: %s", exc)
        return None
    values = getattr(state, "values", None) or {}
    messages = values.get("messages", []) if isinstance(values, dict) else []
    for message in reversed(messages):
        if getattr(message, "type", None) != "ai":
            continue
        content = getattr(message, "content", "")
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    parts.append(block)
            content = "\n".join(parts)
        if content:
            return str(content)
    return None
