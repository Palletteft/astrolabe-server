"""Task function registry — register async callables by key for the scheduler to invoke.

All registered task functions must accept a single ``payload`` argument
(``dict | None``) so the scheduler can forward ``task_payload`` from the DB row.
"""
from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Dict, Optional

logger = logging.getLogger(__name__)

TaskFunc = Callable[[Optional[Dict[str, Any]]], Awaitable]

_registry: dict[str, tuple[TaskFunc, str]] = {}


def register_task(key: str, *, description: str = ""):
    """Decorator to register an async function as a schedulable task."""
    def decorator(func: TaskFunc):
        if key in _registry:
            logger.warning("Task function key %r registered twice — overwriting", key)
        _registry[key] = (func, description or func.__doc__ or "")
        return func
    return decorator


def get_task_function(key: str) -> TaskFunc | None:
    entry = _registry.get(key)
    return entry[0] if entry else None


def list_registered_functions() -> list[dict[str, str]]:
    return [{"key": k, "description": desc} for k, (_, desc) in sorted(_registry.items())]


# ---- built-in example tasks (imported for side-effect registration) ----

@register_task("example.hello_world", description="Simple test task that logs a message")
async def _hello_world(payload: Optional[Dict[str, Any]] = None):
    logger.info("Hello World — scheduled task executed successfully! payload=%s", payload)


@register_task("example.slow_task", description="Simulated long-running task (10s sleep)")
async def _slow_task(payload: Optional[Dict[str, Any]] = None):
    import asyncio
    await asyncio.sleep(10)
    logger.info("Slow task completed after 10 seconds")
