"""Self-check for container reuse across turns.

Bug being guarded: a chat that ran code execution once keeps a ``container_id``
metadata marker in its last assistant message. The pipe resent that id on every
later request, also when the request no longer carried the code execution tool
(one-shot Code Execution Toggle used up, ``CODE_EXECUTION`` valve off, ...), and
Anthropic answered ``400 Container identifier can only be provided when using
the code execution tool`` on every message of that chat.

Drives whole ``pipe()`` turns of the built artifact against a fake streaming
client (reused from ``test_cost_status.py``) and reads the request the pipe
sends. No OpenWebUI, no network.

Usage:
    python helpers/test_container_reuse.py [path/to/anthropic_pipe.py]
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cost_status as base  # noqa: E402

CONTAINER_ID = "container_011CtestContainerId"


async def run_turn(module, *, code_execution: bool, code_execution_valve: bool = False) -> Dict[str, Any]:
    """One turn on a chat whose last assistant message carries a container marker."""
    pipe = module.Pipe()
    pipe.valves = pipe.Valves(ANTHROPIC_API_KEY="sk-ant-test", CODE_EXECUTION=code_execution_valve)
    sent: List[Dict[str, Any]] = []
    events, snapshot = base.sdk_events(1000, 10)

    def stream(**request):
        sent.append(request)
        return base.FakeStream(events, snapshot)

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))
    client.with_options = lambda **_options: client
    pipe._build_anthropic_client = lambda *a, **k: client

    marker = pipe._create_metadata_marker("container_id", CONTAINER_ID, messagenum=2)
    metadata: Dict[str, Any] = {}
    if code_execution:
        metadata["activate_code_execution_tool"] = True

    async def emitter(_event: Dict[str, Any]) -> None:
        return None

    await pipe.pipe(
        body={
            "model": base.MODEL,
            "stream": True,
            "messages": [
                {"role": "user", "content": "Run some code."},
                {"role": "assistant", "content": f"Done.{marker}"},
                {"role": "user", "content": "Now just talk to me."},
            ],
        },
        __user__={"id": "u1", "valves": pipe.UserValves()},
        __event_emitter__=emitter,
        __metadata__=metadata,
        __request__=None,
    )
    return sent[0]


async def main() -> int:
    if len(sys.argv) > 1:
        base.ARTIFACT = Path(sys.argv[1]).resolve()
    module = base.load_module()

    r = await run_turn(module, code_execution=False)
    base.check(
        "no code execution tool: the old container id is not sent",
        "container" not in r,
        f"(container: {r.get('container')!r})",
    )
    base.check(
        "no code execution tool: the request has no code_execution tool",
        not any(t.get("name") == "code_execution" for t in r.get("tools") or []),
    )

    r = await run_turn(module, code_execution=True)
    base.check(
        "code execution tool present: the container is reused",
        r.get("container") == CONTAINER_ID,
        f"(container: {r.get('container')!r})",
    )
    base.check(
        "code execution tool present: the request carries the tool",
        any(t.get("name") == "code_execution" for t in r.get("tools") or []),
    )

    r = await run_turn(module, code_execution=False, code_execution_valve=True)
    base.check(
        "CODE_EXECUTION valve on without the Code Interpreter button: no container",
        "container" not in r,
        f"(container: {r.get('container')!r})",
    )

    if base.FAILURES:
        print(f"\n{len(base.FAILURES)} check(s) failed")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
