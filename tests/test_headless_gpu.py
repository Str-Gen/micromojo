# /// script
# dependencies = ["mcp==1.26.0", "tinygrad"]
#
# [tool.uv.sources]
# tinygrad = { path = "../tinygrad", editable = true }
# ///
"""Replay the RTX baseline through the same MCP transport used by Codex."""

import asyncio
from pathlib import Path
import subprocess
import tomllib

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from tinygrad.helpers import Context

from compare_tinygrad import BASELINE_CASES, INPUTS, compare_case, parse_mojo, read_inputs, reference_case
from replay_support import check_gpu_placement

ROOT = Path(__file__).resolve().parents[1]


async def check():
    config = subprocess.check_output([
        "uv", "run", "--python", "/usr/bin/python3", "--script", str(ROOT / "scripts/gpu_tasks.py"),
        "config", str(ROOT), "replay-gpu-baseline",
    ], text=True)
    server = tomllib.loads(config)["mcp_servers"]["mojods_gpu"]
    params = StdioServerParameters(command=server["command"], args=server["args"])
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        rejected = await session.call_tool("run_gpu_task", {"task": "train"})
        assert rejected.isError, "the server accepted a task outside its allowlist"
        replay = await session.call_tool("run_gpu_task", {"task": "replay-gpu-baseline"})
        assert not replay.isError, replay.content
    output = replay.structuredContent["result"]
    check_gpu_placement(output, 1, "cuda")
    records = [line for line in output.splitlines() if line.startswith(("# MAX ", *(c + "." for c in BASELINE_CASES)))]
    actual = parse_mojo("\n".join(records), BASELINE_CASES)
    inputs = read_inputs(INPUTS)
    with Context(DEV="CPU"):
        for case in BASELINE_CASES:
            compare_case(case, actual[case], reference_case(inputs, case), "GPU")
            print(f"{case} matched tinygrad HEAD on the GPU task runner.")


if __name__ == "__main__":
    asyncio.run(check())
