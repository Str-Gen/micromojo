# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp==1.26.0"]
# ///
"""Expose selected Pixi tasks to a headless Codex session on an NVIDIA host."""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import tomllib


def declared_tasks(project):
    manifest = project / "pixi.toml"
    if manifest.is_file():
        return tomllib.loads(manifest.read_text()).get("tasks", {})
    metadata = tomllib.loads((project / "pyproject.toml").read_text())
    return metadata["tool"]["pixi"].get("tasks", {})


def config(project, tasks):
    project = project.resolve()
    missing = set(tasks) - declared_tasks(project).keys()
    if missing:
        raise SystemExit(f"Unknown Pixi tasks in {project}: {sorted(missing)}")
    if not (project / ".pixi/envs/default").is_dir():
        raise SystemExit(f"Install the locked Pixi environment in {project} first.")
    if sys.prefix == sys.base_prefix:
        raise SystemExit("Generate the config with uv run --python /usr/bin/python3 --script.")

    nodes = sorted(n for n in Path("/dev").glob("nvidia[0-9]*") if re.fullmatch(r"nvidia\d+", n.name))
    nodes.extend([Path("/dev/nvidiactl"), Path("/dev/nvidia-uvm")])
    if len(nodes) == 2 or not all(n.is_char_device() for n in nodes):
        raise SystemExit("NVIDIA compute device nodes are unavailable on this host.")

    # Codex starts bwrap as the MCP server. Even server startup and imports run
    # inside the restricted filesystem. Keep the client, auth and Git on the outside.
    args = ["--unshare-all", "--new-session", "--cap-drop", "ALL",
            "--clearenv", "--ro-bind", "/usr", "/usr",
            "--proc", "/proc", "--ro-bind", "/sys", "/sys", "--dev", "/dev",
            "--tmpfs", "/dev/shm", "--tmpfs", "/tmp", "--dir", "/tmp/home",
            "--setenv", "HOME", "/tmp/home", "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "MODULAR_CACHE_DIR", "/tmp/modular-cache"]
    for path in map(Path, ("/bin", "/lib", "/lib64")):
        if path.is_symlink():
            args.extend(["--symlink", str(path.readlink()), str(path)])
        elif path.exists():
            args.extend(["--ro-bind", str(path), str(path)])
    for name in ("ld.so.cache", "passwd", "group", "nsswitch.conf", "os-release", "ssl/certs/ca-certificates.crt"):
        path = f"/etc/{name}"
        args.extend(["--ro-bind-try", path, path])
    for node in nodes:
        args.extend(["--dev-bind", str(node), str(node)])
    args.extend(["--ro-bind", str(project), str(project), "--chdir", str(project)])
    pixi = project / ".pixi"
    args.extend(["--tmpfs", str(pixi), "--ro-bind", str(pixi / "envs"), str(pixi / "envs")])
    build = project / "build"
    if build.is_dir() and not build.is_symlink():
        args.extend(["--overlay-src", str(build), "--tmp-overlay", str(build)])
    # Mojo embeds Pixi's installation prefix. Recreate a checkout alias only
    # when its recorded path still resolves to this exact host checkout.
    prefix = project / ".pixi/envs/default/conda-meta/pixi_env_prefix"
    if prefix.is_file():
        saved = Path(prefix.read_text().strip())
        suffix = (".pixi", "envs", "default", "conda-meta")
        if saved.is_absolute() and saved.parts[-4:] == suffix:
            original = saved.parents[3]
            if original != project and original.resolve() == project:
                args.extend(["--symlink", str(project), str(original)])
    crashdb = project / ".pixi/envs/default/share/max/crashdb"
    if crashdb.is_dir():
        args.extend(["--tmpfs", str(crashdb)])
    args.extend(["--ro-bind", sys.prefix, "/runner/venv",
                 "--ro-bind", str(Path(__file__).resolve()), "/runner/gpu_tasks.py",
                 "--", "/runner/venv/bin/python", "-IB", "/runner/gpu_tasks.py", "serve", *tasks])
    # JSON string arrays are also TOML arrays of basic strings.
    return ('mcp_servers.mojods_gpu={command="/usr/bin/bwrap",args=' + json.dumps(args)
            + ',startup_timeout_sec=30,tool_timeout_sec=1860,enabled_tools=["run_gpu_task"],'
            + 'tools={run_gpu_task={approval_mode="approve"}}}')


def serve(tasks):
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("mojods-gpu")

    @server.tool(description=f"Run a locked Pixi task on the physical GPU. Available tasks: {', '.join(tasks)}.")
    def run_gpu_task(task: str) -> str:
        if task not in tasks or task not in declared_tasks(Path.cwd()):
            raise ValueError(f"Choose a declared task from {tasks}.")
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen(["/usr/bin/pixi", "run", "--locked", task], stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise RuntimeError(f"{task} exceeded 30 minutes") from None
            log.seek(max(0, log.tell() - 24000))
            tail = log.read().decode(errors="replace")
        if code:
            raise RuntimeError(f"{task} exited {code}\n{tail}")
        return f"{task} exited 0\n{tail}"

    server.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    make = commands.add_parser("config", help="print one Codex -c argument")
    make.add_argument("project", type=Path)
    make.add_argument("tasks", nargs="+")
    commands.add_parser("serve").add_argument("tasks", nargs="+")
    options = parser.parse_args()
    if options.mode == "config":
        print(config(options.project, options.tasks))
    else:
        serve(options.tasks)
