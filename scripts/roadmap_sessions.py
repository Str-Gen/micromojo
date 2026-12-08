#!/usr/bin/env python3
"""Run the 25 roadmap sessions serially. Rerun to continue an interrupted batch."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import UUID

TOTAL = 25
ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def clean():
    return not git("status", "--porcelain", "--untracked-files=all")


def prompt(slot):
    target = {
        1: "v0.2: inventory upstream behavior and link it to test IDs and milestones",
        2: "v0.2: implement the differential fixture runner and its negative controls",
    }.get(slot, f"v0.{slot}: implement the deliverable and exit test in ROADMAP.md")
    return f"""You are roadmap session {slot}/{TOTAL} in mojograd. Your assignment is {target}.
Read ROADMAP.md, the current tests, and preceding commit bodies for handoff context.
Implement working code and run relevant verification. Use the local tinygrad HEAD
oracle (the checkout in tinygrad/), the Mojo syntax skill and, for GPU work, the Mojo GPU fundamentals skill.
If an earlier prerequisite is open, address the earliest dependency that advances
this assignment. Deliver the largest coherent verified increment you can. Report
actual coverage and remaining work honestly. Version bumps require a passing gate.
For slot 25, verify evidence before claiming parity and close real gaps if needed.

Work serially in this checkout. Keep related implementation and tests together in
atomic local commits. Inspect staged changes before each commit. In your final
commit body record tests and any unfinished work for the next session, and add
this exact Git trailer on its own line:
Roadmap-Session: {slot:02d}/25

Before finishing, check that HEAD is your final commit and git status is clean.
Leave other branches, remotes and the running harness alone. Do not launch other
agents or sessions. If genuinely blocked, report the blocker without fabricating
a completion commit."""


def thread_id(log):
    if log.exists():
        with log.open() as events:
            for line in events:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # Last line can be interrupted.
                if event.get("type") == "thread.started":
                    return str(UUID(event["thread_id"]))
    return None


def verified(base, branch, slot):
    head = git("rev-parse", "HEAD")
    if head == base or git("symbolic-ref", "--short", "HEAD") != branch or not clean():
        return False
    if subprocess.run(["git", "merge-base", "--is-ancestor", base, head]).returncode:
        return False
    trailer = git("log", "-1", "--format=%(trailers:key=Roadmap-Session,valueonly)")
    return trailer == f"{slot:02d}/25" and git("rev-parse", f"{base}^{{tree}}") != git("rev-parse", "HEAD^{tree}")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def run(folder):
    path = folder / "state.json"
    if path.exists():
        state = json.loads(path.read_text())
    else:
        if not clean():
            sys.exit("A new batch needs a clean checkout.")
        state = {"branch": git("symbolic-ref", "--short", "HEAD"),
                 "base": git("rev-parse", "HEAD"), "completed": []}
        save(path, state)
    branch = state["branch"]
    gpu_options = []
    if len(state["completed"]) < TOTAL and Path("/dev/nvidiactl").is_char_device():
        config = subprocess.check_output([
            "uv", "run", "--python", "/usr/bin/python3", "--script", str(ROOT / "scripts/gpu_tasks.py"),
            "config", str(ROOT), "test-gpu", "train-gpu", "replay-gpu-baseline",
        ], text=True).strip()
        gpu_options = ["-c", config]
    while len(state["completed"]) < TOTAL:
        slot = len(state["completed"]) + 1
        base = state["base"]
        log = folder / f"{slot:02d}.jsonl"
        thread = thread_id(log)
        if git("symbolic-ref", "--short", "HEAD") != branch:
            sys.exit(f"Checkout moved off {branch}.")
        if log.exists() and not thread:
            sys.exit(f"Cannot identify the previous session. Inspect {log} and its .stderr before retrying.")
        if not thread and (not clean() or git("rev-parse", "HEAD") != base):
            sys.exit("Checkout changed between sessions. Inspect the pending changes.")
        # An interruption after Codex exited can be recovered without an extra session.
        receipt = folder / f"{slot:02d}.exit-ok"
        for attempt in range(2):
            if receipt.exists() and thread and verified(base, branch, slot):
                break
            cmd = ["codex", "-a", "never", "-c", 'default_permissions="roadmap"',
                   "-c", 'permissions.roadmap={extends=":workspace",'
                         'filesystem={":workspace_roots"={".git"="write"}},'
                         'network={enabled=true}}',
                   "-c", 'model_reasoning_effort="medium"', "-c", 'service_tier="priority"',
                   *gpu_options, "exec"]
            if thread:
                cmd += ["resume"]
            cmd += ["--model", "gpt-6.2-sol", "--json"]
            if thread:
                cmd += [thread]
            cmd += ["-"]
            message = prompt(slot)
            if gpu_options:
                message += ("\nUse the mojods_gpu run_gpu_task tool for physical GPU verification. "
                            "Its available Pixi tasks are test-gpu, train-gpu and replay-gpu-baseline. "
                            "The normal shell uses the standard workspace sandbox.")
            if thread:
                message += "\nContinue this same slot. Inspect your work and finish the commit handoff."
            print(f"Session {slot:02d}/25 {'resuming' if thread else 'starting'} from {base[:10]}", flush=True)
            receipt.unlink(missing_ok=True)
            with log.open("ab") as out, log.with_suffix(".stderr").open("ab") as err:
                result = subprocess.run(cmd, input=message.encode(), stdout=out, stderr=err)
            thread = thread_id(log)
            if not thread:
                sys.exit(f"Codex returned {result.returncode} without a thread ID. See {log.with_suffix('.stderr')}.")
            if result.returncode == 0:
                receipt.touch()
                if verified(base, branch, slot):
                    break
        else:
            sys.exit(f"Session {slot} needs attention. Rerun to resume {thread}.")
        head = git("rev-parse", "HEAD")
        state["completed"].append({"slot": slot, "thread": thread, "base": base, "head": head})
        state["base"] = head
        save(path, state)
        print(f"Session {slot:02d}/25 committed through {head[:10]}", flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    folder = Path(git("rev-parse", "--absolute-git-dir")) / "roadmap-sessions"
    folder.mkdir(exist_ok=True)
    with (folder / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("The roadmap runner is already active.")
        run(folder)
