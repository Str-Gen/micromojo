"""Measure simultaneously live device buffer bytes from the pinned MAX allocator log."""

import os
import re
import subprocess
import sys

EVENT = re.compile(r"##\((?:cpu|cuda|metal|hip)\[\d+\]\)##: \[freeList\] (allocate|free)_buffer\((0x[\da-f]+)(?: ; (\d+))?\)")


def peak(command):
    env = dict(os.environ, MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_LOG="true",
               MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE="0")
    log = subprocess.run(command, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, check=True).stdout
    live = {}
    high = used = 0
    for op, address, size in EVENT.findall(log):
        if op == "allocate":
            assert address not in live
            live[address] = int(size)
            used += int(size)
            high = max(high, used)
        else:
            used -= live.pop(address)
    if not high or live:
        raise ValueError(f"unmatched device log for {command}, peak={high} live={len(live)}")
    return high


if __name__ == "__main__":
    print(peak(sys.argv[1:]))
