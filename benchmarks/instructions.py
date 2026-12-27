"""Inspect embedded CUDA objects or assemble a cross-build's PTX without a GPU."""

import argparse
import csv
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


OPCODES = ("FFMA", "HGMMA", "HMMA", "IMMA", "LDGSTS", "UTMALDG", "UTMASTG")
RESOURCES = ("registers", "stack_bytes", "static_shared_bytes", "local_bytes")


def objects(data):
    # Mojo embeds individual little-endian ELF64 images, not necessarily
    # a CUDA fatbinary that cuobjdump can enumerate from the host program.
    for magic in re.finditer(rb"\x7fELF\x02\x01\x01", data):
        image = memoryview(data)[magic.start():]
        if len(image) < 64 or struct.unpack_from("<H", image, 18)[0] != 190:  # EM_CUDA
            continue
        phoff, shoff = struct.unpack_from("<QQ", image, 32)
        phsize, phnum, shsize, shnum = struct.unpack_from("<HHHH", image, 54)
        end = max(phoff + phsize * phnum, shoff + shsize * shnum)
        if shsize != 64 or not shnum or end > len(image):
            raise ValueError(f"unsupported CUDA object at offset {magic.start()}")
        for i in range(shnum):
            entry = shoff + i * shsize
            if struct.unpack_from("<I", image, entry + 4)[0] != 8:  # SHT_NOBITS has no file data
                offset, size = struct.unpack_from("<QQ", image, entry + 24)
                end = max(end, offset + size)
        if end > len(image):
            raise ValueError(f"truncated CUDA object at offset {magic.start()}")
        yield bytes(image[:end])


def inspect(binary, tool, match, *, resources=False):
    for image in objects(binary.read_bytes()):
        if match.encode() not in image:
            continue
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(image)
            f.flush()
            flag = "--dump-resource-usage" if resources else "--dump-sass"
            output = subprocess.check_output([tool, flag, f.name], text=True)
        if resources:
            for name, usage in re.findall(r"Function\s+(\S+):\s*([^\n]+)", output):
                if match in name:
                    fields = dict(re.findall(r"(\w+):(\d+)", usage))
                    yield [name, *(int(fields[k]) for k in ("REG", "STACK", "SHARED", "LOCAL"))]
            continue
        for section in re.split(r"Function\s*:\s*", output)[1:]:
            name = section.splitlines()[0].strip()
            if match in name:
                yield [name, *(len(re.findall(rf"\b{op}\b", section)) for op in OPCODES)]


def check_ptx(binary, target):
    """Assemble every LLVM PTX module in a driverless Mojo build."""
    data = binary.read_bytes()
    pattern = rb"(?m)^\.version [\d.]+\n\.target (sm_\w+)\n\.address_size 64\n[^\0]+(?=\0)"
    modules = entries = 0
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "kernel.ptx"
        for module in re.finditer(pattern, data):
            if module[1].decode() != target:
                raise ValueError(f"expected {target}, found {module[1].decode()}")
            source.write_bytes(module[0])
            subprocess.run(["ptxas", f"-arch={target}", source, "-o", source.with_suffix(".cubin")], check=True)
            modules += 1
            entries += module[0].count(b".entry ")
    if not entries or entries != data.count(b".entry "):
        raise ValueError(f"missing or incomplete PTX for {target}")
    print(f"{target}: assembled {modules} PTX modules containing {entries} kernels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--cuobjdump", default="cuobjdump")
    parser.add_argument("--match", default="micromojo", help="substring of the embedded function name")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-ptx", metavar="TARGET", help="assemble all embedded PTX for e.g. sm_75 and exit")
    mode.add_argument("--resources", action="store_true", help="read per-kernel register and storage requirements")
    args = parser.parse_args()
    if args.check_ptx:
        check_ptx(args.binary, args.check_ptx)
        sys.exit()
    rows = list(inspect(args.binary, args.cuobjdump, args.match, resources=args.resources))
    if not rows:
        parser.error("no matching CUDA functions")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["kernel", *(RESOURCES if args.resources else OPCODES)])
    out.writerows(rows)
