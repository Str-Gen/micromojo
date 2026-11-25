"""Validate MAX device headers emitted by the native replay runners."""

import re


def check_gpu_placement(output, count, api=None):
    """Require one well-formed header per expected device ordinal."""
    headers = [line for line in output.splitlines() if line.startswith("# MAX ")]
    devices = [re.fullmatch(r"# MAX (\S+) device (\d+): (\S.*)", line) for line in headers]
    if len(devices) != count or any(
        not device or int(device[2]) != ordinal or (api and device[1] != api)
        for ordinal, device in enumerate(devices)
    ):
        expected = f"{count} {api or 'MAX'} device header(s) in ordinal order"
        raise ValueError(f"expected {expected}, got {headers}")
