"""Save and restore application-registered state at a training step boundary."""

from std.collections import Dict

from .random import RNG, RNGState
from .safetensors import SafeArchive, SafeWriter
from .state import StateDict
from .typed_tensor import TypedTensor

comptime _RNG_KEY = "rng.threefry.v1"


def save_checkpoint(
    path: String,
    state: StateDict,
    rng: RNG,
    *,
    metadata: Dict[String, String] = {},
) raises:
    """Write model and optimizer state alongside the RNG stream counters."""
    var writer = SafeWriter()
    state.save(writer)
    writer.add(_RNG_KEY, TypedTensor[.uint64](rng.snapshot()._words(), [5]))
    writer.save(path, metadata=metadata)


def load_checkpoint(path: String, mut state: StateDict, mut rng: RNG) raises:
    """Restore into existing handles after checking tensor and RNG state."""
    var archive = SafeArchive(path)
    if archive.shape(_RNG_KEY) != [5]:
        raise Error("invalid RNG checkpoint shape")
    var snapshot = RNGState._from_words(
        archive.load[.uint64](_RNG_KEY).values()
    )
    state.load(archive)
    rng.restore(snapshot)
