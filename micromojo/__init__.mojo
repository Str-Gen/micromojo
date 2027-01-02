"""Tensors, autograd, layers and optimizers on any MAX device."""

comptime __version__ = "0.1.0"

from .device import Device, gpu_target_available
from .fusion import Dual, fused
from .tensor import Tensor
from .random import RNG
from .nn import BatchNorm, Conv2d, Embedding, LayerNorm, Linear, RMSNorm, cross_entropy, log_softmax, max_pool2d, softmax
from .optim import Adam, AdamW, LAMB, LARS, Muon, OneCycle, Optimizer, SGD, clip_grad_norm, newton_schulz, update_ema
