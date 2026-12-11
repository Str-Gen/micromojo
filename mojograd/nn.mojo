"""Layers and losses composed from tensor ops (tinygrad semantics)."""

from std.math import sqrt
from .device import Device
from .random import RNG
from .tensor import Tensor

comptime F32 = Tensor[DType.float32]


struct Linear(Copyable):
    """`x @ weight.T + bias` with `weight: [out, in]`, uniform(±1/√in) init."""

    var weight: F32
    var bias: F32

    def __init__(out self, in_features: Int, out_features: Int, device: Device, mut rng: RNG) raises:
        var bound = 1 / sqrt(Float64(in_features))
        self.weight = rng.uniform([out_features, in_features], -bound, bound, device)
        self.bias = rng.uniform([out_features], -bound, bound, device)

    def __call__(self, x: F32) raises -> F32:
        return x.matmul(self.weight, transpose_b=True) + self.bias

    def parameters(self) -> List[F32]:
        return [self.weight.copy(), self.bias.copy()]


struct Conv2d(Copyable):
    """NCHW convolution as im2col followed by one GEMM."""

    var weight: F32
    var bias: F32
    var stride: Int
    var padding: Int
    var dilation: Int

    def __init__(
        out self,
        in_channels: Int,
        out_channels: Int,
        kernel_size: Int,
        device: Device,
        mut rng: RNG,
        *,
        stride: Int = 1,
        padding: Int = 0,
        dilation: Int = 1,
    ) raises:
        var bound = 1 / sqrt(Float64(in_channels * kernel_size * kernel_size))
        self.weight = rng.uniform([out_channels, in_channels, kernel_size, kernel_size], -bound, bound, device)
        self.bias = rng.uniform([out_channels], -bound, bound, device)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def __call__(self, x: F32) raises -> F32:
        var s = x.shape()
        var w = self.weight.shape()
        var oh = (s[2] + 2 * self.padding - self.dilation * (w[2] - 1) - 1) // self.stride + 1
        var ow = (s[3] + 2 * self.padding - self.dilation * (w[3] - 1) - 1) // self.stride + 1
        var cols = x.im2col((w[2], w[3]), self.stride, self.padding, self.dilation)
        var y = cols.matmul(self.weight.reshape([w[0], -1]), transpose_b=True)
        return y.reshape([s[0], oh, ow, w[0]]).permute([0, 3, 1, 2]) + self.bias.reshape([1, w[0], 1, 1])

    def parameters(self) -> List[F32]:
        return [self.weight.copy(), self.bias.copy()]


def max_pool2d[dt: DType](x: Tensor[dt], kernel: Int = 2, stride: Int = 0) raises -> Tensor[dt]:
    var s = x.shape()
    var step = stride if stride > 0 else kernel
    var oh = (s[2] - kernel) // step + 1
    var ow = (s[3] - kernel) // step + 1
    var windows = x.reshape([s[0] * s[1], 1, s[2], s[3]]).im2col((kernel, kernel), step)
    return windows.max(1).reshape([s[0], s[1], oh, ow])


def log_softmax[dt: DType](x: Tensor[dt], axis: Int = -1) raises -> Tensor[dt]:
    var shifted = x - x.detach().max(axis, keepdim=True)
    return shifted - shifted.exp().sum(axis, keepdim=True).log()


def cross_entropy[dt: DType](logits: F32, labels: Tensor[dt]) raises -> F32:
    """Mean negative log-likelihood of integer `labels` along the last axis."""
    var classes = logits.shape()[logits.ndim() - 1]
    return -(log_softmax(logits) * labels.one_hot(classes)).sum(-1).mean()
