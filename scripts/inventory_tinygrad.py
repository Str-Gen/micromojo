# /// script
# requires-python = ">=3.11"
# dependencies = ["tinygrad==0.14.0"]
# ///
"""Generate the roadmap inventory from the release oracle and its pinned source tree."""

import argparse
import ast
import csv
import inspect
import io
import sys
from collections import Counter
from functools import cache
from importlib.metadata import distribution
from pathlib import Path

from tinygrad import Tensor
from tinygrad.device import ALL_DEVICES
from tinygrad.dtype import dtypes

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "tinygrad-inventory.tsv"
PIN = "6f87158d77f66a36d5f8bbe915170b24e2acabe8"
FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)

# Overrides for Tensor names whose implementation module doesn't convey their milestone.
TENSOR_GROUPS = {
    3: "__init__ __len__ shape ndim max_shape size numel max_numel item tolist data device nbytes from_blob",
    4: "arange linspace eye const dtype element_size is_floating_point",
    5: "contiguous contiguous_backward pad pad_to reshape tril triu",
    6: "__eq__ allclose",
    7: ("sum prod min max mean any all argmax argmin argsort cummax cummin cumprod cumsum logcumsumexp "
        "log_softmax logsumexp softmax softmin sort std std_mean topk var var_mean usum uprod"),
    8: "__getitem__ __setitem__ __delitem__ cat chunk split stack gather scatter scatter_reduce nonzero masked_select",
    9: "dot matmul __matmul__ __rmatmul__ einsum qr svd newton_schulz",
    10: ("grad gradient backward assign replace detach clone is_param is_param_ __iadd__ __isub__ __imul__ __itruediv__ "
         "__ifloordiv__ __ipow__ __iand__ __ior__ __ixor__ __ilshift__ __irshift__ __imatmul__"),
    11: "manual_seed threefry dropout",
    12: "avg_pool2d conv2d conv_transpose2d interpolate max_pool2d max_unpool2d",
    13: ("batchnorm binary_crossentropy binary_crossentropy_logits cross_entropy layernorm linear nll_loss normalize "
         "one_hot scaled_dot_product_attention sequential sparse_categorical_crossentropy"),
    15: "from_url numpy",
    16: "realize",
    17: "schedule_linear",
    18: "as_param call callify linear_with_vars",
    19: "alu custom_kernel invalids uop",
    20: "to to_ shard shard_ shard_like",
    22: "decode_hevc_frame image_conv2d image_dot",
    23: "__bool__ __del__ __hash__ __repr__ hash keccak ufix",
}
MIXIN_MILESTONES = {
    "CreationMixin": 4, "DTypeMixin": 4, "ElementwiseMixin": 6,
    "MovementMixin": 5, "RandMixin": 11, "ReduceMixin": 7,
}
SUITES = {
    3: ("unit/test_tensor_data", "backend/test_tensor"),
    4: ("backend/test_dtype", "unit/test_dtype_weak", "backend/test_arange"),
    5: ("backend/test_ops", "unit/test_assign", "unit/test_rearrange_einops"),
    6: ("backend/test_ops", "backend/test_transcendental", "backend/test_dtype_alu"),
    7: ("backend/test_ops", "backend/test_edgecases"),
    8: ("backend/test_ops", "backend/test_setitem", "unit/test_indexing", "unit/test_getitem_ops"),
    9: ("backend/test_ops", "unit/test_linalg"),
    10: ("unit/test_gradient", "unit/test_assign"),
    11: ("backend/test_randomness", "unit/test_randomness", "backend/test_ops"),
    12: ("backend/test_ops", "unit/test_conv"),
    13: ("backend/test_nn", "backend/test_ops", "unit/test_attention", "external/external_test_datasets"),
    14: ("backend/test_optim",),
    15: ("unit/test_tensor_io", "unit/test_disk_tensor", "backend/test_to_numpy", "unit/test_tar", "unit/test_tinyfs"),
    16: ("unit/test_realize_is_realize", "unit/test_assign"),
    17: ("backend/test_schedule", "backend/test_softmax_fusion"),
    18: ("unit/test_function", "backend/test_jit", "backend/test_symbolic_jit", "unit/test_call"),
    19: ("backend/test_custom_kernel", "backend/test_uops", "backend/test_profiler", "backend/test_tensor_variable"),
    20: ("backend/test_multitensor", "unit/test_multitensor", "unit/test_allreduce"),
    21: ("unit/test_gguf", "external/external_test_onnx_runner", "unit/test_llm_server", "unit/test_llm_moe",
         "unit/test_llm_mla"),
    22: ("testextra/test_hevc", "backend/test_ops"),
    23: ("backend/test_encodings", "backend/test_tensor"),
}
# The leading path is relative to test/. The names resolve to full suite IDs.
DIRECT_TESTS = {
    "Tensor.__add__": ("backend/test_ops", "TestOps.test_broadcasted_add"),
    "Tensor.__sub__": ("backend/test_ops", "TestOps.test_sub"),
    "Tensor.__mul__": ("backend/test_ops", "TestOps.test_mul"),
    "Tensor.__matmul__": ("backend/test_ops", "TestOps.test_matmul"),
    "Tensor.__getitem__": ("backend/test_ops", "TestOps.test_slice_zero_in_shape"),
    "Tensor.backward": ("unit/test_gradient", "TestTensorGradient.test_multiple_backward"),
    "Tensor.grad": ("unit/test_gradient", "TestTensorGradient.test_multiple_backward"),
    "Tensor.gradient": ("unit/test_gradient", "TestTensorGradient.test_with_custom_gradient"),
    "Tensor.detach": ("unit/test_gradient", "TestTensorGradient.test_gradient_through_clone_from_detached_src"),
    "Tensor.clone": ("unit/test_gradient", "TestTensorGradient.test_gradient_through_clone_from_grad_src"),
    "Tensor.decode_hevc_frame": ("testextra/test_hevc", "TestHevc.test_hevc_decode_compile"),
    "Tensor.assign": ("unit/test_assign", "TestAssign.test_simple_assignment"),
    "Tensor.custom_kernel": ("backend/test_custom_kernel", "TestCustomKernel.test_gemm_backward"),
    "GlobalCounters": ("backend/test_custom_kernel", "TestCustomKernel.test_simple_reshape"),
    "cpu_profile": ("backend/test_profiler", "TestProfiler.test_cpu_profile"),
    "Tensor.from_blob": ("backend/test_tensor", "TestTinygrad.test_tensor_from_blob"),
    "Tensor.schedule_linear": ("backend/test_schedule", "TestFusionOp.test_contiguous_add"),
    "Tensor.T": ("backend/test_ops", "TestOps.test_permute"),
    "TinyJit": ("backend/test_jit", "TestJit.test_simple_jit"),
    "Variable": ("backend/test_tensor_variable", "TestTensorVariable.test_variable_mul_tensor"),
    "nn.onnx.OnnxRunner": ("external/external_test_onnx_runner", "TestOnnxRunner.test_external_data_loading"),
    "nn.state.torch_load": ("unit/test_disk_tensor", "TestTorchLoad.test_shared_storage"),
    "nn.state.safe_load": ("unit/test_disk_tensor", "TestSafetensors.test_real_safetensors"),
    "nn.state.safe_save": ("unit/test_disk_tensor", "TestSafetensors.test_save_all_dtypes"),
    "nn.state.load_state_dict": ("backend/test_nn", "TestNN.test_load_state_dict"),
    "nn.optim.AdamW": ("backend/test_optim", "TestOptim.test_multistep_adamw"),
    "nn.optim.Adam": ("backend/test_optim", "TestOptim.test_multistep_adam"),
    "nn.optim.Muon": ("backend/test_optim", "TestOptim.test_multistep_muon_momentum_wd"),
    "nn.optim.SGD": ("backend/test_optim", "TestOptim.test_multistep_sgd"),
    "nn.optim.Optimizer": ("backend/test_optim", "TestOptim.test_duped_weights"),
    "llm.gguf.gguf_load": ("unit/test_gguf", "TestGGUF.test_multi_part_load"),
    "llm.gguf.ggml_data_to_tensor": ("unit/test_gguf", "TestGGUF.test_dequantization_q8_0_hardcoded"),
}
TYPED_POINTWISE = (
    "abs bitwise_and bitwise_not bitwise_or bitwise_xor ceil cos div eq exp exp2 floor "
    "fmod isfinite isinf isnan log log2 logical_not lshift masked_fill "
    "maximum minimum mod ne pow reciprocal round rshift rsqrt sign sin sqrt tan trunc where"
).split()
TYPED_POINTWISE_ALIASES = {
    "__and__": "bitwise_and", "__invert__": "bitwise_not", "__or__": "bitwise_or",
    "__xor__": "bitwise_xor", "__eq__": "eq", "__ne__": "ne", "__ge__": "ge",
    "__gt__": "gt", "__le__": "le", "__lt__": "lt", "__truediv__": "__truediv__",
    "__floordiv__": "floor_div", "__mod__": "__mod__", "__pow__": "pow",
    "__lshift__": "lshift", "__rshift__": "rshift", "neg": "__neg__", "__neg__": "__neg__",
}
TYPED_REDUCTIONS = "all any argmax argmin argsort cummax cummin cumprod sort topk".split()
CONCRETE_DTYPES = (
    "bool int8 int16 int32 int64 uint8 uint16 uint32 uint64 float16 bfloat16 float32 float64"
).split()

# Symbol rows stay open until their full contract is verified.
BASELINE_ENTRY_POINTS = {
    "__init__": "Tensor; Tensor.on_gpu", "__add__": "Tensor.__add__", "__sub__": "Tensor.__sub__",
    "__mul__": "Tensor.__mul__", "__matmul__": "Tensor.__matmul__", "add": "Tensor.__add__",
    "sub": "Tensor.__sub__", "mul": "Tensor.__mul__", "dot": "Tensor.dot", "matmul": "Tensor.matmul",
    "einsum": "Tensor.einsum", "qr": "Tensor.qr", "svd": "Tensor.svd",
    "linear": "linear (out-by-in weight)", "layernorm": "layer_norm",
    "sigmoid": "Tensor.sigmoid", "tanh": "Tensor.tanh",
    "scaled_dot_product_attention": "scaled_dot_product_attention",
    "cross_entropy": "cross_entropy", "sparse_categorical_crossentropy": "sparse_categorical_crossentropy",
    "binary_crossentropy": "binary_crossentropy", "binary_crossentropy_logits": "binary_crossentropy_logits",
    "nll_loss": "nll_loss",
    "conv2d": "Tensor.conv2d", "conv_transpose2d": "Tensor.conv_transpose2d",
    "avg_pool2d": "Tensor.avg_pool2d", "max_pool2d": "Tensor.max_pool2d + Tensor.max_pool2d_with_indices",
    "max_unpool2d": "Tensor.max_unpool2d", "interpolate": "Tensor.interpolate",
    "shape": "Tensor.shape", "item": "Tensor.item", "tolist": "Tensor.values", "relu": "Tensor.relu",
    "mean": "Tensor.mean", "sum": "Tensor.sum", "reshape": "Tensor.reshape", "backward": "Tensor.backward",
    "__getitem__": "Tensor.slice + Tensor.select + Tensor.unsqueeze + Tensor.index",
    "__setitem__": "Tensor.assign + Tensor.set_index (untracked storage)",
    "gather": "Tensor.gather; TypedTensor.gather", "scatter": "Tensor.scatter; TypedTensor.scatter",
    "scatter_reduce": "Tensor.scatter_sum; TypedTensor.scatter_sum (sum)",
    "masked_select": "Tensor.masked_select; TypedTensor.masked_select",
    "cat": "Tensor.cat; TypedTensor.cat (two inputs)", "split": "Tensor.split; TypedTensor.split",
    "permute": "Tensor.permute; TypedTensor.permute", "shrink": "Tensor.shrink; TypedTensor.shrink",
    "expand": "Tensor.expand; TypedTensor.expand", "pad": "Tensor.pad; TypedTensor.pad (constant)",
    "contiguous": "Tensor.contiguous; TypedTensor.contiguous",
    "unsqueeze": "Tensor.unsqueeze; TypedTensor.unsqueeze", "realize": "DeferredTensor.realize; Tensor.realize (eager views)",
    "gradient": "Tensor.gradient", "grad": "Tensor.grad; Tensor.grad_tensor",
    "assign": "Tensor.assign; TypedTensor.assign", "detach": "Tensor.detach", "clone": "Tensor.clone",
    "full": "TypedTensor.full", "zeros": "TypedTensor.zeros", "ones": "TypedTensor.ones",
    "cast": "TypedTensor.cast", "bitcast": "TypedTensor.bitcast", "dtype": "TypedTensor.dtype",
    "arange": "TypedTensor.arange (integer)", "element_size": "TypedTensor.element_size",
    "cumsum": "Tensor.cumsum; TypedTensor.cumsum", "max": "Tensor.max; TypedTensor.max",
    "min": "Tensor.min; TypedTensor.min", "prod": "Tensor.prod; TypedTensor.prod",
    "std": "Tensor.std", "var": "Tensor.variance",
    "softmax": "Tensor.softmax", "log_softmax": "Tensor.log_softmax", "logsumexp": "Tensor.logsumexp",
    "ndim": "Tensor.ndim; TypedTensor.ndim", "numel": "Tensor.numel; TypedTensor.numel",
    "size": "Tensor.shape + Tensor.size; TypedTensor.shape + TypedTensor.size",
    "nbytes": "Tensor.nbytes; TypedTensor.nbytes",
    "linspace": "TypedTensor.linspace", "eye": "TypedTensor.eye",
    "keccak": "TypedTensor.keccak (byte-sized elements)", "hash": "TypedTensor.hash (concrete shape)",
    "custom_kernel": "Tensor.custom_kernel; DeferredTensor.custom_kernel (single FP32 output)",
    "schedule_linear": "inspect_schedule (deferred FP32)", "uop": "inspect_schedule (deferred FP32 snapshot)",
    "to": "Tensor.to; TypedTensor.to", "shard": "ShardedTensor.split",
    "dropout": "Tensor.dropout",
    **{name: f"RNG.{name}" for name in (
        "manual_seed", "rand", "rand_like", "randn", "randn_like", "normal",
        "uniform", "randint", "randperm", "multinomial",
    )},
} | {name: f"TypedTensor.{name}" for name in TYPED_POINTWISE + TYPED_REDUCTIONS
     } | {name: f"TypedTensor.{method}" for name, method in TYPED_POINTWISE_ALIASES.items()}
TENSOR_FIXTURES = {
    **dict.fromkeys(("__init__", "reshape"), "tests/run_fixtures.mojo:scalar_roundtrip"),
    **dict.fromkeys(("__add__", "add", "__mul__", "mul", "sum"),
                    "tests/run_fixtures.mojo:elementwise_backward"),
    **dict.fromkeys(("__sub__", "sub"), "tests/run_fixtures.mojo:train_sgd"),
    **dict.fromkeys(("__matmul__", "dot", "matmul"), "tests/run_fixtures.mojo:matmul_vectors"),
    **dict.fromkeys(("__getitem__", "unsqueeze"), "tests/run_fixtures.mojo:indexed_reads"),
    "__setitem__": "tests/run_fixtures.mojo:indexed_writes",
    **dict.fromkeys(("contiguous", "expand", "permute"), "tests/run_fixtures.mojo:movement_chain"),
    "pad": "tests/run_fixtures.mojo:movement_padding",
    **dict.fromkeys(("assign", "clone", "detach"), "tests/run_fixtures.mojo:detach_assign"),
    **dict.fromkeys(("backward", "grad"), "tests/run_fixtures.mojo:gradient_repeated"),
    "gradient": "tests/run_fixtures.mojo:gradient_seeds",
    "relu": "tests/run_fixtures.mojo:layer_relu_backward",
    "item": "tests/test_tensor.mojo:test_layer",
    "tolist": "tests/run_fixtures.mojo:scalar_roundtrip",
    "shrink": "tests/test_checkpoint.mojo:exchange",
    "realize": "tests/run_fixtures.mojo:deferred_realization",
    **dict.fromkeys(("gather", "masked_select"), "tests/run_fixtures.mojo:gather_mask"),
    **dict.fromkeys(("scatter", "scatter_reduce"), "tests/run_fixtures.mojo:scatter_updates"),
    **dict.fromkeys(("cat", "split"), "tests/run_fixtures.mojo:concat_split"),
    **{name: f"tests/run_fixtures.mojo:{name}" for name in ("einsum", "qr", "svd")},
    "conv2d": "tests/run_fixtures.mojo:spatial_convolution",
    "conv_transpose2d": "tests/run_fixtures.mojo:spatial_transposed",
    **dict.fromkeys(("avg_pool2d", "max_pool2d", "max_unpool2d"), "tests/run_fixtures.mojo:spatial_pooling"),
    "interpolate": "tests/run_fixtures.mojo:spatial_interpolation",
    "linear": "tests/run_fixtures.mojo:offline_classifier",
    "layernorm": "tests/run_fixtures.mojo:normalization_layers",
    **dict.fromkeys(("sigmoid", "tanh"), "tests/run_fixtures.mojo:sequence_layers"),
    "scaled_dot_product_attention": "tests/run_fixtures.mojo:attention_layer",
    **dict.fromkeys(("cross_entropy", "sparse_categorical_crossentropy", "binary_crossentropy",
                     "binary_crossentropy_logits", "nll_loss"), "tests/run_fixtures.mojo:categorical_losses"),
    "custom_kernel": "tests/run_fixtures.mojo:custom_gemm",
    **dict.fromkeys(("schedule_linear", "uop"), "tests/run_fixtures.mojo:custom_inspection"),
    "to": "tests/run_fixtures.mojo:device_transfer",
    "shard": "tests/run_fixtures.mojo:sharded_collectives",
    **dict.fromkeys(("manual_seed", "rand", "rand_like"), "tests/run_fixtures.mojo:random_streams"),
    **dict.fromkeys(("randn", "randn_like", "normal", "uniform", "randint", "randperm"),
                    "tests/run_fixtures.mojo:random_initializers"),
    "multinomial": "tests/run_fixtures.mojo:random_sampling",
    "dropout": "tests/run_fixtures.mojo:random_dropout",
    **dict.fromkeys(("shape", "ndim", "numel", "size", "nbytes"), "tests/run_fixtures.mojo:tensor_metadata"),
    **dict.fromkeys(("linspace", "eye"), "tests/run_fixtures.mojo:tensor_creation"),
    **dict.fromkeys(("keccak", "hash"), "tests/run_fixtures.mojo:tensor_hashing"),
    **dict.fromkeys(TYPED_POINTWISE + list(TYPED_POINTWISE_ALIASES),
                    "tests/run_dtype_matrix.mojo:check_elementwise"),
    **dict.fromkeys(("arange", "full", "zeros", "ones", "cast", "bitcast", "dtype"),
                    "tests/run_dtype_matrix.mojo"),
    **dict.fromkeys("argmax argmin argsort cummax cummin cumprod sort topk".split(),
                    "tests/run_fixtures.mojo:scans_ordering"),
    **dict.fromkeys(("all", "any"), "tests/run_fixtures.mojo:typed_reductions"),
    **dict.fromkeys(("min", "max", "mean", "std", "var"), "tests/run_fixtures.mojo:axis_reductions"),
    **dict.fromkeys(("prod", "cumsum"), "tests/run_fixtures.mojo:reduction_backward"),
    **dict.fromkeys(("softmax", "log_softmax", "logsumexp"), "tests/run_fixtures.mojo:stable_normalization"),
}
API_FIXTURES = {
    **dict.fromkeys(("nn.BatchNorm", "nn.Conv2d", "nn.Linear"), "tests/run_fixtures.mojo:offline_classifier"),
    **dict.fromkeys(("nn.GroupNorm", "nn.LayerNorm", "nn.RMSNorm"),
                    "tests/run_fixtures.mojo:normalization_layers"),
    **dict.fromkeys(("nn.ConvTranspose2d", "nn.InstanceNorm", "nn.LayerNorm2d"),
                    "tests/run_fixtures.mojo:spatial_layers"),
    **dict.fromkeys(("nn.Embedding", "nn.LSTMCell"), "tests/run_fixtures.mojo:sequence_layers"),
    **dict.fromkeys(("nn.optim.SGD", "nn.optim.AdamW", "nn.optim.Adam", "nn.optim.LARS",
                     "nn.optim.LAMB", "nn.optim.Optimizer", "nn.optim.Optimizer.step",
                     "nn.optim.Optimizer.zero_grad", "nn.optim.OptimizerGroup",
                     "nn.optim.OptimizerGroup.zero_grad"), "tests/run_fixtures.mojo:optimizer_groups"),
    "nn.optim.Muon": "tests/run_fixtures.mojo:optimizer_muon",
    **dict.fromkeys(("nn.state.safe_load_metadata", "nn.state.safe_load", "nn.state.safe_save",
                     "nn.state.get_state_dict", "nn.state.get_parameters", "nn.state.load_state_dict"),
                    "tests/compare_checkpoint.py"),
    "nn.onnx.OnnxRunner": "tests/compare_onnx.py",
    **dict.fromkeys(("llm.gguf.gguf_load", "llm.gguf.ggml_data_to_tensor"), "tests/compare_gguf.py:check_archives"),
    **dict.fromkeys(("llm.model.Transformer", "llm.model.Transformer.from_gguf", "llm.cli.SimpleTokenizer",
                     "llm.cli.SimpleTokenizer.from_gguf_kv"), "tests/compare_gguf.py:check_model"),
    **dict.fromkeys(("TinyJit", "TinyJit.reset", "function"), "tests/run_fixtures.mojo:jit_replay"),
    **dict.fromkeys(("Variable", "UOp.bind", "UOp.unbind"), "tests/run_fixtures.mojo:variable_binding"),
    **dict.fromkeys(("UOp", "GlobalCounters", "cpu_profile"), "tests/run_fixtures.mojo:custom_inspection"),
    "UOp.custom_kernel": "tests/run_fixtures.mojo:custom_gemm",
    "Buffer": "tests/compare_runtime.py:arithmetic",
    "least_upper_dtype": "tests/run_dtype_matrix.mojo",
    "sum_acc_dtype": "tests/run_fixtures.mojo:typed_reductions",
}
NN_ENTRY_POINTS = {
    f"nn.{name}": name for name in (
        "BatchNorm", "Conv2d", "ConvTranspose2d", "Embedding", "GroupNorm", "InstanceNorm",
        "LayerNorm", "LayerNorm2d", "Linear", "LSTMCell", "RMSNorm",
    )
} | {"nn.Conv1d": "Conv2d (single spatial dimension)",
     "nn.ConvTranspose1d": "ConvTranspose2d (single spatial dimension)",
     "nn.datasets.mnist": "mnist (local extracted IDX files)",
     "nn.datasets.cifar": "cifar (local extracted binary batches)"}
# Runtime capabilities are source classifications, independent of hardware access.
RUNTIMES = {
    "AMD": ("AMD GPUs via HCQ, device queues and transfers", "device/test_amd_llvm::TestAMDLLVM.test_compiler"),
    "CL": ("OpenCL buffers, execution and completion", "device/test_ocl::TestCLError.test_unaligned_copy"),
    "CPU": ("Native CPU code, host buffers and worker synchronization", "unit/test_cpu::TestCPU.test_arch_feats"),
    "CUDA": ("CUDA driver API execution, copies and graphs", "backend/test_jit::TestJit.test_simple_jit"),
    "DISK": ("mmap-backed storage and offset buffers", "unit/test_disk_tensor"),
    "DSP": ("Qualcomm DSP RPC and mock execution", "backend/test_quantize_onnx::TestQuantizeOnnx.test_prequant_conv2d_1x1"),
    "HIP": ("HIP runtime API execution and copies", "external/external_test_hip_compile"),
    "METAL": ("Metal command buffers, shared storage and graph execution", "device/test_metal"),
    "NPY": ("NumPy-backed allocation and copy storage", "backend/test_to_numpy"),
    "NULL": ("No-op execution and graph inspection", "null/test_schedule"),
    "NV": ("Native NVIDIA queues, copies, graph execution and HEVC on supported GPUs", "device/test_hcq::TestHCQ.test_exec_one_kernel"),
    "PYTHON": ("Interpreted UOps and emulated renderer behavior", "backend/test_custom_kernel"),
    "QCOM": ("Qualcomm GPU command queues and cache control", "device/test_qcom::TestQCOM.test_dcache_flush"),
    "RDMA": ("Cross-peer transport", "device/test_hcq::TestHCQ.test_speed_cross_device_rdma_copy_bandwidth"),
    "TINYFS": ("Content-addressed tensor storage", "unit/test_tinyfs::TestTinyFS.test_roundtrip_uint8"),
    "WEBGPU": ("WGSL execution with queue synchronization", "web/test_webgpu.js"),
}
RUNTIME_ENTRY_POINTS = {
    "AMD": ("GPU (MAX HIP)", "tests/compare_runtime.py"),
    "CPU": ("Tensor + TypedTensor", "tests/compare_runtime.py"),
    "CUDA": ("GPU + Tensor.on_gpu (MAX CUDA)", "tests/compare_runtime.py"),
    "DISK": ("DiskTensor + FileTensor", "tests/compare_runtime.py"),
    "HIP": ("GPU (MAX HIP)", "tests/compare_runtime.py"),
    "METAL": ("GPU (Apple AIR build)", "tests/compare_runtime.py"),
    "NULL": ("inspect_schedule (inspection)", "tests/compare_runtime.py"),
    "NV": ("GPU + Tensor.on_gpu (MAX CUDA subset)", "tests/compare_runtime.py"),
    "PYTHON": ("Tensor (host arithmetic reference)", "tests/compare_runtime.py"),
}
MODULES = {
    "nn": (13, None), "nn.datasets": (13, None), "nn.optim": (14, None), "nn.state": (15, None),
    "nn.onnx": (21, "OnnxRunner OnnxPBParser get_onnx_ops"),
    "llm.gguf": (21, "gguf_load ggml_data_to_tensor"),
    "llm.model": (21, "Transformer TransformerConfig Transformer.from_gguf Transformer.generate"),
    "llm.cli": (21, "SimpleTokenizer SimpleTokenizer.from_gguf_kv"),
    "llm.serve": (21, "LLMServer"),
    "engine.jit": (18, "TinyJit _TinyJit.reset"),
    "function": (18, "function"),
    "uop.ops": (19, "UOp UOp.variable UOp.bind UOp.unbind UOp.custom_kernel"),
    "device": (22, "Device Buffer Allocator Compiled canonicalize_device"),
    "dtype": (4, "DType dtypes least_upper_dtype least_upper_float sum_acc_dtype can_lossless_cast"),
    "helpers": (19, "GlobalCounters Context fetch getenv cpu_profile"),
}

# Scoped contracts where a partial implementation or a gap is already known.
# Named differential fixtures and native assertion-only coverage are identified below.
BEHAVIORS = [
    ("onnx_fp32_inference", 21, "nn.onnx.OnnxRunner", "external/external_test_onnx_runner::TestOnnxRunner.test_external_data_loading",
     "OnnxRunner.run", "tests/compare_onnx.py", "oracle-pass", "blocked",
     "opset 18 FP32 inference with Gemm, MatMul, elementwise ops and Softmax, raw and packed initializers, sibling byte ranges and symbolic batch"),
    ("gguf_archive", 21, "llm.gguf.gguf_load", "unit/test_gguf::TestGGUF.test_multi_part_load",
     "GGUFArchive", "tests/compare_gguf.py:check_archives", "oracle-pass", "blocked",
     "little-endian v2/v3 split files, aligned payloads, scalar and array metadata, exact native bytes and malformed file rejection"),
    ("gguf_dequantization", 21, "llm.gguf.ggml_data_to_tensor", "unit/test_gguf::TestGGUF.test_dequantization_q8_0_hardcoded",
     "GGUFArchive.load", "tests/compare_gguf.py:check_archives", "oracle-pass", "blocked",
     "four exact blocks per encoding for Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, MXFP4 and Q1_0"),
    ("gguf_tokenizer_ascii", 21, "llm.cli.SimpleTokenizer.from_gguf_kv", "-",
     "GGUFTokenizer", "tests/compare_gguf.py:check_model", "oracle-pass", "unrun",
     "GGUF byte-level BPE for ASCII text, literal specials, decoded bytes and beginning and stop IDs"),
    ("gguf_cached_logits", 21, "llm.model.Transformer.from_gguf", "unit/test_llm_server::TestTransformerGenerate.test_kv_cache_resume_matches_fresh",
     "GGUFTransformer.prefill + GGUFTransformer.decode", "tests/compare_gguf.py:check_model", "oracle-pass", "blocked",
     "two-layer Llama, Qwen2 and Qwen3 with FP32 logits, two cache appends and reset compared with complete prompt recomputation"),
    ("device_transfer", 20, "Tensor.to", "backend/test_multitensor::TestMultiTensor.test_to",
     "GPU + Tensor.to + TypedTensor.to", "tests/run_fixtures.mojo:device_transfer",
     "oracle-pass", "blocked", "strided FP32 round-trip and adjoint, INT64 view transfer, scalar and empty placement, GPU copy counts and snapshot independence"),
    ("deferred_multi_device", 20, "Tensor.to", "backend/test_multitensor::TestMultiTensor.test_copy_jit",
     "DeferredTensor.to + realize_all", "tests/run_fixtures.mojo:deferred_multi_device",
     "oracle-pass", "blocked", "mixed-device roots with a shared producer, deferred adjoints on their input streams, unused gradient and repeated realization"),
    ("sharded_collectives", 20, "Tensor.shard", "backend/test_multitensor::TestMultiTensor.test_allreduce_naive",
     "ShardedTensor.split + ShardedTensor.gather + all_reduce_sum", "tests/run_fixtures.mojo:sharded_collectives",
     "oracle-pass", "blocked", "equal shards, sum replicas and adjoints, uneven default rejection and explicit empty rank"),
    ("sharded_training", 20, "nn.optim.AdamW", "backend/test_optim::TestOptim.test_multistep_adamw",
     "ShardedTensor.left_matmul + all_reduce_sum + OptimizerGroup", "tests/run_fixtures.mojo:sharded_training",
     "oracle-pass", "blocked", "uneven weight columns and two AdamW steps including logits, loss, gradients, updated weights and both moments"),
    ("custom_gemm", 19, "Tensor.custom_kernel", "backend/test_custom_kernel::TestCustomKernel.test_gemm_backward",
     "CustomKernel + Tensor.unsafe_launch_binary_kernel + TinyJit", "tests/run_fixtures.mojo:custom_gemm",
     "oracle-pass", "blocked", "native FP32 GEMM with seeded input adjoints, eager saved values, capture and fresh-buffer and reversed-view replay"),
    ("custom_inspection", 19, "Tensor.schedule_linear", "backend/test_custom_kernel::TestCustomKernel.test_simple_reshape",
     "inspect_schedule + profile_realize + GPU.execution_stats", "tests/run_fixtures.mojo:custom_inspection",
     "oracle-pass", "blocked", "pure graph inspection, two named custom dispatches across a reshape, host timing ranges and zero dispatches on reuse"),
    ("variable_binding", 19, "UOp.bind", "backend/test_tensor_variable::TestTensorVariable.test_variable_tensor_dtype_arg",
     "Variable.bind + BoundVariable.unbind + BoundVariable.tensor + TinyJit", "tests/run_fixtures.mojo:variable_binding",
     "oracle-pass", "blocked", "inclusive bounds and multiple checking, explicit FP32 and wide INT64 scalar conversion and fresh bindings under capture"),
    ("jit_replay", 18, "TinyJit", "backend/test_jit::TestJit.test_simple_jit",
     "TinyJit + TinyJit.reset", "tests/run_fixtures.mojo:jit_replay",
     "oracle-pass", "blocked", "FP32 fresh buffers and reversed views replay a fused plan with explicit cache invalidation"),
    ("jit_symbolic", 18, "TinyJit", "backend/test_symbolic_jit::TestSymbolicJit.test_matmul",
     "Dimension + TinyJit", "tests/run_fixtures.mojo:jit_symbolic",
     "oracle-pass", "blocked", "bounded shared matmul extent, one native schedule per concrete binding, invalid bindings rejected"),
    ("jit_training", 18, "TinyJit", "backend/test_jit::TestJit.test_jit_assign",
     "TinyJit + DeferredTensor.sgd_step", "tests/run_fixtures.mojo:jit_training",
     "oracle-pass", "blocked", "captured FP32 loss, first-order gradient, rebound state and repeated SGD updates"),
    ("deferred_fusion", 17, "Tensor.realize", "backend/test_schedule::TestFusionOp.test_contiguous_add",
     "realize_all + GPU.execution_stats", "tests/run_fixtures.mojo:deferred_fusion",
     "oracle-pass", "blocked", "three FP32 pointwise operations in one scheduled region, eager fallback and shared roots"),
    ("deferred_training", 17, "nn.optim.SGD", "backend/test_optim::TestOptim.test_sgd",
     "DeferredTensor.gradient + DeferredTensor.sgd_step + realize_all", "tests/run_fixtures.mojo:deferred_training",
     "oracle-pass", "blocked", "one matmul and ReLU training step with bias, gradients and versioned plain SGD"),
    ("deferred_adjoint", 17, "Tensor.gradient", "unit/test_gradient::TestTensorGradient.test_with_custom_gradient",
     "DeferredTensor.gradient", "tests/run_fixtures.mojo:deferred_adjoint",
     "oracle-pass", "blocked", "seeded reciprocal and batched vector-matrix adjoints through a reversed view"),
    ("deferred_realization", 16, "Tensor.realize", "unit/test_realize_is_realize::TestRealizeIsRealized.test_contiguous",
     "DeferredTensor.realize + DeferredTensor.to_tensor", "tests/run_fixtures.mojo:deferred_realization",
     "oracle-pass", "blocked", "shared FP32 matmul and pointwise graph, lazy metadata, retained inputs, cached reuse and isolated eager export"),
    ("deferred_assignment", 16, "Tensor.assign", "unit/test_assign::TestAssign.test_pending_assign_chain_preserves_intermediate_reads",
     "DeferredTensor.assign + DeferredTensor.realize", "tests/run_fixtures.mojo:deferred_assignment",
     "oracle-pass", "blocked", "read versions across two lazy writes, reversed realization order, self-assignment and two-buffer cross-assignment"),
    ("deferred_views", 16, "Tensor.assign", "unit/test_assign::TestAssign.test_overlapping_shrink_assignment_forward",
     "DeferredTensor.slice + DeferredTensor.permute + DeferredTensor.assign", "tests/run_fixtures.mojo:deferred_views",
     "oracle-pass", "blocked", "overlapping transposed writes, view visibility, a cloned prior view, expansion and empty reduction"),
    ("safetensors_exchange", 15, "nn.state.safe_load", "unit/test_disk_tensor::TestSafetensors.test_save_all_dtypes",
     "SafeArchive + SafeWriter", "tests/compare_checkpoint.py",
     "oracle-pass", "blocked", "two-way exact bytes, shapes, dtypes, Unicode metadata, scalar, empty and logical views"),
    ("file_tensor_regions", 15, "runtime.DISK", "unit/test_disk_tensor::TestDiskTensor.test_simple_read_bitcast",
     "FileTensor.materialize", "tests/compare_checkpoint.py",
     "oracle-pass", "blocked", "read-only offset range and independent CPU or GPU tensor; compare a sliced transpose after materialization"),
    ("model_state_load", 15, "nn.state.load_state_dict", "backend/test_nn::TestNN.test_load_state_dict",
     "Stateful + StateDict + load_state_dict", "tests/compare_checkpoint.py",
     "oracle-pass", "blocked", "Conv2d and BatchNorm buffers, stable tensor handles, scalar compatibility, missing keys and rejection before mutation"),
    ("checkpoint_resume", 15, "nn.optim.OptimizerGroup", "-",
     "save_checkpoint + load_checkpoint", "tests/compare_checkpoint.py",
     "oracle-pass", "blocked", "matched next dropout update, parameter gradients, AdamW and Muon buffers, BatchNorm state and RNG stream"),
    ("offline_classifier", 13, "nn.BatchNorm", "models/test_end2end::TestEnd2End.test_conv_mnist",
     "Conv2d + BatchNorm + Linear + cross_entropy", "tests/run_fixtures.mojo:offline_classifier",
     "oracle-pass", "blocked",
     "fixed offline images and labels; two training steps with logits, losses, six parameter gradients, running mean and unbiased variance; final parameters and eval"),
    ("normalization_layers", 13, "nn.LayerNorm", "backend/test_nn::TestNN.test_layernorm",
     "LayerNorm + GroupNorm + RMSNorm + BatchNorm", "tests/run_fixtures.mojo:normalization_layers",
     "oracle-pass", "blocked", "seeded input gradients, multi-axis normalization and eval without running state"),
    ("spatial_layers", 13, "nn.ConvTranspose2d", "backend/test_nn::TestNN.test_conv_transpose2d",
     "Conv2d + ConvTranspose2d + LayerNorm2d + InstanceNorm", "tests/run_fixtures.mojo:spatial_layers",
     "oracle-pass", "blocked", "seeded grouped kernels, same padding with anisotropic dilation, output padding, and weight and input gradients"),
    ("embedding_lookup", 13, "nn.Embedding", "backend/test_nn::TestNN.test_embedding",
     "Embedding", "tests/run_fixtures.mojo:sequence_layers", "oracle-pass", "blocked",
     "seeded weight, two-dimensional integer indices, repeated gradient accumulation and zero for out-of-range indices"),
    ("recurrent_cell", 13, "nn.LSTMCell", "backend/test_nn::TestNN.test_lstm_cell",
     "LSTMCell", "tests/run_fixtures.mojo:sequence_layers", "oracle-pass", "blocked",
     "two recurrent steps, implicit zero state and explicit recurrent state, seeded parameters and all parameter gradients"),
    ("attention_layer", 13, "Tensor.scaled_dot_product_attention", "backend/test_ops::TestOps.test_scaled_dot_product_attention_gqa",
     "scaled_dot_product_attention", "tests/run_fixtures.mojo:attention_layer", "oracle-pass", "blocked",
     "rectangular grouped-query attention with causal, boolean and additive masks, seeded dropout and gradients of query, key and value"),
    ("categorical_losses", 13, "Tensor.cross_entropy", "backend/test_ops::TestOps.test_cross_entropy_smoothing",
     "cross_entropy + sparse_categorical_crossentropy + nll_loss", "tests/run_fixtures.mojo:categorical_losses",
     "oracle-pass", "blocked", "smoothed integer and differentiable dense targets, large logits, ignored labels and weighted NLL"),
    ("binary_losses", 13, "Tensor.binary_crossentropy_logits", "backend/test_ops::TestOps.test_binary_crossentropy_logits_pos_weights",
     "binary_crossentropy + binary_crossentropy_logits", "tests/run_fixtures.mojo:categorical_losses",
     "oracle-pass", "blocked", "probability BCE, positive weights, large finite logits and input gradients"),
    ("offline_records", 13, "nn.datasets.cifar", "-",
     "decode_cifar + decode_idx", "tests/run_fixtures.mojo:offline_records", "oracle-pass", "blocked",
     "planar CIFAR image bytes and labels compared with the packaged parser; native rejection of truncated CIFAR and IDX records"),
    ("spatial_convolution", 12, "Tensor.conv2d", "backend/test_ops::TestOps.test_grouped_conv2d",
     "Tensor.conv2d", "tests/run_fixtures.mojo:spatial_convolution", "oracle-pass", "blocked",
     "grouped and dilated correlation of a reversed view, asymmetric pad and crop, input/weight/bias adjoints and group error"),
    ("spatial_transposed", 12, "Tensor.conv_transpose2d", "backend/test_ops::TestOps.test_output_padded_conv_transpose2d",
     "Tensor.conv_transpose2d", "tests/run_fixtures.mojo:spatial_transposed", "oracle-pass", "blocked",
     "grouped transposed correlation with dilation, anisotropic stride, asymmetric and output padding and seeded adjoints"),
    ("spatial_rank", 12, "Tensor.conv2d", "backend/test_ops::TestOps.test_padded_conv3d",
     "Tensor.conv2d", "tests/run_fixtures.mojo:spatial_rank", "oracle-pass", "blocked",
     "padded 3D output and two gradients, asymmetric strided 1D output and mixed second derivative"),
    ("spatial_pooling", 12, "Tensor.avg_pool2d", "backend/test_ops::TestOps.test_avg_pool2d_ceil_mode_include_pad_output_size_reduce_by_one",
     "Tensor.avg_pool2d + Tensor.max_pool2d + Tensor.max_pool2d_with_indices",
     "tests/run_fixtures.mojo:spatial_pooling", "oracle-pass", "blocked",
     "ceil boundaries, count inclusion, max ties and indices, dilation, all-padding windows and seeded adjoints"),
    ("spatial_unpool", 12, "Tensor.max_unpool2d", "backend/test_ops::TestOps.test_max_unpool2d",
     "Tensor.max_unpool2d", "tests/run_fixtures.mojo:spatial_pooling", "oracle-pass", "blocked",
     "duplicate argmax indices sum, inferred and explicit output sizes, seeded value adjoint"),
    ("spatial_interpolation", 12, "Tensor.interpolate", "backend/test_ops::TestOps.test_interpolate_bilinear_corners_aligned",
     "Tensor.interpolate", "tests/run_fixtures.mojo:spatial_interpolation", "oracle-pass", "blocked",
     "linear with and without corner alignment, both nearest modes, seeded adjoints, singleton and empty outputs"),
    ("random_streams", 11, "Tensor.rand", "backend/test_randomness::TestRandomness.test_threefry_against_reference_full",
     "RNG.rand + RNG.rand_like + RNG.manual_seed", "tests/run_fixtures.mojo:random_streams", "oracle-pass", "blocked",
     "exact FP16/BF16/FP32/FP64 values; mixed-word counters and carry, scalar and empty shapes, reseeding and two device streams"),
    ("random_initializers", 11, "Tensor.kaiming_uniform", "unit/test_randomness::TestRandomness.test_kaiming_uniform",
     "RNG.uniform + RNG.normal + RNG.randn + RNG.randn_like + RNG.randint + RNG.randperm + RNG.scaled_uniform + RNG.glorot_uniform + RNG.kaiming_uniform + RNG.kaiming_normal",
     "tests/run_fixtures.mojo:random_initializers", "oracle-pass", "blocked",
     "FP32 uniform, scaled, Glorot and Kaiming initialization; half and FP32 normals; exact integers and permutations"),
    ("random_sampling", 11, "Tensor.multinomial", "unit/test_randomness::TestRandomness.test_multinomial",
     "RNG.multinomial", "tests/run_fixtures.mojo:random_sampling", "oracle-pass", "blocked",
     "exact sampled indices with and without replacement, zero weights, batched view and advancing stream"),
    ("random_dropout", 11, "Tensor.dropout", "backend/test_tensor::TestTinygrad.test_dropout",
     "Tensor.dropout", "tests/run_fixtures.mojo:random_dropout", "oracle-pass", "blocked",
     "eval and zero-probability identity, all-drop, invalid probability, saved masks and seeded gradients through a view"),
    ("random_distributions", 11, "Tensor.rand", "unit/test_randomness::TestRandomness.test_normal",
     "RNG.rand + RNG.normal + RNG.randint + RNG.multinomial + Tensor.dropout",
     "tests/run_fixtures.mojo:random_distributions", "oracle-pass", "blocked",
     "16384 values each; uniform and normal moments and bins or tails, category frequencies and dropout rate and scale"),
    ("matmul_vectors", 9, "Tensor.dot", "backend/test_ops::TestOps.test_matmul_batched_vector",
     "Tensor.dot + Tensor.matmul", "tests/run_fixtures.mojo:matmul_vectors", "oracle-pass", "blocked",
     "dot to scalar, vector on either side of a batch, both gradients, scalar rejection"),
    ("matmul_broadcast", 9, "Tensor.matmul", "backend/test_ops::TestOps.test_matmul_batched",
     "Tensor.matmul", "tests/run_fixtures.mojo:matmul_broadcast", "oracle-pass", "blocked",
     "odd products with broadcast batches and a reversed permuted input; seeded gradients and invalid shapes"),
    ("matmul_empty", 9, "Tensor.matmul", "backend/test_ops::TestOps.test_matmul",
     "Tensor.matmul", "tests/run_fixtures.mojo:matmul_empty", "oracle-pass", "blocked",
     "zero contraction, empty batch and empty output columns; both empty and nonempty gradients"),
    ("einsum_contract", 9, "Tensor.einsum", "backend/test_ops::TestOps.test_einsum_ellipsis",
     "Tensor.einsum", "tests/run_fixtures.mojo:einsum", "oracle-pass", "blocked",
     "right-aligned ellipsis, implicit and explicit order, diagonal, scalar operand and seeded shared gradients"),
    ("qr_factorization", 9, "Tensor.qr", "unit/test_linalg::TestLinAlg.test_qr_general",
     "Tensor.qr", "tests/run_fixtures.mojo:qr", "oracle-pass", "blocked",
     "batched full QR through a reversed view and a zero column; orthogonality, reconstruction and triangularity"),
    ("svd_factorization", 9, "Tensor.svd", "unit/test_linalg::TestLinAlg.test_svd_general",
     "Tensor.svd", "tests/run_fixtures.mojo:svd", "oracle-pass", "blocked",
     "batched full and reduced SVD on a permuted wide view; spectrum, reconstruction and both orthogonality checks"),
    ("layer_relu_backward", 10, "Tensor.backward", "unit/test_gradient::TestTensorGradient.test_broadcast_gradient",
     "Tensor.matmul + Tensor.__add__ + Tensor.relu + Tensor.mean + Tensor.backward",
     "tests/run_fixtures.mojo:layer_relu_backward", "oracle-pass", "blocked",
     "rectangular FP32 layer; scalar loss and all input/weight/bias gradients"),
    ("axis_sum", 7, "Tensor.sum", "backend/test_ops::TestOps.test_sum",
     "Tensor.sum + Tensor.backward", "tests/run_fixtures.mojo:axis_sum",
     "oracle-pass", "blocked", "negative axis, keepdim, seeded gradient and invalid axis"),
    ("axis_reductions", 7, "Tensor.var", "backend/test_ops::TestOps.test_var_axis",
     "Tensor.sum + Tensor.mean + Tensor.min + Tensor.max + Tensor.variance + Tensor.std",
     "tests/run_fixtures.mojo:axis_reductions", "oracle-pass", "blocked",
     "multiple axes on a reversed and permuted view, empty and singleton cases, variance and tied-max gradients"),
    ("product_backward", 7, "Tensor.prod", "backend/test_ops::TestOps.test_prod",
     "Tensor.prod + Tensor.backward", "tests/run_fixtures.mojo:reduction_backward",
     "oracle-pass", "blocked", "seeded gradients with zero, one and multiple zero factors; empty product identity"),
    ("cumsum_backward", 7, "Tensor.cumsum", "backend/test_ops::TestOps.test_cumsum",
     "Tensor.cumsum + Tensor.backward", "tests/run_fixtures.mojo:reduction_backward",
     "oracle-pass", "blocked", "inclusive prefix sum and seeded gradient through a reversed and permuted view"),
    ("stable_normalization", 7, "Tensor.softmax", "backend/test_ops::TestOps.test_softmax",
     "Tensor.softmax + Tensor.log_softmax + Tensor.logsumexp", "tests/run_fixtures.mojo:stable_normalization",
     "oracle-pass", "blocked", "large logits, infinities, NaNs, empty axes, and softmax gradient"),
    ("empty_view", 3, "Tensor.reshape", "backend/test_tensor::TestZeroShapeTensor.test_reshape",
     "Tensor.reshape", "tests/run_fixtures.mojo:empty_view", "oracle-pass", "blocked",
     "round-trip zero elements; reject reshape to scalar"),
    ("scalar_roundtrip", 3, "Tensor.reshape", "backend/test_ops::TestOps.test_reshape",
     "Tensor.reshape + Tensor.shares_storage", "tests/run_fixtures.mojo:scalar_roundtrip", "oracle-pass", "blocked",
     "round-trip rank zero through singleton axes on shared storage"),
    ("tensor_metadata", 3, "Tensor.size", "backend/test_tensor::TestTinygrad.test_size",
     "Tensor + TypedTensor rank, axis size, element count and logical byte size",
     "tests/run_fixtures.mojo:tensor_metadata", "oracle-pass", "blocked",
     "scalar, empty and broadcast permuted views; negative axes and out-of-bounds rejection"),
    ("creation_linspace", 4, "Tensor.linspace", "backend/test_ops::TestOps.test_linspace",
     "TypedTensor.linspace", "tests/run_fixtures.mojo:tensor_creation", "oracle-pass", "blocked",
     "ascending, descending, empty, singleton, integer truncation and invalid steps or bool dtype"),
    ("creation_eye", 4, "Tensor.eye", "backend/test_ops::TestOps.test_eye",
     "TypedTensor.eye", "tests/run_fixtures.mojo:tensor_creation", "oracle-pass", "blocked",
     "square, tall, wide and empty matrices; reject a negative extent"),
    ("keccak_byte_rows", 23, "Tensor.keccak", "unit/test_hashing::TestKeccak.test_referenced",
     "TypedTensor.keccak", "tests/run_fixtures.mojo:tensor_hashing", "oracle-pass", "blocked",
     "SHA3-224, SHA3-256, SHAKE128, custom domain, strided rows and rate boundaries"),
    ("tree_hash_bytes", 23, "Tensor.hash", "unit/test_tinyfs::TestTinyFS.test_hash_matches_python_impl",
     "TypedTensor.hash", "tests/run_fixtures.mojo:tensor_hashing", "oracle-pass", "blocked",
     "exact 16-byte TINYFS tree digest across chunk boundaries and reversed typed views"),
    ("transposed_offset_view", 3, "Tensor.permute", "unit/test_assign::TestAssign.test_permuted_assignment",
     "Tensor.as_strided + Tensor.shares_storage", "tests/run_fixtures.mojo:transposed_offset_view", "oracle-pass", "blocked",
     "read transposed offset view; observe storage writes through both handles"),
    ("movement_chain", 5, "Tensor.reshape", "unit/test_assign::TestAssign.test_chained_assign_slice_then_read",
     "Tensor.slice + Tensor.permute + Tensor.expand + Tensor.reshape + Tensor.contiguous",
     "tests/run_fixtures.mojo:movement_chain", "oracle-pass", "blocked",
     "slice, permute, expand and reshape; weighted gradient and writes through view, base and contiguous copy"),
    ("movement_padding", 5, "Tensor.pad", "backend/test_ops::TestOps.test_pad_reshape",
     "Tensor.slice + Tensor.pad + Tensor.contiguous", "tests/run_fixtures.mojo:movement_padding",
     "oracle-pass", "blocked", "reverse stride, crop and constant padding; gradient and write visibility"),
    ("stored_parameter", 10, "nn.optim.AdamW", "backend/test_optim::TestOptim.test_multistep_adamw",
     "AdamW.step + AdamW.parameter", "tests/run_fixtures.mojo:stored_parameter",
     "oracle-pass", "blocked", "registered weight visible through a stored handle after step"),
    ("gradient_seeds", 10, "Tensor.gradient", "unit/test_gradient::TestTensorGradient.test_non_scalar_output",
     "Tensor.gradient", "tests/run_fixtures.mojo:gradient_seeds", "oracle-pass", "blocked",
     "scalar and array seeds, unused and duplicate targets, and no writes to accumulated gradients"),
    ("gradient_repeated", 10, "Tensor.backward", "unit/test_gradient::TestTensorGradient.test_multiple_backward",
     "Tensor.backward + Tensor.grad_tensor + Tensor.zero_grad", "tests/run_fixtures.mojo:gradient_repeated",
     "oracle-pass", "blocked", "a shared intermediate accumulates once per pass and gradient handles survive backward"),
    ("gradient_higher", 10, "Tensor.gradient", "backend/test_tensor::TestTinygrad.test_second_order_backward_pass",
     "Tensor.gradient", "tests/run_fixtures.mojo:gradient_higher", "oracle-pass", "blocked",
     "second derivatives through cubic, tied matmul, explicit seeds, product, and indexed scan"),
    ("detach_assign", 10, "Tensor.detach", "unit/test_gradient::TestTensorGradient.test_gradient_through_clone_from_detached_src",
     "Tensor.detach + Tensor.clone + Tensor.assign", "tests/run_fixtures.mojo:detach_assign", "oracle-pass", "blocked",
     "detach cuts the gradient edge and shares writes; clone retains the gradient edge and owns storage"),
    ("tied_parameter", 10, "nn.optim.AdamW", "backend/test_optim::TestOptim.test_multistep_adamw",
     "AdamW.step + Tensor.is_same", "tests/run_fixtures.mojo:tied_parameter", "oracle-pass", "blocked",
     "tied weights over three steps; saved forwards and repeated input and weight gradients after updates"),
    ("train_sgd", 14, "nn.optim.SGD", "backend/test_optim::TestOptim.test_multistep_sgd",
     "Tensor.sgd", "tests/run_fixtures.mojo:train_sgd", "oracle-pass", "unrun",
     "five losses and two final scalar parameters; manual SGD update on each side"),
    ("train_muon_adamw", 14, "nn.optim.Muon", "backend/test_optim::TestOptim.test_multistep_muon_momentum_wd",
     "Muon.step + AdamW.step", "tests/run_fixtures.mojo:train_muon_adamw", "oracle-pass", "blocked",
     "six losses and six final parameter values through the original handles in an optimizer group"),
    ("optim_adamw_state", 14, "nn.optim.AdamW", "backend/test_optim::TestOptim.test_multistep_adamw",
     "AdamW.step", "tests/test_training.mojo:check_optimizers", "native-pass", "blocked",
     "three updates including zero gradient; final bias values indirectly check state"),
    ("optim_muon_shapes", 14, "nn.optim.Muon", "backend/test_optim::TestOptim.test_muon",
     "Muon.step", "tests/test_training.mojo:check_optimizers", "native-pass", "blocked",
     "wide and tall matrices; three updates including zero gradient; final values"),
    ("optimizer_groups", 14, "nn.optim.OptimizerGroup", "backend/test_optim::TestOptim.test_duped_weights",
     "OptimizerGroup + SGD + Adam + AdamW + LARS + LAMB", "tests/run_fixtures.mojo:optimizer_groups",
     "oracle-pass", "blocked",
     "ordered groups, shared parameters across groups, deduplication within groups, buffers, gradients, LR change and state"),
    ("optimizer_muon", 14, "nn.optim.Muon", "backend/test_optim::TestOptim.test_muon_ns_coefficients",
     "Muon + Optimizer.momentum_buffers", "tests/run_fixtures.mojo:optimizer_muon", "oracle-pass", "blocked",
     "vector, spatial weight and empty tail; custom polynomial, zero steps, optional momentum and fused rejection"),
    ("optimizer_fused", 14, "nn.optim.Optimizer.schedule_step", "-",
     "LARS + LAMB + Optimizer.step", "tests/run_fixtures.mojo:optimizer_fused", "oracle-pass", "blocked",
     "packed momentum and adaptive state with a trust ratio shared by differently shaped parameters"),
    ("broadcast_backward", 6, "Tensor.__mul__", "unit/test_gradient::TestTensorGradient.test_implicit_broadcast_alu_gradient",
     "Tensor.__mul__ + Tensor.reshape + Tensor.backward", "tests/test_training.mojo:test_broadcast",
     "native-pass", "blocked", "broadcast and reduce gradients, including repeated backward"),
]
BEHAVIOR_DTYPES = {
    "tensor_metadata": "float32, int16",
    "creation_linspace": "float16, float32, float64, int32, bool rejection",
    "creation_eye": "float32, bool, int16, int32",
    "keccak_byte_rows": "uint8",
    "tree_hash_bytes": "uint8, int32",
    "gguf_archive": "int8-64, float16, bfloat16, float32, float64",
    "gguf_dequantization": "11 GGML formats to float16 or float32",
    "gguf_tokenizer_ascii": "UTF-8 metadata, ASCII text, integer IDs",
    "device_transfer": "float32, int64",
    "variable_binding": "float32, int64",
    "safetensors_exchange": "bool, int8-64, uint8-64, float16, bfloat16, float32, float64",
    "file_tensor_regions": "int32",
    "model_state_load": "float32, int64",
    "checkpoint_resume": "float32, int64, uint64",
    "offline_classifier": "float32 model, uint8 images and labels, int64 count",
    "embedding_lookup": "float32 weights, int32 indices",
    "attention_layer": "float32 tensors, bool mask",
    "categorical_losses": "float32 logits and weights, float32 or int32 targets",
    "offline_records": "uint8",
    "spatial_pooling": "float32 values, int32 indices",
    "spatial_unpool": "float32 values, int32 indices",
    "random_streams": "float16, bfloat16, float32, float64",
    "random_initializers": "float16, float32, int32",
    "random_sampling": "float32 weights, int32 indices",
    "random_distributions": "float32, int32",
}

DTYPE_BEHAVIORS = [
    ("dtype_creation", "Tensor.full", "backend/test_ops::TestOps.test_full",
     "13 bool, integer and floating types", "TypedTensor; TypedTensor.full; TypedTensor.zeros; TypedTensor.ones",
     "construction and filled, scalar and empty tensors"),
    ("dtype_casts", "Tensor.cast", "backend/test_dtype::TestDType.test_casts_to",
     "13 x 13 concrete pairs", "TypedTensor.cast",
     "small values across all pairs, plus selected narrowing, truncation and floating rounding boundaries"),
    ("dtype_bitcasts", "Tensor.bitcast", "backend/test_dtype::TestBitCast.test_shape_change_bitcast",
     "13 concrete dtypes", "TypedTensor.bitcast",
     "equal-width bit patterns, signed zero, width-changing rows, scalar and empty shapes, invalid resize"),
    ("dtype_promotion", "least_upper_dtype", "unit/test_dtype_weak::TestWeakPromotion.test_concrete_pair_promotes_weak",
     "13 x 13 concrete pairs; boolean, integral and floating scalars", "promote_dtype; TypedTensor arithmetic",
     "eager promotion with concrete default materialization, shaped arithmetic and signed/unsigned overflow"),
    ("dtype_integer_arange", "Tensor.arange", "backend/test_ops::TestOps.test_arange",
     "int8, int16, int32, uint32", "TypedTensor.arange",
     "positive and negative steps, opposite direction, int8 endpoints, out-of-range and zero step errors"),
]
ELEMENTWISE_BEHAVIORS = [
    ("elementwise_division", "Tensor.div", "backend/test_ops::TestOps.test_div_rounding_mode",
     "bool, int8, int16, uint8, FP16/BF16, FP32", "TypedTensor.div; floor_div; trunc_div; mod; fmod",
     "mixed dtypes, strided broadcast, signed quotient and remainder, int8 wraparound and floating special values"),
    ("elementwise_bitwise", "Tensor.lshift", "backend/test_ops::TestOps.test_lshift_signed",
     "bool, int8, int16, uint8, FP32 rejection", "TypedTensor.bitwise_and; bitwise_or; bitwise_xor; bitwise_not; lshift; rshift",
     "mixed integral broadcasting, boolean truth tables, signed shifts and rejection of floating operands"),
    ("elementwise_mask", "Tensor.where", "backend/test_ops::TestOps.test_where_permute",
     "bool, int8, int16, uint8, FP32", "TypedTensor.eq; ne; lt; le; gt; ge; where; masked_fill",
     "mixed and empty broadcast, comparisons with NaN, condition and shape errors"),
    ("elementwise_classification", "Tensor.isfinite", "backend/test_ops::TestOps.test_isfinite",
     "FP32", "TypedTensor.isnan; isinf; isfinite; logical_not",
     "NaN truthiness, signed zero, infinity sign selection and finite classification"),
    ("elementwise_math", "Tensor.exp2", "backend/test_ops::TestOps.test_exp2",
     "bool, int8, uint8, FP16, BF16, FP32, FP64", "TypedTensor scalar math, min/max, sign, abs and rounding",
     "selected mixed powers, transcendental functions, half-even rounding, NaN, infinities and signed zero"),
]
FIELDS = ("id", "kind", "milestone", "source", "upstream_test", "dtype_scope", "device_scope",
          "mojo", "local_test", "cpu", "rtx", "contract")


def definitions(body):
    """Return class members and definitions with qualified names, without imports."""
    for node in body:
        if isinstance(node, ast.ClassDef):
            yield node.name, node
            for name, member in definitions(node.body):
                yield f"{node.name}.{name}", member
        elif isinstance(node, FUNCTION):
            yield node.name, node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            yield node.target.id, node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    yield target.id, node


def oracle_source(upstream):
    """Verify that each installed Python source file comes from the supplied tree."""
    oracle = distribution("tinygrad")
    if oracle.version != "0.14.0":
        raise ValueError(f"expected tinygrad 0.14.0, got {oracle.version}")
    package = Path(oracle.locate_file("tinygrad"))
    if Path(inspect.getfile(Tensor)).resolve() != (package / "tensor.py").resolve():
        raise ValueError("the loaded Tensor does not come from the installed oracle")
    for installed in sorted(package.rglob("*.py")):
        path = Path("tinygrad", installed.relative_to(package))
        if not (upstream / path).is_file() or (upstream / path).read_bytes() != installed.read_bytes():
            raise ValueError(f"pinned source differs from installed oracle: {path}")
    return package


@cache
def suite_tests(path):
    return [name for name, node in definitions(ast.parse(path.read_text()).body)
            if isinstance(node, FUNCTION) and name.split(".")[-1].startswith("test_")]


def test_ids(upstream, spec):
    suite, _, selected = spec.partition("::")
    if suite.endswith(".js"):
        path = Path("test", suite)
        if selected or not (upstream / path).is_file():
            raise ValueError(f"missing upstream suite {path}")
        return str(path)
    path = Path("test", f"{suite}.py")
    tests = suite_tests(upstream / path)
    if selected:
        if selected not in tests:
            raise ValueError(f"missing upstream test {path}::{selected}")
        return f"{path}::{selected}"
    return str(path)


def find_test(upstream, identifier, milestone):
    direct = DIRECT_TESTS.get(identifier)
    if direct:
        suite, case = direct
        return test_ids(upstream, f"{suite}::{case}")
    name = identifier.rsplit(".", 1)[-1].lower().strip("_")
    for suite in SUITES[milestone]:
        path = Path("test", f"{suite}.py")
        matches = [qualified for qualified in suite_tests(upstream / path)
                   if qualified.split(".")[-1] == f"test_{name}"]
        if len(matches) == 1:
            return f"{path}::{matches[0]}"
    return "-"


def dtype_test_ids(upstream):
    suite = "backend/test_dtype"
    path = Path("test", f"{suite}.py")
    nodes = dict(definitions(ast.parse((upstream / path).read_text()).body))
    test_ids(upstream, f"{suite}::TestDType.test_casts_to")
    return {getattr(dtypes, node.value.attr): f"{path}::{name.split('.')[0]}.test_casts_to"
            for name, node in nodes.items() if name.endswith(".DTYPE") and isinstance(node.value, ast.Attribute)}


def source_location(path, name, node):
    return f"{path}:{node.lineno}::{name}"


def inventory(upstream):
    package = oracle_source(upstream)
    public = [name for name in dir(Tensor) if not name.startswith("_")]
    overloads = {name for owner in Tensor.__mro__ if owner is not object for name, value in vars(owner).items()
                 if name.startswith("__") and name.endswith("__") and callable(value)}
    milestones = {name: milestone for milestone, names in TENSOR_GROUPS.items() for name in names.split()}
    if len(milestones) != sum(len(names.split()) for names in TENSOR_GROUPS.values()):
        raise ValueError("Tensor milestone overrides overlap")
    if extras := milestones.keys() - (set(public) | overloads):
        raise ValueError(f"unknown Tensor overrides: {sorted(extras)}")
    class_defs = {}
    for owner in Tensor.__mro__[:-1]:
        path = Path("tinygrad", Path(inspect.getfile(owner)).relative_to(package))
        nodes = dict(definitions(ast.parse((upstream / path).read_text()).body))
        if slots := nodes.get(f"{owner.__name__}.__slots__"):
            for slot in ast.literal_eval(slots.value):
                nodes[f"{owner.__name__}.{slot}"] = slots
        class_defs[owner] = path, nodes
    for name in sorted(set(public) | overloads):
        # TRACEMETA can install wrappers for inherited methods on Tensor.
        owner = next((cls for cls, (_, nodes) in class_defs.items() if f"{cls.__name__}.{name}" in nodes), None)
        if owner is None:
            raise ValueError(f"no pinned source declaration for Tensor.{name}")
        path, nodes = class_defs[owner]
        symbol = f"{owner.__name__}.{name}"
        identifier = f"Tensor.{name}"
        target = milestones[name] if name in milestones else MIXIN_MILESTONES[owner.__name__]
        devices = "per backend"
        if name == "decode_hevc_frame":
            devices = "NV with HEVC"
        elif name in {"image_conv2d", "image_dot"}:
            devices = "image-capable renderers"
        elif target == 20:
            devices = "transfers and sharding"
        yield (identifier, "overload" if name in overloads else "tensor", target,
               source_location(path, symbol, nodes[symbol]), find_test(upstream, identifier, target),
               "per operation", devices, BASELINE_ENTRY_POINTS.get(name, "-"),
               TENSOR_FIXTURES.get(name, "-"), "open", "open", "-")

    for identifier, (target, selected) in MODULES.items():
        path = Path("tinygrad", *identifier.split(".")).with_suffix(".py")
        if identifier == "nn":
            path = Path("tinygrad/nn/__init__.py")
        definitions_by_name = dict(definitions(ast.parse((upstream / path).read_text()).body))
        names = selected.split() if selected else [
            name for name in definitions_by_name if all(not part.startswith("_") for part in name.split("."))
            and ("." not in name or identifier == "nn.optim")
        ]
        for name in names:
            if identifier.startswith(("nn", "llm")):
                api = f"{identifier}.{name}"
            else:
                api = name
            if identifier == "engine.jit" and name == "_TinyJit.reset":
                api = "TinyJit.reset"
            if identifier == "uop.ops" and name == "UOp.variable":
                api = "Variable"
            mojo = {
                "nn.optim.SGD": "SGD", "nn.optim.Adam": "Adam", "nn.optim.AdamW": "AdamW",
                "nn.optim.Muon": "Muon", "nn.optim.LARS": "LARS", "nn.optim.LAMB": "LAMB",
                "nn.optim.Optimizer": "Optimizer", "nn.optim.Optimizer.step": "Optimizer.step",
                "nn.optim.Optimizer.zero_grad": "Optimizer.zero_grad",
                "nn.optim.OptimizerGroup": "OptimizerGroup",
                "nn.optim.OptimizerGroup.zero_grad": "OptimizerGroup.zero_grad",
                "nn.onnx.OnnxRunner": "OnnxRunner (selected FP32 inference ops)",
                "llm.gguf.gguf_load": "GGUFArchive (little-endian file input)",
                "llm.gguf.ggml_data_to_tensor": "GGUFArchive.load (selected encodings)",
                "llm.cli.SimpleTokenizer": "GGUFTokenizer (ASCII text)",
                "llm.cli.SimpleTokenizer.from_gguf_kv": "GGUFTokenizer",
                "llm.model.Transformer": "GGUFTransformer (single dense sequence)",
                "llm.model.Transformer.from_gguf": "GGUFTransformer",
                "nn.state.safe_load_metadata": "SafeArchive",
                "nn.state.safe_load": "SafeArchive.load",
                "nn.state.safe_save": "SafeWriter",
                "nn.state.get_state_dict": "Stateful + get_state_dict",
                "nn.state.get_parameters": "get_parameters (tracked FP32 leaves)",
                "nn.state.load_state_dict": "load_state_dict",
                "Buffer": "_Buffer",
                "TinyJit": "TinyJit (specialized FP32 schedules)",
                "TinyJit.reset": "TinyJit.reset",
                "function": "TinyJit graph-builder boundary",
                "Variable": "Variable (bounded integer); Dimension (bounded input shapes)",
                "UOp.bind": "Variable.bind (concrete integer)",
                "UOp.unbind": "BoundVariable.unbind",
                "UOp": "GraphSchedule + GraphNode + GraphValue (inspection)",
                "UOp.custom_kernel": "CustomKernel + Tensor.unsafe_launch_binary_kernel",
                "GlobalCounters": "ScheduleStats + GPUExecutionStats (per-stream subsets)",
                "cpu_profile": "profile_realize (host dispatch timing)",
                "least_upper_dtype": "promote_dtype (concrete dtypes)",
                "sum_acc_dtype": "TypedTensor.sum (typed accumulator)",
            }.get(api, NN_ENTRY_POINTS.get(api, "-"))
            yield (api, "api", target, source_location(path, name, definitions_by_name[name]),
                   find_test(upstream, api, target), "per operation", "per backend", mojo,
                   API_FIXTURES.get(api, "-"), "open", "open", "-")

    paths = sorted((upstream / "tinygrad/runtime").glob("ops_*.py"))
    if {path.stem[4:].upper() for path in paths} != RUNTIMES.keys():
        raise ValueError("runtime annotations differ from the pinned runtime modules")
    for path in paths:
        name = path.stem[4:].upper()
        cap, test = RUNTIMES[name]
        device = next(node for node in ast.parse(path.read_text()).body
                      if isinstance(node, ast.ClassDef) and node.name.lower() == f"{name.lower()}device")
        mojo, local = RUNTIME_ENTRY_POINTS.get(name, ("-", "-"))
        dtype = ("per renderer and architecture" if name not in {"DISK", "TINYFS", "NPY", "NULL", "RDMA"}
                 else "storage or transport format")
        default = "discovery candidate" if name in ALL_DEVICES else "explicit runtime"
        yield (f"runtime.{name}", "runtime", 22, source_location(path.relative_to(upstream), device.name, device),
               test_ids(upstream, test) if test else "-", dtype, name, mojo, local, "open", "open", f"{default}; {cap}")

    casts = dtype_test_ids(upstream)
    path = Path("tinygrad/dtype.py")
    nodes = dict(definitions(ast.parse((upstream / path).read_text()).body))
    for symbol, node in nodes.items():
        if not symbol.startswith("DTypes.") or not isinstance(node, ast.AnnAssign):
            continue
        name = symbol.split(".")[1]
        dtype = getattr(dtypes, name)
        if dtype not in dtypes.all:
            continue
        test = casts.get(dtype)
        if test is None:
            test = test_ids(upstream, f"backend/test_dtype::TestFp8sConversions.test_float_to_{name}")
        mojo, local = ("-", "-")
        if name in CONCRETE_DTYPES:
            mojo, local = f"TypedTensor[.{name}]", "tests/run_dtype_matrix.mojo"
        yield (f"dtype.{name}", "dtype", 4, source_location(path, symbol, node), test, name, "per renderer and architecture",
               mojo, local, "open", "open", f"{dtype.bitsize}-bit scalar")

    for case, target, symbol, test, mojo, local, cpu, rtx, contract in BEHAVIORS:
        scope = BEHAVIOR_DTYPES.get(case, "float32")
        upstream_test = test_ids(upstream, test) if test != "-" else "-"
        devices = "CPU, two RTX devices" if target == 20 else "CPU, RTX"
        if case == "gguf_tokenizer_ascii":
            devices = "CPU (host tokenizer)"
        yield (case, "behavior", target, symbol, upstream_test, scope, devices, mojo, local, cpu, rtx, contract)

    yield ("runtime_copy_execution", "behavior", 22, "runtime.CPU",
           test_ids(upstream, "backend/test_jit::TestJit.test_simple_jit"),
           "float32, int32, bool", "CPU, CUDA, HIP, Metal", "GPU + Tensor + TypedTensor",
           "tests/compare_runtime.py:arithmetic", "oracle-pass", "blocked",
           "allocation, independent copies, strided values, execution, GPU synchronization and stream counters; see per-runtime evidence")
    yield ("disk_mapped_regions", "behavior", 22, "runtime.DISK",
           test_ids(upstream, "unit/test_disk_tensor::TestDiskTensor.test_assign_to_bitcast_view"),
           "uint8, int32, float16", "DISK, CPU, CUDA, HIP, Metal", "DiskTensor",
           "tests/compare_runtime.py:disk_contract", "oracle-pass", "blocked",
           "mapped allocation, byte ranges, view aliases, bitcast assignment, writeback and independent copies")
    yield ("null_schedule_inspection", "behavior", 22, "runtime.NULL",
           test_ids(upstream, "null/test_schedule::TestSimpleSchedule.test_reduce_doesnt_split"),
           "float32", "NULL oracle, CPU graph inspection", "inspect_schedule",
           "tests/compare_runtime.py:null_contract", "oracle-pass", "unrun",
           "inspect a pointwise dispatch repeatedly without Mojo realization; tinygrad NULL rejects copyout")
    yield ("python_reference_execution", "behavior", 22, "runtime.PYTHON",
           test_ids(upstream, "backend/test_custom_kernel::TestCustomKernel.test_simple_reshape"),
           "float32, int32, bool", "PYTHON oracle, CPU", "Tensor + TypedTensor",
           "tests/compare_runtime.py:arithmetic", "oracle-pass", "unrun",
           "numeric copy and execution compared with the interpreted upstream runtime")

    yield ("typed_movement", "behavior", 5, "Tensor.permute", test_ids(upstream, "backend/test_ops::TestOps.test_permute"),
           "int32, bool, float32 bridge", "CPU, RTX", "TypedTensor; Tensor.as_typed; Tensor.from_typed",
           "tests/test_training.mojo:test_movement_edges", "native-pass", "blocked",
           "logical values, integer precision, writes through aliases, and saved forward values across the FP32 bridge")

    for case, symbol, test, scope, mojo, contract in DTYPE_BEHAVIORS:
        yield (case, "behavior", 4, symbol, test_ids(upstream, test), scope, "CPU, RTX", mojo,
               "tests/run_dtype_matrix.mojo", "oracle-pass", "blocked", contract)

    for case, symbol, test, scope, mojo, contract in ELEMENTWISE_BEHAVIORS:
        yield (case, "behavior", 6, symbol, test_ids(upstream, test), scope, "CPU, RTX", mojo,
               "tests/run_dtype_matrix.mojo:check_elementwise", "oracle-pass", "blocked", contract)

    yield ("elementwise_backward", "behavior", 6, "Tensor.div",
           test_ids(upstream, "backend/test_ops::TestOps.test_div"), "float32", "CPU, RTX",
           "Tensor pointwise math and backward", "tests/run_fixtures.mojo:elementwise_backward",
           "oracle-pass", "blocked", "transcendental and division gradients through a strided view and broadcast")

    yield ("typed_reductions", "behavior", 7, "Tensor.sum",
           test_ids(upstream, "backend/test_ops::TestOps.test_sum_dtype_arg"),
           "bool, int8, int16, int32, uint8, uint32, float16, float32", "CPU, RTX",
           "TypedTensor.sum + TypedTensor.sum_as + TypedTensor.prod + TypedTensor.prod_as + TypedTensor.mean + TypedTensor.any + TypedTensor.all",
           "tests/run_fixtures.mojo:typed_reductions", "oracle-pass", "blocked",
           "accumulator promotion, explicit dtype, integer product overflow, half accumulation, boolean identities")

    yield ("typed_scans", "behavior", 7, "Tensor.cummax",
           test_ids(upstream, "backend/test_ops::TestOps.test_cummax"),
           "int8, int32, float32", "CPU, RTX",
           "TypedTensor.cumsum + TypedTensor.cumprod + TypedTensor.cummax + TypedTensor.cummin",
           "tests/run_fixtures.mojo:scans_ordering", "oracle-pass", "blocked",
           "negative axis, transposed input, first prefix extrema index, empty sum scan")

    yield ("typed_ordering", "behavior", 7, "Tensor.topk",
           test_ids(upstream, "backend/test_ops::TestOps.test_topk"),
           "int8, int32, float32 (empty argmax)", "CPU, RTX",
           "TypedTensor.sort + TypedTensor.argsort + TypedTensor.topk + TypedTensor.argmax + TypedTensor.argmin",
           "tests/run_fixtures.mojo:scans_ordering", "oracle-pass", "blocked",
           "stable ties in both directions, top and bottom selection, empty and flattened arg reductions, invalid top-k options")

    indexed = (
        ("indexed_reads", "__getitem__", "backend/test_ops::TestOps.test_slice_fancy_indexing_with_tensors",
         "float32, int32 indices", "Tensor.index + Tensor.backward", "indexed_reads",
         "broadcast and separated axes, negative, repeated and empty indices, seeded gradient through a view"),
        ("indexed_gather", "gather", "backend/test_ops::TestOps.test_gather",
         "float32, int64 indices", "Tensor.gather + Tensor.backward", "gather_mask",
         "repeated and out-of-bounds indices, seeded gradient on a reversed view, reject float index"),
        ("indexed_mask", "masked_select", "backend/test_ops::TestOps.test_masked_select_size",
         "float32, bool mask", "Tensor.masked_select + Tensor.backward", "gather_mask",
         "broadcast mask, logical order, truncation and padding, empty output, gradient, reject integer mask"),
        ("indexed_writes", "__setitem__", "backend/test_setitem::TestSetitem.test_setitem_overlapping_indices",
         "float32, int32 indices", "Tensor.assign + Tensor.set_index", "indexed_writes",
         "overlapping source and destination, last-write wins through a transposed alias, invalid shape"),
        ("indexed_scatter", "scatter", "backend/test_ops::TestOps.test_scatter",
         "float32, int32 indices", "Tensor.scatter + Tensor.backward", "scatter_updates",
         "repeated and out-of-range indices, source cropping, gradient for the winning write"),
        ("indexed_scatter_sum", "scatter_reduce", "backend/test_ops::TestOps.test_scatter_reduce",
         "float32, int8, int32 indices", "Tensor.scatter_sum; TypedTensor.scatter_sum", "scatter_updates",
         "sum repeated writes with and without base, FP32 gradients and promoted INT8 accumulation"),
        ("indexed_cat", "cat", "backend/test_ops::TestOps.test_cat",
         "float32, int16, int32", "Tensor.cat; TypedTensor.cat", "concat_split",
         "concatenate a reversed operand, seeded gradients for both operands, mixed integer dtype"),
        ("indexed_split", "split", "backend/test_ops::TestOps.test_split",
         "float32, int32", "Tensor.split; TypedTensor.split", "concat_split",
         "explicit zero-length part, fixed size with remainder, write through returned slice"),
    )
    for case, symbol, test, scope, mojo, fixture, contract in indexed:
        yield (case, "behavior", 8, f"Tensor.{symbol}", test_ids(upstream, test), scope, "CPU, RTX",
               mojo, f"tests/run_fixtures.mojo:{fixture}", "oracle-pass", "blocked", contract)

    yield ("dtype_fp8_native_restriction", "behavior", 4, "dtype.fp8e4m3", "-",
           "FP8 E4M3", "CPU, sm_120 PTX renderer", "TypedTensor",
           "tests/compare_tinygrad.py:check_unsupported_dtypes", "compile-pass", "compile-pass",
           "local compile-time rejection and reference native capability metadata; emulation remains open")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help=f"source tree for tinygrad commit {PIN}")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--write", action="store_true", help="update the tracked report")
    output.add_argument("--check", action="store_true", help="fail if the tracked report is stale")
    args = parser.parse_args()
    try:
        rows = list(inventory(args.upstream))
        ids = [row[0] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate inventory IDs")
        mapped = {f"Tensor.{name}" for name in TENSOR_FIXTURES} | API_FIXTURES.keys()
        if missing := mapped - set(ids):
            raise ValueError(f"fixture mappings reference unknown symbols: {sorted(missing)}")
        if missing := {row[3] for row in rows if row[1] == "behavior"} - set(ids):
            raise ValueError(f"behavior rows reference unknown symbols: {sorted(missing)}")
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    report = io.StringIO()
    writer = csv.writer(report, delimiter="\t", lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(rows)
    generated = report.getvalue()
    if args.check and REPORT.read_text() != generated:
        parser.exit(1, f"{REPORT.relative_to(ROOT)} is stale; rerun with --write\n")
    if not args.write and not args.check:
        sys.stdout.write(generated)
        return
    if args.write:
        REPORT.write_text(generated)
    counts = ", ".join(f"{kind}={count}" for kind, count in sorted(Counter(row[1] for row in rows).items()))
    print(f"tinygrad 0.14.0 ({PIN}): {counts}")


if __name__ == "__main__":
    main()
