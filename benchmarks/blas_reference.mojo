"""Direct cuBLAS comparison for row-major products with FP32 accumulation."""

from max.gpu.host import DeviceBuffer, DeviceContext
from _cublas.cublas import (
    Algorithm, ComputeType, _convert_to_cublas_datatype, _convert_to_cublas_transpose,
    check_cublas_error, cublasGemmEx, cublasHandle_t,
)
from linalg.matmul.vendor.blas import Backend, _ffi_void_ptr, _get_global_handle


def blas_handle(ctx: DeviceContext) raises -> cublasHandle_t[MutAnyOrigin]:
    return _get_global_handle[DType.float32, Backend.CUBLAS](ctx)._get_cublas()


def reference[dt: DType](
    handle: cublasHandle_t, a: DeviceBuffer[dt], b: DeviceBuffer[dt], c: DeviceBuffer[.float32],
    ta: Bool, tb: Bool, m: Int, n: Int, k: Int,
) raises:
    # Compute Cᵀ = op(B)ᵀ @ op(A)ᵀ with a persistent handle. The convenience
    # wrapper in the pinned MAX release clears a 32 MiB workspace per call.
    var one, zero = Float32(1), Float32(0)
    var dtype = _convert_to_cublas_datatype[dt]()
    check_cublas_error(cublasGemmEx(
        handle, _convert_to_cublas_transpose(tb), _convert_to_cublas_transpose(ta), Int32(n), Int32(m), Int32(k),
        _ffi_void_ptr(Pointer(to=one)), _ffi_void_ptr(b.unsafe_ptr()), dtype, Int32(k if tb else n),
        _ffi_void_ptr(a.unsafe_ptr()), dtype, Int32(m if ta else k), _ffi_void_ptr(Pointer(to=zero)),
        _ffi_void_ptr(c.unsafe_ptr()), _convert_to_cublas_datatype[DType.float32](), Int32(n),
        ComputeType.COMPUTE_32F, Algorithm.DEFAULT,
    ))
