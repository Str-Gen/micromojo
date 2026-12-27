"""Hopper BF16 product with runtime K and FP32 accumulation and output."""

from std.math import ceildiv
from std.utils import StaticTuple
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext, DeviceBuffer, GridBlockLaunchConfig
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.memory import external_memory
from layout import Coord, TileTensor, coord, row_major
from layout.tma_async import create_tensor_tile, create_tma_tile_template
from linalg.matmul.gpu.sm90.matmul import _get_c_smem_shape
from linalg.matmul.gpu.sm90.matmul_kernels import HopperMatmulSM90Kernel

comptime BF = DType.bfloat16
comptime Layout = type_of(row_major(Int64(0), Int64(0)))
comptime M, N, K, STAGES = 128, 256, 64, 4
comptime THREADS = 384
comptime SHAPE = _get_c_smem_shape[(M, N, K), BF, BF, DType.float32, STAGES, 1]()
comptime Product = HopperMatmulSM90Kernel[
    BF, BF, DType.float32, Layout, Layout, Layout, SHAPE[0], SHAPE[1],
    (M, N, K), (64, N, 16), (1, 1, 1), STAGES, THREADS,
]
comptime OUTPUT = coord[SHAPE[0], SHAPE[1] // Product.num_consumer]
comptime SWIZZLE = TensorMapSwizzle.SWIZZLE_128B
comptime Input[rows: Int] = type_of(create_tma_tile_template[BF, coord[rows, K], swizzle_mode=SWIZZLE]())
comptime Store = type_of(create_tma_tile_template[DType.float32, OUTPUT, __desc_shape=OUTPUT]())


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__llvm_arg_metadata(a, `nvvm.grid_constant`)
@__llvm_arg_metadata(b, `nvvm.grid_constant`)
@__llvm_arg_metadata(descriptor, `nvvm.grid_constant`)
def _run(
    a: Input[M], b: Input[N], descriptor: Store, c: TileTensor[DType.float32, Layout, MutAnyOrigin],
    rings: Int64, bias: ImmPointer[Float32, ImmUntrackedOrigin], stride: Int64,
):
    # The MAX kernel normally specializes the entire K extent. Drive
    # one four-stage ring at a time so tensor shapes stay dynamic.
    ref mem = external_memory[UInt8, address_space=.shared, alignment=128]().unsafe_bitcast[Product.SMem]()[]
    var group, lane, rm, rn, warp, leader = Product.common_kernel_init()
    var pipe = mem.create_pipeline()
    var ready = Product.TMABarrier(pipe, Product.num_consumer, 1)
    var lhs, rhs = Product.build_tma_loaders(a, b, rm, rn)
    Product.pipeline_init()
    if group == 0:
        _ = Product.setup_producer()
        if warp == 0 and leader:
            # TMA returns zero for K slices past the end of the descriptor.
            for i in range(Int(rings)):
                Product.producer_main_loop_pipeline[num_k_iters=STAGES](
                    block_idx.y * M, block_idx.x * N, i * STAGES, lhs, rhs, ready,
                    pipe, mem.a_tiles(), mem.b_tiles(),
                )
    else:
        var w, acc, _ = Product.setup_consumer(group)
        Product.consumer_arrive_empty_barriers(lane, pipe)
        var mma = Product.WgmmaOp()
        _ = acc.fill(0.0)
        for _ in range(Int(rings)):
            comptime for j in range(STAGES):
                var slot = pipe.acquire_consumer()
                Product.wgmma(mma, w, mem.a_tiles().slice[1](j)[0], mem.b_tiles().slice[1](j)[0], acc)
                # One arrival per consumer warp group, after its MMA wait.
                if lane == 0:
                    slot.arrive()
                slot^.release_without_signal()

        def apply[dt: DType, width: SIMDLength, *, alignment: Int](
            index: Coord, value: SIMD[dt, width],
        ) {var} -> SIMD[dt, width]:
            if stride >= 0:
                var offset = Int(index[0]) * Int(stride) + Int(index[1])
                return value + bias.unsafe_offset(offset).unsafe_load[width=width]().cast[dt]()
            return value

        Product.consumer_output[has_compute_fn=True](
            descriptor, c, mem.c_tile(), acc, lane, w, thread_idx.x - 128, block_idx.y, block_idx.x, compute_fn=apply,
        )


def hopper(
    ctx: DeviceContext[], pair: DeviceBuffer[.float32], output: DeviceBuffer[.float32],
    extra: DeviceBuffer[.float32], stride: Int64, m: Int, n: Int, k: Int, padded: Int,
) raises:
    # Each sub-buffer is indexed in BF16 elements. The second operand
    # starts after the padded rows of the first even for a 96-row pack.
    var x = pair.create_sub_buffer[BF](0, m * k)
    var y = pair.create_sub_buffer[BF](padded * k, n * k)
    var a = TileTensor(x, row_major(Int64(m), Int64(k))).as_imm()
    var b = TileTensor(y, row_major(Int64(n), Int64(k))).as_imm()
    var c = TileTensor(output, row_major(Int64(m), Int64(n)))
    var left = create_tensor_tile[coord[M, K], swizzle_mode=SWIZZLE](ctx, a)
    var right = create_tensor_tile[coord[N, K], swizzle_mode=SWIZZLE](ctx, b)
    var store = create_tma_tile_template[DType.float32, OUTPUT, __desc_shape=OUTPUT]()
    ctx.enqueue_function[_run](
        left, right, store, c.as_unsafe_any_origin(), Int64(ceildiv(k, K * STAGES)), extra, stride,
        execution_config=GridBlockLaunchConfig(
            grid_dim=(n // N, m // M), block_dim=THREADS, shared_mem_bytes=Product.SMem.storage_size(),
        ),
    )
