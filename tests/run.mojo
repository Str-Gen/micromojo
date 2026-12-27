"""Compile once and exercise the complete library and architecture ramp."""

from micromojo import gpu_target_available
import architecture_ramp
import test_attention
import test_bf16
import test_capture
import test_dense_jepa
import test_fusion
import test_gemm
import test_jepa
import test_jepa_mixed
import test_lejepa
import test_moe
import test_movement
import test_nn
import test_one_cycle
import test_random
import test_recompute
import test_resume
import test_rows
import test_sequence
import test_yolov8


def main() raises:
    test_random.main()
    test_gemm.main()
    test_movement.main()
    test_rows.main()
    test_fusion.main()
    test_nn.main()
    test_jepa.main()
    test_jepa_mixed.main()
    test_dense_jepa.main()
    test_lejepa.main()
    test_attention.main()
    test_bf16.main()
    test_capture.main()
    test_one_cycle.main()
    test_recompute.main()
    test_resume.main()
    test_moe.main()
    test_sequence.main()
    test_yolov8.main()
    architecture_ramp.run(False)
    comptime if gpu_target_available():
        architecture_ramp.run(True)
    print("All checks passed")
