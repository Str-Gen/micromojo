"""Exercise replay eligibility and device validation without GPU hardware."""

from collections import Counter
from unittest import TestCase, main

from tinygrad import dtypes
from tinygrad.helpers import Context, Target
from tinygrad.renderer.cstyle import CStyleLanguage, MetalRenderer

from compare_tinygrad import dtype_matrix, elementwise, random_streams, scope_metal, tensor_creation
from replay_support import check_gpu_placement


class TestReplaySupport(TestCase):
    def test_device_headers(self):
        first = "# MAX cuda device 0: RTX 5090"
        second = "# MAX cuda device 1: RTX 5090"
        check_gpu_placement(f"{first}\n{second}\n", 2, "cuda")
        for output in ("", first, f"{first}\n{first}", f"{second}\n{first}",
                       f"{first}\n{second.replace('cuda', 'hip')}"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                check_gpu_placement(output, 2, "cuda")
        with self.assertRaises(ValueError):
            check_gpu_placement(first, 1, "metal")
        with self.assertRaises(ValueError):
            check_gpu_placement(first, 0)

    def test_metal_scope(self):
        # Query the pinned renderer's policy without constructing its Metal compiler.
        renderer = MetalRenderer.__new__(MetalRenderer)
        CStyleLanguage.__init__(renderer, Target("METAL", arch="Apple9"))
        self.assertNotIn(dtypes.float64, renderer.supported_dtypes())
        self.assertIn(dtypes.bfloat16, renderer.supported_dtypes())
        omitted = []
        with Context(DEV="CPU"):
            full = {"dtype_matrix": dtype_matrix(), "elementwise": elementwise(),
                    "tensor_creation": tensor_creation(None), "random_streams": random_streams(None)}
            scoped = scope_metal(full, omitted)
        self.assertEqual(Counter(row[1] for row in omitted),
                         {"dtype_matrix": 36, "elementwise": 2, "tensor_creation": 1, "random_streams": 1})
        self.assertTrue(all(row[4] == "not-applicable" for row in omitted))
        self.assertEqual(scoped["dtype_matrix"]["float64_promote_int32"], "float64")
        self.assertIn("float32_cast_bfloat16", scoped["dtype_matrix"])
        self.assertNotIn("float64_cast_int32", scoped["dtype_matrix"])
        self.assertNotIn("float32_cast_float64", scoped["dtype_matrix"])
        changed = {name for name in scoped["random_streams"]
                   if scoped["random_streams"][name] != full["random_streams"][name]}
        self.assertEqual(changed, {"like"})


if __name__ == "__main__":
    main()
