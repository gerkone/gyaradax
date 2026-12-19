"""Small SASS samples to test the spill gate without a CUDA toolkit."""

import unittest
from unittest.mock import patch

import compare_codegen as codegen


class TestSpillCheck(unittest.TestCase):
    def check(self, extra=""):
        sass = f"""Function : sweep
        /*0010*/ STL [R1], R4 ;
        /*0020*/ BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0030*/ LDL.64 R4, [R1] ;
        /*0040*/ @P2 BRA 0x30 ;
        {extra}
        /*0060*/ BRA.U !UP0, 0x20 ;
        /*0070*/ STL [R1], R4 ;
        """
        image = ("module", "sm_90", {"sweep": "STACK:8"}, {"sweep": "sbp::sbp_volume<A>"})
        with patch.object(codegen, "images", return_value=[image]), patch.object(
            codegen.subprocess, "check_output", return_value=sass
        ):
            return codegen.check_spills("example.so", "sbp_volume")

    def test_invariant_saved_outside_loop(self):
        self.assertTrue(self.check())

    def test_predicated_store_inside_loop(self):
        self.assertFalse(self.check("/*0050*/ @!P0 STL.64 [R1], R4 ;"))

    def test_unknown_loop_fails_closed(self):
        with self.assertRaises(ValueError):
            codegen.loop_accesses("/*0000*/ BRA 0x0 ;")


if __name__ == "__main__":
    unittest.main()
