"""Exercise specialization, reuse and recovery across compiler processes."""

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compare_codegen import loop_accesses


def main(bundle, family, sm):
    variants = {
        "native": ("native::Parallel", "1,1,1,0,0,1,1,1", "1,0,1,0,0,1,0,0", "linear_rhs_fused_kernel"),
        "es": (
            "electrostatic::Electrostatic",
            "0,1,1,0,0,16,0",
            "0,1,0,0,0,16,0",
            "linear_rhs_es_kernel",
        ),
        "sbp": ("sbp::VolumeSweep", "2,1,1,1,1,0,3", "2,1,1,0,0,0,0", "sbp_volume_measured"),
    }
    name, options, alternative, symbol = variants[family]
    with tempfile.TemporaryDirectory() as cache:

        def generate(selection=options):
            recipe = f"{name}<{selection}>"
            path = subprocess.check_output(
                [sys.executable, "-I", "-S", bundle, sm, recipe],
                env=dict(os.environ, GYARADAX_STENCIL_CACHE=cache),
                text=True,
            ).strip()
            return Path(path)

        with ThreadPoolExecutor(2) as pool:
            a, b = [task.result() for task in [pool.submit(generate), pool.submit(generate)]]
        assert a == b and list(Path(cache).glob("*.cubin")) == [a]
        before = a.stat()
        assert generate().stat().st_mtime_ns == before.st_mtime_ns
        other = generate(alternative)
        assert other != a and other.is_file()
        assert generate().stat().st_mtime_ns == before.st_mtime_ns
        a.write_bytes(b"interrupted write")
        assert generate() == a
        sass = subprocess.check_output(["cuobjdump", "-sass", a], text=True)
        assert sass.count("Function : ") == 1 and symbol in sass
        if family != "native":
            assert not any(op.startswith("STL") for _, op in loop_accesses(sass))


if __name__ == "__main__":
    main(*sys.argv[1:])
