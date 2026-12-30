"""Offline sweep launch and spatial work counts from the CUDA scheduling headers.

All sweep counts, including partial_tiles (short strips and/or mode tails),
are per spatial plane, before species, velocity and mu replication. Grid and
block are the actual 3D launch dimensions. Open halos count requested samples
zero-filled at physical boundaries, excluding unused storage and padding.

volume includes wide (schedule choice), correction_samples (extra stream tap),
closure_samples, peer_samples, peer_taps, synthesis_samples (open face with
a slot), active_samples and correction_loads (interior plus valid correction
halos). project includes complete_windows. topology.open_faces counts all
negative links, including inactive modes. topology.synthesis_faces counts
only those with a slot. incident_cells is the union of left and right
windows at solve cells. active_dmma_blocks excludes warps with no incident
window and counts each direction separately for a split solve. The face
factor rank is independent of volume rank. The native closure reports no fields launch,
peer or closure samples.

solve.variant is dmma_register, dmma_split, dmma, scalar_cached or scalar.
sm approximates the loaded kernel's PTX version. A binary compiled for an
older target can take the scalar path on newer hardware. No CUDA runtime, GPU or installed backend library is needed.
"""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import numpy as np


@cache
def executable(family):
    root = Path(__file__).resolve().parents[1] / "backends" / "cuda_kernels"
    source = root / f"include/gyaradax/analysis/{family}.cpp"
    include = root / "include"
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        raise RuntimeError("Stencil analysis requires a C++20 compiler")
    prefix = Path(os.environ.get("CUDA_HOME", sys.prefix))
    headers = [
        prefix / "targets/x86_64-linux/include",
        prefix / "include",
        Path("/usr/local/cuda/include"),
    ]
    flags = [compiler, "-std=c++20", "-O2", f"-I{include}"]
    for path in headers:
        if (path / "cuda_runtime.h").is_file():
            flags.append(f"-I{path}")
            if (path / "cccl").is_dir():
                flags.append(f"-I{path / 'cccl'}")
            break
    digest = hashlib.sha256(repr(flags).encode())
    for path in [source, *sorted(include.rglob("*.cuh"))]:
        digest.update(path.read_bytes())
    cache = Path(tempfile.gettempdir()) / f"gyaradax-analysis-{os.getuid()}"
    cache.mkdir(mode=0o700, exist_ok=True)
    info = cache.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"Unsafe analysis executable cache {cache}")
    exe = cache / digest.hexdigest()
    if not exe.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            out = Path(tmp) / "manifest"
            result = subprocess.run(
                [*flags, str(source), "-o", str(out)], check=False, capture_output=True, text=True
            )
            if result.returncode:
                raise RuntimeError(
                    f"Could not build stencil analysis with CUDA headers\n{result.stderr}"
                )
            out.replace(exe)
    return exe


def sbp_manifest(
    *,
    links,
    face_slot,
    correction_row,
    active,
    ns,
    na,
    nv,
    nm,
    rank,
    upwind,
    collisions,
    apar,
    conserve,
    paired,
    ke,
    ko,
    poles,
    sm,
    shared_sm,
    shared_block,
    reserved,
    nf,
    face_rank,
    face_paired,
    native,
    projected,
    mode_taps,
):
    """Report one volume sweep and, for upwind, projection and pole solve."""
    arrays = [np.asarray(a).reshape(-1) for a in (links, face_slot, correction_row, active)]
    nk = arrays[-1].size
    if [a.size for a in arrays] != [2 * nk, 2 * nk, ns, nk]:
        raise ValueError("Expected links and face_slot of size 2*nk, correction_row of size ns")
    if min(shared_sm, shared_block) <= 0 or reserved < 0:
        raise ValueError("Invalid shared memory limits")
    values = (
        ns,
        nk,
        na,
        nv,
        nm,
        rank,
        upwind,
        collisions,
        apar,
        conserve,
        paired,
        ke,
        ko,
        poles,
        sm,
        shared_sm,
        shared_block,
        reserved,
        nf,
        face_rank,
        face_paired,
        native,
        projected,
        mode_taps,
    )
    data = "\n".join(" ".join(str(int(x)) for x in row) for row in (values, *arrays))
    result = subprocess.run(
        [executable("sbp")], input=data, check=False, capture_output=True, text=True
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"SBP analysis exited with {result.returncode}")
    return json.loads(result.stdout)
