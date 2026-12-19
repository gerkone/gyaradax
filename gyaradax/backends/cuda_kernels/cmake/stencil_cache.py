"""Package the exact sweep headers at build time and cache NVCC cubins at plan setup."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def bundle(root, output, nvcc, host, *options):
    """Freeze sources with the library so a later checkout cannot change the kernel ABI."""
    files = {"__main__.py": Path(__file__).read_bytes()}
    for directory in ("include", "kernels/native", "kernels/sbp"):
        for path in sorted((root / directory).rglob("*.cuh")):
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    files["selected.cu"] = (root / "kernels/selected.cu").read_bytes()
    files["compiler.json"] = json.dumps([nvcc, host, options]).encode()
    with zipfile.ZipFile(output, "w") as archive:
        for name, data in files.items():
            archive.writestr(zipfile.ZipInfo(name), data)


def compile_one(archive, sm, recipe, cache):
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as sources:
        nvcc, host, options = json.loads(sources.read("compiler.json"))
        env_flags = [os.getenv(k) for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")]
        flags = [*options, "-std=c++20", "--cubin", f"-arch=sm_{sm}", "-ccbin", host]
        versions = [subprocess.check_output([c, "--version"], text=True) for c in (nvcc, host)]
        inputs = json.dumps([digest, versions, flags, env_flags, recipe]).encode()
        key = hashlib.sha256(inputs).hexdigest()
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        if cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o077:
            raise PermissionError(f"Use a private stencil cache (mode 0700) at {cache}")
        target = cache / f"sm_{sm}-{key}.cubin"
        checksum = target.with_suffix(".sha256")
        with target.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (
                target.is_file()
                and checksum.is_file()
                and hashlib.sha256(target.read_bytes()).hexdigest() == checksum.read_text()
            ):
                return target
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                sources.extractall(tmp)
                work = Path(tmp)
                (work / "recipe.h").write_text(f"using Selected = {recipe};\n")
                binary = work / "selected.cubin"
                subprocess.run(
                    [nvcc, *flags, "-Iinclude", "selected.cu", "-o", binary],
                    cwd=tmp,
                    stdout=sys.stderr,
                    check=True,
                )
                signature = work / "checksum"
                signature.write_text(hashlib.sha256(binary.read_bytes()).hexdigest())
                binary.replace(target)
                signature.replace(checksum)
            return target


if __name__ == "__main__":
    if sys.argv[1] == "bundle":
        bundle(Path(sys.argv[2]), *sys.argv[3:])
    else:
        directory = os.environ.get("GYARADAX_STENCIL_CACHE")
        if not directory:
            directory = Path(tempfile.gettempdir()) / f"gyaradax-stencils-{os.getuid()}"
        print(compile_one(Path(sys.argv[0]), *sys.argv[1:], Path(directory).resolve()))
