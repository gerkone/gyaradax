"""Compare emitted CUDA instructions and resource usage across two release builds.

Kernel template names can change during refactoring. Compare multisets per
architecture and kernel family, then exercise dispatch separately through JAX.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def kernels(library):
    result = defaultdict(Counter)
    with TemporaryDirectory() as work:
        subprocess.run(["cuobjdump", "-xelf", "all", library.resolve()], cwd=work,
                       stdout=subprocess.DEVNULL, check=True)
        for obj in Path(work).glob("*.cubin"):
            arch = obj.stem.split(".")[-1]
            usage = subprocess.check_output(["cuobjdump", "-res-usage", obj], text=True)
            resources = dict(re.findall(r"^ Function (\S+):\n +(.+)$", usage, re.M))
            sections = subprocess.check_output(["readelf", "-WS", obj], text=True,
                                                stderr=subprocess.DEVNULL)
            data = obj.read_bytes()
            symbols = subprocess.check_output(
                ["c++filt", "-p"], input="".join(f"{n}\n" for n in resources), text=True
            ).splitlines()
            names = dict(zip(resources, symbols, strict=True))
            for name, pos, size in re.findall(
                r"\] \.text\.(\S+) +PROGBITS +\w+ +(\w+) +(\w+)", sections
            ):
                if name not in resources:
                    continue  # device helper
                start = int(pos, 16)
                binary = data[start : start + int(size, 16)]
                # Strip template arguments, namespaces and return type.
                symbol = names.pop(name)
                family = symbol.split("<", 1)[0].split("::")[-1].split()[-1]
                result[arch, family][sha256(binary).digest(), resources[name]] += 1
            if names:
                raise ValueError(f"Missing device text for {list(names)} in {obj.name}")
    if not result:
        raise ValueError(f"No compiled CUDA kernels found in {library}")
    return result


def compare(before, after):
    def resource_counts(images):
        counts = Counter()
        for (_, usage), count in images.items():
            counts[usage] += count
        return counts

    matches = resources = total = 0
    for arch, name in sorted(before.keys() | after.keys()):
        old, new = before[arch, name], after[arch, name]
        same = (old & new).total()
        matches += same
        resources += (resource_counts(old) & resource_counts(new)).total()
        total += max(old.total(), new.total())
        if old != new:
            print(f"{arch} {name}   {same} identical   "
                  f"{(old - new).total()} removed or changed   {(new - old).total()} new or changed")
    print(f"{resources}/{total} kernel images have matching resource records")
    print(f"{matches}/{total} kernel images have identical instructions and resources")
    return matches == total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if compare(kernels(args.baseline), kernels(args.candidate)) else 1)
