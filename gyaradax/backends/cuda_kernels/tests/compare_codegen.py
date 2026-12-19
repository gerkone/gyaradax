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


def images(library):
    """Yield extracted cubins, their resource records and demangled names."""
    with TemporaryDirectory() as work:
        subprocess.run(["cuobjdump", "-xelf", "all", library.resolve()], cwd=work,
                       stdout=subprocess.DEVNULL, check=True)
        for obj in Path(work).glob("*.cubin"):
            arch = obj.stem.split(".")[-1]
            usage = subprocess.check_output(["cuobjdump", "-res-usage", obj], text=True)
            resources = dict(re.findall(r"^ Function (\S+):\n +(.+)$", usage, re.M))
            symbols = subprocess.check_output(
                ["c++filt", "-p"], input="".join(f"{n}\n" for n in resources), text=True
            ).splitlines()
            names = dict(zip(resources, symbols, strict=True))
            yield obj, arch, resources, names


def family(symbol):
    return symbol.split("<", 1)[0].split("::")[-1].split()[-1]


def kernels(library):
    result = defaultdict(Counter)
    for obj, arch, resources, names in images(library):
        sections = subprocess.check_output(["readelf", "-WS", obj], text=True,
                                            stderr=subprocess.DEVNULL)
        data = obj.read_bytes()
        for name, pos, size in re.findall(
            r"\] \.text\.(\S+) +PROGBITS +\w+ +(\w+) +(\w+)", sections
        ):
            if name not in resources:
                continue  # device helper
            start = int(pos, 16)
            binary = data[start : start + int(size, 16)]
            # strip template arguments, namespaces and return type
            symbol = names.pop(name)
            result[arch, family(symbol)][sha256(binary).digest(), resources[name]] += 1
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


def loop_accesses(sass):
    """Identify local-memory instructions within a barrier-containing back edge."""
    barriers, branches, local = [], [], []
    for pc, op, operands in re.findall(
        r"/\*([0-9a-f]+)\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\s+([^;\n]*);", sass
    ):
        pc = int(pc, 16)
        if op.startswith("BAR.SYNC"):
            barriers.append(pc)
        elif op.startswith("BRA"):
            target = re.search(r"0x[0-9a-f]+", operands)
            if target and int(target[0], 16) < pc:
                branches.append((int(target[0], 16), pc))
        elif op.split(".")[0] in ("LDL", "STL"):
            local.append((pc, op))
    loops = [(lo, hi) for lo, hi in branches if any(lo <= b <= hi for b in barriers)]
    if not loops:
        raise ValueError("Cannot identify a sweep loop with a block barrier")
    return [(pc, op) for pc, op in local if any(lo <= pc <= hi for lo, hi in loops)]


def check_spills(library, target):
    checked = Counter()
    failures = reloads = 0
    for obj, arch, resources, names in images(library):
        selected = [name for name, symbol in names.items() if family(symbol) == target]
        if not selected:
            continue
        dump = subprocess.check_output(["cuobjdump", "-sass", obj], text=True)
        sections = dict(re.findall(r"Function : (\S+)\n(.*?)(?=Function : |\Z)", dump, re.S))
        for name in selected:
            checked[arch] += 1
            accesses = loop_accesses(sections[name])
            # local loads are counted, local stores fail the check
            reloads += any(op.startswith("LDL") for _, op in accesses)
            if any(op.startswith("STL") for _, op in accesses):
                failures += 1
                print(f"{arch} {names[name]} {resources[name]}")
                print("  " + " ".join(f"{op}@{pc:#x}" for pc, op in accesses))
    if not checked:
        raise ValueError(f"No {target} kernels found in {library}")
    print(f"{target} checked {dict(checked)}, {failures} images with local stores, "
          f"{reloads} with local loads in the sweep")
    return failures == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, nargs="?")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--check-spills", action="store_true", help="inspect one build's sweep loops")
    parser.add_argument("--kernel", default="sbp_volume", help="barrier-based sweep family to check")
    args = parser.parse_args()
    if args.check_spills:
        if args.baseline:
            parser.error("--check-spills takes a single library")
        passed = check_spills(args.candidate, args.kernel)
    else:
        if not args.baseline:
            parser.error("comparison requires a baseline and candidate")
        passed = compare(kernels(args.baseline), kernels(args.candidate))
    raise SystemExit(0 if passed else 1)
