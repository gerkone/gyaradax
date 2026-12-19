"""Communication checks on compiled sharded programs."""

import re

import numpy as np


def collective_sizes(compiled, operation):
    """Array sizes in synchronous and asynchronous collective instructions."""
    nbytes = {"c128": 16, "f64": 8, "c64": 8, "f32": 4}
    for line in compiled.splitlines():
        m = re.search(rf"= (.*?) {operation}(-start)?\(", line)
        if m:
            for dt, shape in re.findall(r"([a-z]+[0-9]*)\[([0-9,]*)\]", m.group(1)):
                count = np.prod([int(n) for n in shape.split(",") if n])
                yield int(count) * nbytes.get(dt, 8)
