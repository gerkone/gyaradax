"""Run the collision validation drivers (S1, S2) with a chosen parallel closure; outputs go to ./validation/<closure>.

Usage: PYTHONPATH=<code>:<repo>/scripts/validation python run_validation.py CLOSURE CASE [GRID]
"""

import os
import sys

import common as cm
import collisions as drv

closure, case = sys.argv[1], sys.argv[2]
grid = sys.argv[3] if len(sys.argv) > 3 else "base"
cm.DATA = os.path.abspath(os.path.join("validation", closure))
os.makedirs(os.path.join(cm.DATA, drv.GROUP), exist_ok=True)
if closure != "native":
    setup = cm.gyaradax_setup
    cm.gyaradax_setup = lambda c, **kw: setup(c, parallel_closure=closure, sbp_origin="constrained", **kw)

from gyaradax.core.jax_config import enable_x64

enable_x64()
{"s1": lambda: drv.gyx_s1(grid), "s2": drv.gyx_s2}[case]()
