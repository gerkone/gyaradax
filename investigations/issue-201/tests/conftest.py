import importlib.util
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2]
for path in (here.parent / "prototype", here.parent / "scripts", root):
    sys.path.insert(0, str(path))

# the solver's unit-test fixtures, under a name that does not clash with this file
_spec = importlib.util.spec_from_file_location("solver_conftest", root / "tests/conftest.py")
_unit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_unit)
noisy_case = _unit.noisy_case
