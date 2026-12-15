"""Run import checks in a fresh interpreter, isolated from pytest module state."""

import subprocess
import sys


def run_fresh_python(code: str) -> None:
    subprocess.run([sys.executable, "-c", code], check=True)
