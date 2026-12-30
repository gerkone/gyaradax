"""Run the verification suite on the staggered operator."""

import sys

from verification.__main__ import main

from .cases import CASES

if __name__ == "__main__":
    operator = "verification.staggered.checks.adapter:Staggered"
    sys.exit(main(cases=CASES, operator=operator, prog="python -m verification.staggered.checks"))
