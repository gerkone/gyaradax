"""Emit the cuFFTDx row lengths for this checkout's dealiased grids."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from gyaradax.operators.precompute import extended_firstdim_fft_size


def row_sizes(max_nky: int) -> list[int]:
    lengths = {extended_firstdim_fft_size(n)[0] for n in range(1, max_nky + 1)}
    # Include a power of two that can fit every grid if an FFT needs a workspace.
    lengths.add(max(4, 1 << (3 * max_nky - 3).bit_length()))
    return sorted(lengths)


if __name__ == "__main__":
    print(", ".join(map(str, row_sizes(int(sys.argv[1])))))
