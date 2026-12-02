"""Summarize signed source attributions in the late zonal field."""
import argparse
import csv
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np


def score(folder, dest):
    rows = []
    for path in sorted(folder.glob('s*-v*-t*-*.npz')):
        ns, nv, start, end = map(int, re.fullmatch(r's(\d+)-v(\d+)-t(\d+)-(\d+)', path.stem).groups())
        with np.load(path) as a:
            t, y = a['t'], a['y']
            np.testing.assert_array_equal(t, np.arange(801)/8)
            np.testing.assert_array_equal(y[t <= start, 1:5], 0.)
            signed = np.trapezoid(y[t >= 80].real, t[t >= 80], axis=0)/20
            rows.append(dict(ns_ref=ns, nv_ref=nv, source_start=start, source_end=end,
                             **dict(zip(a['columns'][1:], signed[1:])),
                             max_split_error=np.max(abs(y[:, 1:4].sum(axis=1)-y[:, 4])),
                             max_reference_field_error=float(a['fine_error'])))
    with dest.with_suffix('.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

    periods = sorted({(r['source_start'], r['source_end']) for r in rows})
    fig, axes = plt.subplots(len(periods), 1, figsize=(7, 1.4+2.55*len(periods)),
                             layout='constrained', squeeze=False)
    for (lo, hi), ax in zip(periods, axes[:, 0]):
        pair = [r for r in rows if (r['source_start'], r['source_end']) == (lo, hi)]
        x = np.arange(4)
        width = .8/len(pair)
        for i, r in enumerate(pair):
            vals = [1000*r[k] for k in ('reference', 'distortion', 'feedback', 'direct')]
            ax.bar(x+(i-(len(pair)-1)/2)*width, vals, width,
                   label=f"{r['ns_ref']} × {r['nv_ref']}")
        ax.axhline(0, color='.3', lw=.8)
        ax.set_xticks(x, ['Refined structure', 'Grid distortion', 'Prior damping', 'Interval total'])
        ax.set(title=f'Barely passing source from t = {lo} to {hi}',
               ylabel='Late potential shift (×10⁻³)')
    axes[0, 0].legend(title='Undamped reference', frameon=False)
    fig.savefig(dest.with_suffix('.png'), dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('destination', type=Path)
    args = p.parse_args()
    score(args.folder, args.destination)
