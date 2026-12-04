"""Continue the 3559 centered-square slow branch through the end-row change and chain extension."""
import argparse
import csv
from pathlib import Path

import numpy as np

from exterior_return import Chain, center, overlap, pack
from gyaradax.core.jax_config import enable_x64


def run(lab, points, extents, output, native_ends_control):
    bundle = lab / 'issue201.I85RLq/issue201/out_3559'
    seed = pack(np.load(lab / f'issue201-field-space.CuzIdg/bulk/slow-{points}.npz')['g'])
    start = np.genfromtxt(lab / f'issue201-centered-square.CZIk36Oz/slow-{points}.csv',
                          delimiter=',', names=True)[-1]
    rate = complex(start['gamma'], start['omega'])
    prev_cells = 3*points
    fractions = (0.,) if native_ends_control else (0., .5, .8, .93, 1.)
    schedule = [(3, t) for t in fractions] + [(n, fractions[-1]) for n in extents]
    with output.open('w', buffering=1, newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['points', 'turns', 'end_fraction', 'gamma', 'omega', 'overlap',
                         'runner_up', 'direct_residual', 'damping_work', 'curvature_loss',
                         'random_work_balance_error', 'outer_pair_norm_fraction',
                         'central_three_damping_work', 'central_three_curvature_loss', 'cut_face_work'])
        for turns, fraction in schedule:
            grid = (lab / f'issue201-refinement.GUo30C/grid{points}' if turns == 3 else
                    lab / f'issue201-exterior.gO6D9q/grid{turns}')
            chain = Chain(bundle/'config.yaml', grid, turns, points, single_square_ends=fraction)
            injected = np.zeros_like(chain.W, dtype=complex)
            common_weight = center(chain.W, prev_cells)
            old_shape = seed.reshape(-1, prev_cells)
            center(injected, prev_cells)[:] = old_shape
            # At the end of the three-turn homotopy the slope is steep. Search
            # near the damped-branch reference as well as near the previous rate.
            shifts = [rate+1e-4j]
            if turns == 3 and fraction >= .8:
                shifts.append(-.032-.36j)
            options = []
            for shift in shifts:
                vals, vecs = chain.candidates(shift, injected.ravel(), count=6)
                for val, vec in zip(vals, vecs.T):
                    common = center(vec.reshape(chain.W.shape), prev_cells)
                    score = overlap(common*common_weight, old_shape*common_weight)
                    if all(abs(val-other[1]) > 1e-7 for other in options):
                        options.append((score, val, vec))
            options.sort(key=lambda row: row[0], reverse=True)
            score, next_rate, vec = options[0]
            if turns == 3 and fraction == 0:
                np.testing.assert_allclose(next_rate, rate, atol=1e-8, rtol=0.)
            assert score > .95 and score > options[1][0]+1e-4, (turns, fraction, score, options[1][:2])
            residual = np.linalg.norm(chain.direct(vec)-next_rate*vec)/np.linalg.norm(next_rate*vec)
            assert residual < 1e-8, residual
            work, loss, _ = chain.damping_budget(vec)
            cut = ['', '', '']
            random_error = ''
            if fraction == 1:
                rng = np.random.default_rng(3559)
                probe = (rng.normal(size=chain.W.shape)+1j*rng.normal(size=chain.W.shape))/chain.W
                probe[:, 2:-2] = 0
                measured, predicted, _ = chain.damping_budget(probe.ravel())
                random_error = abs(measured+predicted)/predicted
                assert random_error < 1e-10
                np.testing.assert_allclose(work, -loss, atol=2e-10, rtol=1e-9)
                if turns > 3:
                    cut = chain.damping_budget(vec, 3*points)
                    np.testing.assert_allclose(cut[0], cut[2]-cut[1], atol=2e-10, rtol=1e-9)
            weighted = vec.reshape(chain.W.shape)*chain.W
            outer = np.linalg.norm(weighted[:, :points])**2 + np.linalg.norm(weighted[:, -points:])**2
            row = [points, turns, fraction, next_rate.real, next_rate.imag, score, options[1][0],
                   residual, work, loss, random_error, outer/np.linalg.norm(weighted)**2, *cut]
            writer.writerow(row)
            print(row, flush=True)
            seed, rate, prev_cells = vec.copy(), next_rate, chain.ns


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--points', type=int, choices=[32, 48], default=32)
    parser.add_argument('--turns', type=int, nargs='*', default=[])
    parser.add_argument('--native-ends-control', action='store_true')
    args = parser.parse_args()
    if args.turns and (args.points != 32 or args.turns != list(range(5, args.turns[-1]+1, 2))):
        parser.error('extended exports require 32 points and consecutive odd lengths from five')
    enable_x64()
    run(args.lab, args.points, args.turns, args.output, args.native_ends_control)
