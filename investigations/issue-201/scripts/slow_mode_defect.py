"""Finite slow-eigenvalue displacement in the archived 3559 operator environment."""
import csv

import characteristic_ends as ends
import square as sq
from square import b, m, np, out, p


def contributions(left, vector, old_rate, new_rate, parts):
    pairing = np.vdot(left, vector)
    rows = []
    reconstructed = 0j
    for name, defect in parts.items():
        local = (left.conj() * defect).reshape(-1, sq.ns).sum(axis=0) / pairing
        for region, value in [('ends', local[[0, 1, -2, -1]].sum()),
                              ('interior', local[2:-2].sum())]:
            reconstructed += value
            rows.append(dict(points=m.points, term=name, rows=region,
                             delta_gamma=value.real, delta_omega=value.imag))
    np.testing.assert_allclose(reconstructed, new_rate - old_rate, rtol=0, atol=1e-8)
    return rows


def run():
    sq.configure(0.)
    b.A, b.B, b.C = b.A.conj().T.tocsc(), b.C.conj().T.tocsr(), b.B.conj().T.tocsr()
    adj, left, _ = b.solve(0, sq.value.conjugate() + 1e-5 + 1e-5j, None)
    np.testing.assert_allclose(adj, sq.value.conjugate(), rtol=0, atol=1e-9)
    adj_residual = b.A @ left + b.B @ (b.C @ left) - adj * left
    assert np.linalg.norm(adj_residual) < 1e-8 * abs(adj) * np.linalg.norm(left)

    path = out / f'characteristic-slow-{m.points}.csv'
    endpoint = np.genfromtxt(path, names=True, delimiter=',')[-1]
    assert endpoint['blend'] == 1.
    target = complex(endpoint['gamma'], endpoint['omega'])
    ends.configure(1.)
    value, vector, _ = b.solve(0, target + 1e-7 + 2e-7j, sq.x)
    np.testing.assert_allclose(value, target, rtol=0, atol=1e-9)
    trial, _ = ends.evaluate(vector)
    assert np.linalg.norm(trial - value * vector) < 1e-8 * abs(value) * np.linalg.norm(vector)
    g = p.unpack(vector)
    old = p.pack(sq.direct(g, 0.))
    square = p.pack(sq.direct(g, 1.))
    # At an end the inverse-r correction is disabled. Sum native damping
    # coefficients on each receiving row to extract its action on a constant
    # continuation of that row's own f. Keep all differences in the remainder.
    classes = np.asarray(m.pre['par_stencil_class']).ravel()
    native_damping = np.asarray(m.pre['s_upar_tab'] - m.pre_off['s_upar_tab'])
    row_sums = np.stack(
        [native_damping[..., i, cls, :].sum(axis=-1)
         for i, cls in enumerate(classes)], axis=3)
    row_sums[..., 2:-2] = 0
    f, _, _ = m.fields(g)
    removed_trace = -p.pack(row_sums[..., None, None] * np.asarray(f))
    rows = contributions(left, vector, sq.value, value, {
        'native_row_sum_removed': removed_trace,
        'remaining_damping_change': square - old - removed_trace,
        'streaming': trial - square,
    })
    with (out / f'slow-mode-defect-{m.points}.csv').open('w') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    run()
