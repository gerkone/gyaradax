"""Case 3559 open-face test. Run in the archived square.py driver environment."""
import csv

import square as sq
from square import b, c, j, m, np, out, p, sp, ns
from gyaradax.core.state import GKPre

# Five row classes on the three-turn open chain, with taps -4 through 4.
classes = np.asarray(m.pre['par_stencil_class']).ravel()
np.testing.assert_array_equal(classes, np.r_[0, 1, np.full(ns-4, 2), 3, 4])
coeff = [8/12, -1/12]
Q = c.centered(ns, coeff).toarray()
rows = [0, 1, ns//2, ns-2, ns-1]
table = np.zeros((5, 9))
for cls, i in enumerate(rows):
    for k in range(max(0, i-4), min(ns, i+5)):
        table[cls, 4+k-i] = Q[i, k]
np.testing.assert_allclose(Q+Q.T, 0, atol=1e-15)
np.testing.assert_allclose(Q.sum(axis=1), np.r_[.5, np.zeros(ns-2), -.5], atol=1e-15)
face = np.zeros((5, 9))
face[[0, -1], 4] = .5
U = m.pre['upar']
F = m.axis(m.p.signz, 0)/m.axis(m.p.tmp, 0)*m.pre['fmaxwl']
params = dict(m.pre_off.items())
stream = (U*table - j.abs(U)*face)/c.ds
params.update(s_upar_tab=stream, s_t7_tab=F*stream)
new_pre = GKPre(params)
kin, field, C, no_square = c.spectral.assemble(new_pre)
assert (C != c.C).nnz == 0

def configure(a):
    sq.configure(a)
    b.A = b.A + a*(kin-sq.ao)
    b.B = b.B + a*sp.hstack([field-sq.bo, sp.csr_matrix((p.n,ns))], format='csr')

def edge(q):
    return c.axis_apply(q, 3, coeff, c.edge_adjust(ns, coeff))/c.ds

def evaluate(x):
    g = p.unpack(x)
    f, phi, apar = m.fields(g)
    psi = np.asarray(m.pre['bessel']*phi)
    h = np.asarray(f+F*psi)
    w = np.asarray(sq.w)
    denom = float(j.vdot(w*f,f).real+j.sum(m.vol*(m.pol*abs(phi.ravel())**2+m.mag*abs(apar.ravel())**2)))
    def work(rate):
        return np.vdot(w*h,rate).real/denom
    face_rate = -np.asarray(abs(U))*h*c.face.reshape(1,1,1,ns,1,1)/(2*c.ds)
    bulk = np.asarray(U)*(edge(np.asarray(f))+np.asarray(F)*edge(psi))
    terms = m.diag.linear_rhs(f,phi,m.geo,m.p,m.pre,apar=apar)
    other = sum(t for k,t in terms.items() if k not in ('I_par_streaming_plus_diss','VII_landau_phi'))
    y = other+bulk+face_rate+sq.damping(f)
    np.testing.assert_allclose(np.linalg.norm(y-no_square(g)-sq.damping(f))/np.linalg.norm(y),0,atol=2e-10)
    wU = w*np.asarray(U)
    weight_comm = .5*np.vdot(h,wU*edge(h)-edge(wU*h)).real/denom
    field_comm = work(np.asarray(U)*(np.asarray(F)*edge(psi)-edge(F*psi)))
    np.testing.assert_allclose(work(bulk),weight_comm+field_comm,atol=2e-10)
    return p.pack(y), dict(face=work(face_rate),weight_comm=weight_comm,field_comm=field_comm,
                           square=sq.work(g),trapping=work(terms['IV_trapping']),
                           drive=work(terms['V_drive_chi']),other=work(other-terms['IV_trapping']-terms['V_drive_chi']))

def run():
    x, lam = sq.x, sq.value
    configure(1.)
    probe = sq.probe
    actual, _ = evaluate(probe)
    assert np.linalg.norm(b.A@probe+b.B@(b.C@probe)-actual)/np.linalg.norm(actual)<2e-12
    a, slope, step, overlap = 0., 0j, .12, 1.
    with (out/f'characteristic-{sq.branch}-{m.points}.csv').open('w',buffering=1) as fp:
        while True:
            actual, budget = evaluate(x)
            y = (1-a)*p.pack(sq.direct(p.unpack(x),0.))+a*actual
            err = np.linalg.norm(y-lam*x)/np.linalg.norm(lam*x)
            assert err<2e-8
            if a==1:
                np.testing.assert_allclose(sum(budget.values()), lam.real, atol=2e-8)
            row = dict(branch=sq.branch, points=m.points, blend=a, gamma=lam.real, omega=lam.imag,
                       overlap=overlap,residual=err, **{k:v if a==1 else '' for k,v in budget.items()})
            if a==0:
                writer=csv.DictWriter(fp, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            print(a,lam,overlap,err,flush=True)
            if a==1:
                break
            while True:
                target=min(1., a+step)
                configure(target)
                val, vec, overlap=b.solve(0,lam+(target-a)*slope+.0001+.0002j,x)
                if overlap>.975:
                    break
                step=(target-a)/2
                assert step>1e-7
            slope=(val-lam)/(target-a)
            a,lam,x=target,val,vec
            if overlap>.99:
                step=min(.3,step*1.6)

if __name__=='__main__':
    run()
