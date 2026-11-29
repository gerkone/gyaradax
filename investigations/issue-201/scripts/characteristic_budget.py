"""Compare the two open-end treatments on identical 3559 slow eigenstates."""
import csv
import square as sq
from characteristic_ends import configure, evaluate
from square import b, c, direct, inverse, j, m, np, out, p, value, work, x

def measure(state, vector, eigenvalue):
    g = p.unpack(vector)
    f, phi, apar = m.fields(g)
    h = f + m.u*phi
    energy = (j.vdot(m.w*f, f).real +
              j.sum(m.vol*(m.pol*abs(phi.ravel())**2 + m.mag*abs(apar.ravel())**2)))
    def rate(rhs):
        return float(j.vdot(m.w*h, rhs).real/energy)
    native_damp = m.stencil(f, p.zeros)
    old_damp = rate(native_damp+inverse(f))
    loss = work(g)
    new_rhs, parts = evaluate(vector)
    old_rhs = direct(g, 0.)
    cell = np.arange(c.ns).reshape(1, 1, 1, c.ns, 1, 1)
    incoming = ((cell == 0) & (c.U < 0)) | ((cell == c.ns - 1) & (c.U > 0))
    inflow = float(-j.sum(m.w*abs(h)**2*abs(c.U)*incoming)/(2*c.ds*energy))
    old_rate = rate(old_rhs)
    new_rate = rate(p.unpack(new_rhs))
    expected = {'inverse_r': old_rate, 'square_native_stream': old_rate-old_damp+loss,
                'square_characteristic': new_rate}
    np.testing.assert_allclose(expected[state],eigenvalue.real,atol=1e-8)
    return dict(points=m.points,state=state,gamma=eigenvalue.real,omega=eigenvalue.imag,
                original_damping=old_damp,square=loss,delta_stream=new_rate-old_rate-loss+old_damp,
                original_rhs=old_rate,new_rhs=new_rate,inflow_penalty=inflow,
                outgoing_flux=parts['face']-inflow,drive=parts['drive'],
                phi_overlap=c.overlap(np.interp(c.theta_ref[c.mask],c.theta,np.asarray(phi).ravel()),c.ref[0]))

def run():
    rows = [measure('inverse_r',x,value)]
    for name,path,setup in [('square_native_stream','square',sq.configure),
                            ('square_characteristic','characteristic',configure)]:
        data=np.genfromtxt(out/f'{path}-slow-{m.points}.csv',names=True,delimiter=',')[-1]
        assert data['blend']==1
        target=complex(data['gamma'],data['omega'])
        setup(1.)
        lam,vec,_=b.solve(0,target+1e-7+2e-7j,x)
        assert abs(lam-target)<1e-8
        rows.append(measure(name,vec,lam))
    with (out/f'characteristic-budget-{m.points}.csv').open('w') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

if __name__=='__main__':
    run()
