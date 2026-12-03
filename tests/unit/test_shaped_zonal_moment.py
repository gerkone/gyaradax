"""Check the projected zonal moment by following the radial drift for one closed orbit."""
from importlib import import_module

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0

orbit_moment = import_module("investigations.issue-201.scripts.zonal_orbit_moment").orbit_moment


def test_passing_and_trapped_moments_against_characteristics():
    def profiles(s):
        angle = 2*np.pi*s
        b = 1 - .1*np.cos(angle)
        db = .2*np.pi*np.sin(angle)
        return b, db, 1 + .3*np.cos(2*angle)

    s = (np.arange(48) + .5)/48 - .5
    b, db, radial_metric = profiles(s)
    speed = np.array([-.8, -.2, .2, .8])
    mu, k, c = .5, .4, -4.
    mirror = db/b**2
    geom = dict(sgrid=s, bn=b, vpgr=speed, mugr=[mu], ffun=1/b, gfun=mirror,
                little_g=np.stack([0*s, 0*s, radial_metric], axis=1),
                dfun=(c*mirror/b)[:, None])
    index = 25
    actual = orbit_moment(geom, k)[:, 0, index]

    def rhs(t, state):
        position, velocity, displacement = state[:3]
        field, gradient, metric = profiles(position)
        radial_drift = c*gradient*(velocity**2 + mu*field)/field**3
        charge = j0(k*np.sqrt(2*mu*metric/field))*np.exp(-1j*k*displacement)
        return [-velocity/field, mu*gradient/field, radial_drift, charge.real, charge.imag]

    for v, value in zip(speed, actual):
        # The sine also crosses zero half a turn away. Filter for the original
        # position modulo one turn and the original parallel-velocity sign.
        def section(t, state):
            return np.sin(2*np.pi*(state[0]-s[index]))

        path = solve_ivp(rhs, (0, 20), [s[index], v, 0., 0., 0.], events=section,
                         rtol=2e-11, atol=1e-13, max_step=.05)
        for t, (pos, final_v, drift, real, imag) in zip(path.t_events[0], path.y_events[0]):
            if t > 1e-8 and np.cos(2*np.pi*(pos-s[index])) > 0 and final_v*v > 0:
                np.testing.assert_allclose(drift, 0., atol=1e-10)
                np.testing.assert_allclose(value, (real+1j*imag)/t, atol=1e-9, rtol=0)
                break
        else:
            raise AssertionError(f"Orbit at v={v} did not return")
