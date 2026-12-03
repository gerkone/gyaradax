"""Static zonal field in the single-well Miller benchmarks, by projecting onto orbit invariants."""
import argparse

import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e, j0, roots_genlaguerre, roots_legendre

from zonal_orbit_moment import miller_well
from zonal_reference import ZONAL_CASES, gyaradax_setup


def orbit_level(nenergy, npitch, nangle, harmonics, case="long", flow_launch=False, maxwellian_launch=False):
    k = ZONAL_CASES[case][2]
    # A separate fine surface grid and energy/pitch quadrature for the continuum projection.
    g, _ = gyaradax_setup(case, fine=True, ntheta=192)
    field, radial_metric, c = miller_well(g)

    energy, we = roots_genlaguerre(nenergy, .5)
    angle_nodes, wa = roots_legendre(nangle)
    pitch_nodes, wp = roots_legendre(npitch)
    modes = np.arange(harmonics+1)
    size = len(modes)
    matrix = np.zeros((size, size))
    initial_charge = np.zeros(size)
    normalization = 0.
    # lambda = 2 mu/E. Split the integral at the trapped/passing boundary.
    split = 1/field(1.)
    for low, high, trapped in [(0., split, False), (split, 1/field(-1.), True)]:
        for node, w in zip(pitch_nodes, wp):
            pitch = low + (node+1)*(high-low)/2
            if trapped:
                turning = np.arccos(-brentq(lambda x: field(x)-1/pitch, -1., 1., xtol=5e-16))
                alpha = np.pi/4*(angle_nodes+1)
                theta = turning*np.sin(alpha)
                wtheta = wa*np.pi/4*turning*np.cos(alpha)
            else:
                theta = np.pi/2*(angle_nodes+1)
                wtheta = wa*np.pi/2
            x = -np.cos(theta)
            B = field(x)
            xi = np.sqrt(1-pitch*B)
            measure = wtheta*B/xi
            basis = np.cos(theta[:, None]*modes)
            phase = k*c*np.sqrt(energy[:, None])*xi/B
            gyro = j0(k*np.sqrt(energy[:, None]*pitch*radial_metric(x)/B))
            phase_factor = np.cos(phase) if trapped else np.exp(1j*phase)
            projection = ((gyro*phase_factor*measure) @ basis)/measure.sum()
            weight = w*(high-low)/2*measure.sum()
            matrix += weight*((projection.conj().T*we) @ projection).real
            if maxwellian_launch:
                # The charge still sees J0, but the PR 43 initial distribution is F_M.
                average = (phase_factor @ measure)/measure.sum()
                initial_charge += weight*(projection.conj().T @ (we*average)).real
            if flow_launch:
                # The stored projection uses the conjugate of the kinetic drift phase.
                speed = np.sqrt(energy[:, None])*xi
                flow = -1j*speed*np.exp(1j*phase)
                if trapped:
                    flow = flow.real
                average = np.sum(gyro*flow*measure, axis=1)/measure.sum()
                initial_charge += weight*(projection.conj().T @ (we*average)).real
            normalization += weight*we.sum()
    matrix /= normalization

    theta = np.linspace(-np.pi, np.pi, 2048, endpoint=False)
    x = -np.cos(theta)
    basis = np.cos(theta[:, None]*modes)
    gram = basis.T @ basis/len(x)
    avg = gram[:, 0]
    gamma = i0e(.5*k**2*radial_metric(x)/field(x)**2)
    polarization = basis.T @ ((gamma/len(x))[:, None]*basis)
    suscept = 2*gram - np.outer(avg, avg)
    charge0 = polarization[:, 0]
    projected_charge = initial_charge/normalization
    if maxwellian_launch:
        charge0 = basis.T @ np.exp(-.25*k**2*radial_metric(x)/field(x)**2)/len(x)
    else:
        projected_charge += matrix[:, 0]
    launch = np.linalg.solve(suscept-polarization, charge0)
    final = np.linalg.solve(suscept-matrix, projected_charge)
    return avg @ final / (avg @ launch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy", type=int, default=64)
    parser.add_argument("--pitch", type=int, default=512)
    parser.add_argument("--angle", type=int, default=96)
    parser.add_argument("--harmonics", type=int, default=8)
    parser.add_argument("--case", choices=sorted(ZONAL_CASES), default="long")
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument("--flow-launch", action="store_true")
    launch.add_argument("--maxwellian-launch", action="store_true", help="Use the PR 43 zonal launch")
    args = parser.parse_args()
    print(orbit_level(args.energy, args.pitch, args.angle, args.harmonics, args.case,
                      args.flow_launch, args.maxwellian_launch))
