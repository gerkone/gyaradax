"""Static zonal field in the circular Miller benchmark, by projecting onto orbit invariants."""
import argparse

import numpy as np
from scipy.special import i0e, j0, roots_genlaguerre, roots_legendre

from zonal_reference import CASES, gyaradax_setup


def orbit_level(nenergy, npitch, nangle, harmonics, case="long", flow_launch=False):
    _, eps, k = CASES[case]
    g, _ = gyaradax_setup(case, fine=True)
    b = np.asarray(g["bn"])
    br = b*np.asarray(g["rfun"])
    # L(v_parallel/B) = (v_parallel^2 + mu B) gfun/B for
    # L = -ffun v_parallel d_s + utrap d_v. The signed constant below
    # makes L(C v_parallel/B) equal to the radial drift velocity.
    c = np.asarray(g["dfun"])[:, 0]*b/np.asarray(g["gfun"])
    np.testing.assert_allclose(c, c.mean(), atol=1e-10)
    np.testing.assert_allclose(br, br.mean(), atol=3e-9, rtol=0)
    np.testing.assert_allclose(np.asarray(g["little_g"])[:, 2], 1., atol=1e-12)

    energy, we = roots_genlaguerre(nenergy, .5)
    angle_nodes, wa = roots_legendre(nangle)
    pitch_nodes, wp = roots_legendre(npitch)
    modes = np.arange(harmonics+1)
    size = len(modes)
    matrix = np.zeros((size, size))
    initial_charge = np.zeros(size)
    normalization = 0.
    # lambda is defined by v_parallel^2/E = 1 - lambda/(1+eps cos(theta)).
    for low, high, trapped in [(0., 1-eps, False), (1-eps, 1+eps, True)]:
        for node, w in zip(pitch_nodes, wp):
            pitch = low + (node+1)*(high-low)/2
            if trapped:
                turning = np.arccos((pitch-1)/eps)
                alpha = np.pi/4*(angle_nodes+1)
                theta = turning*np.sin(alpha)
                wtheta = wa*np.pi/4*turning*np.cos(alpha)
            else:
                theta = np.pi/2*(angle_nodes+1)
                wtheta = wa*np.pi/2
            h = 1 + eps*np.cos(theta)
            xi = np.sqrt(1-pitch/h)
            measure = wtheta/xi
            basis = np.cos(theta[:, None]*modes)
            B = br.mean()/h
            phase = k*c.mean()*np.sqrt(energy[:, None])*xi/B
            gyro = j0(k*np.sqrt(energy[:, None]*pitch/h)/B)
            phase_factor = np.cos(phase) if trapped else np.exp(1j*phase)
            projection = ((gyro*phase_factor*measure) @ basis)/measure.sum()
            weight = w*(high-low)/2*measure.sum()
            matrix += weight*((projection.conj().T*we) @ projection).real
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
    h = 1+eps*np.cos(theta)
    basis = np.cos(theta[:, None]*modes)
    gram = basis.T @ ((h/len(h))[:, None]*basis)
    avg = gram[:, 0]
    gamma = i0e(.5*(k*h/br.mean())**2)
    polarization = basis.T @ ((h*gamma/len(h))[:, None]*basis)
    suscept = 2*gram - np.outer(avg, avg)
    launch = np.linalg.solve(suscept-polarization, polarization[:, 0])
    final = np.linalg.solve(suscept-matrix, matrix[:, 0] + initial_charge/normalization)
    return avg @ final / (avg @ launch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy", type=int, default=64)
    parser.add_argument("--pitch", type=int, default=512)
    parser.add_argument("--angle", type=int, default=96)
    parser.add_argument("--harmonics", type=int, default=8)
    parser.add_argument("--case", choices=sorted(CASES.keys() - {"elongated"}), default="long")
    parser.add_argument("--flow-launch", action="store_true")
    args = parser.parse_args()
    print(orbit_level(args.energy, args.pitch, args.angle, args.harmonics, args.case, args.flow_launch))
