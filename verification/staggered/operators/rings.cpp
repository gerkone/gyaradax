#include <cmath>

// ring averages of the projected velocity gradients and the phase derivative
extern "C" void moments(int na, int nb, int order, double omit, double qa,
                        double qb, const double *za, const double *ra,
                        const double *zb, const double *rb, const double *nodes,
                        double *out) {
  for (int i = 0; i < na; ++i) {
    for (int j = 0; j < nb; ++j) {
      double *v = out + (i * nb + j) * 17;
      const double z = za[i] - zb[j];
      const double dr = ra[i] - rb[j];
      if (z * z + dr * dr <= omit * omit)
        continue;
      for (int t = 0; t < order; ++t) {
        const double c = nodes[3 * t], s = nodes[3 * t + 1];
        const double x = ra[i] - rb[j] * c, y = -rb[j] * s;
        const double d = std::sqrt(x * x + y * y + z * z);
        const double w = nodes[3 * t + 2] / d;
        const double a = x / d, b = (x * c + y * s) / d, u = z / d;
        const double pp = 1 - u * u, tr = 1 + u * u;
        const double aa = 1 - a * a, bb = 1 - b * b;
        v[0] += w * pp;
        v[1] -= w * u * a;
        v[2] += w * aa;
        v[3] += w * qa * qa * tr / 2;
        v[4] += w * pp;
        v[5] -= w * u * b;
        v[6] += w * bb;
        v[7] += w * qb * qb * tr / 2;
        // the common azimuth has been integrated analytically
        const double h = qb * rb[j] * c - qa * ra[i], k = qb * rb[j] * s;
        const double r2 = h * h + k * k;
        double j0r, j1r, j2r;
        if (r2 < 1.e-4) {
          j0r = 1 + r2 * (-0.25 + r2 * (1. / 64 - r2 / 2304));
          j1r = 0.5 + r2 * (-1. / 16 + r2 * (1. / 384 - r2 / 18432));
          j2r = 0.125 + r2 * (-1. / 96 + r2 * (1. / 3072 - r2 / 184320));
        } else {
          const double r = std::sqrt(r2);
          j0r = ::j0(r);
          j1r = ::j1(r) / r;
          j2r = (2 * j1r - j0r) / r2;
        }
        const double longitudinal = (h * x + k * y) / d;
        const double pz = -u * longitudinal;
        const double pa = h - a * longitudinal,
                     pb = h * c + k * s - b * longitudinal;
        v[8] += w * j0r * pp;
        v[9] -= w * j0r * u * b;
        v[10] -= w * qb * j1r * pz;
        v[11] -= w * j0r * u * a;
        v[12] += w * j0r * (c - a * b);
        v[13] -= w * qb * j1r * pa;
        v[14] += w * qa * j1r * pz;
        v[15] += w * qa * j1r * pb;
        v[16] +=
            w * qa * qb * (j1r * tr - j2r * (r2 - longitudinal * longitudinal));
      }
    }
  }
}
