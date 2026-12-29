"""Halve rational points on a split genus-two Jacobian y^2 = f(x).

Here f is monic of degree five, the characteristic is odd, and the
input divisor is known to belong to 2 J(k).  The returned point is a
single signed rational preimage under [2].  The implementation uses
only polynomial interpolation at the five finite branch points.
"""

from .fastfield import coefficients
from functools import lru_cache


@lru_cache(maxsize=16)
def _fp2_params(k):
    p = k.characteristic()
    if p % 4 != 3 or k.degree() != 2 or k.gen() ** 2 != -1:
        return None
    return k.gen(), (p + 1) // 4, k.prime_subfield()((p + 1) // 2)


def sqrt_fp2(z):
    """Return a deterministic square root over Fp[i], or raise ValueError.

    For other finite field presentations use Sage's own square root.
    """
    k = z.parent()
    info = _fp2_params(k)
    if info is None:
        return z.sqrt(extend=False)
    i, e, inv2 = info
    a, b = (z[0], z[1]) if hasattr(z, "__getitem__") else coefficients(z)
    if not b:
        x = a**e
        return k(x) if x * x == a else i * x
    norm = a * a + b * b
    n = norm**e
    if n * n != norm:
        raise ValueError("nonsquare in Fp2")
    # If t is a nonsquare, x*x = -t gives the imaginary component
    # corresponding to the other sign of the square root of the norm.
    t = (a + n) * inv2
    x = t**e
    y = b / (x + x)
    return k(x) + i * y if x * x == t else k(y) + i * x


class Halver:
    """Cache the five Lagrange polynomials for one curve over a fixed field."""

    def __init__(self, J, roots=None):
        self.J = J
        self.k = k = J.curve().base_ring()
        f, h = J.curve().hyperelliptic_polynomials()
        if h or not f.is_monic() or f.degree() != 5 or k.characteristic() == 2:
            raise ValueError("expected y^2 = f(x), f monic of degree 5 in odd characteristic")
        self.f = f = f.change_ring(k) if f.base_ring() != k else f
        self.x = x = f.parent().gen()
        if roots is None:
            roots = f.roots(multiplicities=False)
        self.roots = tuple(k(a) for a in roots)
        if len(self.roots) != 5 or len(set(self.roots)) != 5:
            raise ValueError("expected five distinct rational roots")
        self.basis = []
        for a in self.roots:
            poly, rem = f.quo_rem(x - a)
            if rem:
                raise ValueError("incorrect branch points")
            self.basis.append((a, poly / poly(a)))

    def _interpolate(self, u, v):
        # Find R,A with R^2 - u A^2 = c f for quadratic u, or
        # R^2 + u A^2 = c f for linear u.  We need R mod u = d v
        # for d^2 = c.  Then w = -R/d has w = -v mod u and
        # f-w^2 is a nonzero multiple of u A^2.  Thus y-w has divisor
        # 2 H + (-P) away from infinity, H = (monic(A), w mod A).
        two = u.degree() == 2
        arg = u if two else -u
        r = sum(sqrt_fp2(arg(a)) * B for a, B in self.basis)
        s = (self.x * r) % self.f
        t = (self.x * s) % self.f
        # Set A = a0 + a1 x + a2 x^2, R = r A mod f.  The constraints
        # R[4]=0 and R[3]=a2 (quadratic u) or R[3]=0 (linear u)
        # give a 2 by 3 homogeneous system.  Take its cross product.
        for sign in (1, -1) if two else (0,):
            a0 = s[4] * (t[3] - sign) - t[4] * s[3]
            a1 = t[4] * r[3] - r[4] * (t[3] - sign)
            a2 = r[4] * s[3] - s[4] * r[3]
            if not a2:
                raise ArithmeticError("singular interpolation")
            R = a0 * r + a1 * s + a2 * t
            if v:
                z = R % u
                if z[0] * v[1] != z[1] * v[0]:
                    # For quadratic u coprime to f, the two R/v in k[x]/u
                    # have scalar squares, and their product has a nonzero
                    # x coefficient. Hence exactly one is a scalar.
                    continue
                j = 0 if v[0] else 1
                d = z[j] / v[j]
            elif two:
                c = 2 * R[3] * R[2] - a2 * (2 * a1 + a2 * u[1])
                d = sqrt_fp2(c)
            else:
                d = a2
            A = u.parent()([a0, a1, a2]).monic()
            return self.J([A, (-R / d) % A])
        raise ValueError("the input has no rational half")

    def __call__(self, P, check=True):
        if P.parent() != self.J:
            raise ValueError("point belongs to another Jacobian")
        u, v = P[0], P[1]
        if u.degree() == 0:
            return P
        if u.degree() == 2 and u[1] ** 2 == 4 * u[0]:
            # A repeated affine point, necessarily non-Weierstrass.
            a = -u[1] / 2
            H = self.J([self.x - a, u.parent()(v(a))])
        else:
            H = self._interpolate(u, v)
        if check and H + H != P:
            raise ArithmeticError("point halving check failed")
        return H


def half(P, roots=None, check=True):
    """For repeated calls on the same curve use h=Halver(J), then h(P)."""
    return Halver(P.parent(), roots)(P, check=check)
