"""Signed split Richelot maps from a genus-two Jacobian to an elliptic pair.

For psi=Split(curve,T1,T2), use psi(D) for the image in psi.E x psi.F.
Input is a split quintic model with k-rational branch points, in odd
characteristic. The kernel must have zero Richelot determinant and its
elliptic factors must be defined over k. No arbitrary signs are introduced
when changing fields via psi.base_extend(L,embed).
"""

from sage.all import EllipticCurve, PolynomialRing

from .kgseg_product import _curve, _root


class _Cover:
    """Push forward a reduced Mumford divisor by a degree-two elliptic cover."""

    def __init__(self, k, coeffs, offset, pole, scale):
        a, b, c, d = coeffs
        # For g(t)=a+b*t+c*t^2+d*t^3 choose X=d*t and Y=d*y.
        self.E = EllipticCurve(k, [0, c, 0, b * d, a * d * d])
        self.d, self.offset, self.pole, self.scale = d, offset, pole, scale
        self.infinity = self.E(d, 0)

    def base_extend(self, L, embed):
        out = object.__new__(type(self))
        out.E = _curve(self.E, L, embed)
        out.d, out.offset, out.pole, out.scale = (
            embed(a) for a in (self.d, self.offset, self.pole, self.scale)
        )
        out.infinity = out.E(out.d, 0)
        return out

    def _point(self, x, y):
        if x == self.pole:
            return self.E(0)
        z = (x - self.offset) / (x - self.pole)
        return self.E(self.d * z * z, self.d * self.scale * y / (x - self.pole) ** 3)

    def __call__(self, u, v):
        # The Mumford class represents the finite support minus deg(u)*oo.
        # The image of oo is a point of order two, so only odd deg(u)
        # requires a correction.
        if u.degree() == 0:
            return self.E(0)
        if u.degree() == 1:
            x = -u[0]
            return self._point(x, v(x)) - self.infinity
        if u.degree() != 2:
            raise ValueError("expected a reduced Mumford divisor")
        if not u(self.pole):
            x = -u[1] - self.pole
            return self._point(x, v(x))
        if u[1] ** 2 == 4 * u[0]:
            x = -u[1] / 2
            return 2 * self._point(x, v(x))

        # Work in k[t]/u, without splitting irreducible quadratic supports.
        # If X varies on the two roots, the secant slope is Y[1]/X[1].
        t = u.parent().gen()
        w = (t - self.pole).inverse_mod(u)
        z = ((t - self.offset) * w) % u
        X = (self.d * z * z) % u
        Y = (self.d * self.scale * v * w**3) % u
        if not X[1]:
            if Y[1]:
                return self.E(0)  # opposite points
            return 2 * self.E(X[0], Y[0])  # equal points
        m = Y[1] / X[1]
        x3 = m * m - self.E.a2() - (2 * X[0] - u[1] * X[1])
        return self.E(x3, m * (X[0] - x3) - Y[0])


class Split:
    split = True
    kind = "split"

    def __init__(self, curve, T1, T2):
        f, h = curve.hyperelliptic_polynomials()
        k = f.base_ring()
        if h or f.degree() != 5 or k.characteristic() == 2:
            raise ValueError("expected an odd quintic model")
        if not T1 or not T2 or T1 == T2 or T1[1] or T2[1]:
            raise ValueError("expected independent two-torsion generators")
        R = f.parent()
        A, B = R(T1[0]), R(T2[0])
        C, rem = f.monic().quo_rem(A * B)
        if rem or sorted([A.degree(), B.degree(), C.degree()]) != [1, 2, 2]:
            raise ValueError("the two-torsion classes do not give a partition")
        A, B, C = sorted((A, B, C), key=lambda g: -g.degree())
        # C=x-c is the pair {c,oo}. Each quadratic's value at c is
        # the product of its two shifted roots. Equality is equivalent to
        # the vanishing determinant of the coefficient rows A,B,C.
        c = -C[0]
        if A(c) != B(c):
            raise ValueError("nonzero determinant, use a nonsplit Richelot step")
        s = _root(A(c))
        if not s:
            raise ValueError("the branch points are not distinct")
        self.c, self.s = c, s
        # z=(x-c-s)/(x-c+s) turns the involution x -> c+s^2/(x-c) into
        # z -> -z. With Y=(1-z)^3*y the new sextic is even. The two covers
        # have coordinates (z^2,Y) and (1/z^2,Y/z^3), before normalization.
        z = R.gen()
        numerator = (c + s) + (s - c) * z
        G = sum(f[j] * numerator**j * (1 - z) ** (6 - j) for j in range(6))
        if not G[0] or not G[6] or any(G[j] for j in (1, 3, 5)):
            raise ArithmeticError("failed to compute a smooth even model")
        coeffs = [G[j] for j in (0, 2, 4, 6)]
        self.left = _Cover(k, coeffs, c + s, c - s, (2 * s) ** 3)
        self.right = _Cover(k, coeffs[::-1], c - s, c + s, (2 * s) ** 3)
        self.E, self.F = self.left.E, self.right.E
        if any(self(T1)) or any(self(T2)):
            raise ArithmeticError("split map does not kill the kernel")

    def evaluate(self, D):
        return self.left(D[0], D[1]), self.right(D[0], D[1])

    __call__ = evaluate

    def base_extend(self, L, embed):
        obj = object.__new__(type(self))
        obj.c, obj.s = embed(self.c), embed(self.s)
        obj.left = self.left.base_extend(L, embed)
        obj.right = self.right.base_extend(L, embed)
        obj.E, obj.F = obj.left.E, obj.right.E
        return obj

    change_ring = base_extend
