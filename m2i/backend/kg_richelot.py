"""Signed (2,2) quotients between split genus-two Jacobians in SageMath.

Both models are monic quintics. Richelot(C,T1,T2) takes the two
independent kernel generators in J(C)[2]. The resulting object maps
Mumford divisors, keeps the full sign of v, and also acts on divisors
over a compatible finite extension. A product codomain raises Decomposable.

For the classical correspondence see D. Kohel, An l-adic CM method for
genus 2, "The Richelot Correspondence". Here the bracket order and twist
are fixed by the polynomial identity in _build below.
"""

from sage.all import HyperellipticCurve, PolynomialRing
from .kg_half import sqrt_fp2


class Decomposable(ValueError):
    """The Richelot determinant vanishes, so the quotient is a product."""


def _roots(g):
    if g.degree() == 1:
        return [-g[0] / g[1]]
    if g.degree() != 2:
        raise ValueError("not a branch factor")
    r = sqrt_fp2(g[1] ** 2 - 4 * g[0] * g[2])
    return [(-g[1] + r) / (2 * g[2]), (-g[1] - r) / (2 * g[2])]


def _root_key(a):
    return tuple(int(x) for x in a.polynomial().list())


class Richelot:
    """A geometric map, not merely a map of Kummer surfaces."""

    def __init__(self, curve, T1, T2):
        f, h = curve.hyperelliptic_polynomials()
        k = self.k = f.base_ring()
        if h or f.degree() != 5 or not f.is_monic() or k.characteristic() == 2:
            raise ValueError("need a monic quintic in odd characteristic")
        if T1[1] or T2[1] or not T1 or not T2 or T1 == T2:
            raise ValueError("need independent two-torsion points")
        R = f.parent()
        # In a partition of the six branch points exactly one pair
        # contains infinity, so the two remaining u factors are quadratics.
        pair = [R(T1[0]), R(T2[0])]
        pair.sort(key=lambda u: -u.degree())
        A, B = pair
        if A.degree() + B.degree() < 3:
            raise ValueError("kernel is not isotropic")
        C, rem = f.quo_rem(A * B)
        if rem:
            raise ValueError("not a branch point partition")
        if B.degree() == 1:
            B, C = C, B
        self._build(f, A, B, C)
        self._extensions = {}

    def _build(self, f, A, B, C):
        # f=A B C, A,B monic quadratic, C monic linear. With
        # H1=[B,C], H2=[C,A], H3=[A,B] one has
        # A(x)H1(y)+B(x)H2(y)+C(x)H3(y)=delta (x-y)^2.
        # On A(x)H1(y)+B(x)H2(y)=0 the signed output ordinate is
        # A(x)H1(y)(x-y)/v(x), whose square is -H1 H2 H3 / delta.
        def bracket(g, h):
            return g.derivative() * h - g * h.derivative()

        h1, h2, h3 = bracket(B, C), bracket(C, A), bracket(A, B)
        delta = (h1 + h2)[0]
        if not delta:
            raise Decomposable("vanishing Richelot determinant")
        # Move the root beta of H3 to infinity via y=beta+a/t.
        # The ordinate is multiplied by t^3 and the new quintic is monic.
        beta = min(_roots(h3), key=_root_key)
        a = -delta / (h1(beta) * h2(beta) * h3.derivative()(beta))
        t = f.parent().gen()

        def move(h):
            return h(beta) * t**2 + a * h.derivative()(beta) * t + h[2] * a**2

        l1, l2, l3 = move(h1), move(h2), move(h3)
        g = -l1 * l2 * l3 / delta
        if g.degree() != 5 or not g.is_monic():
            raise ArithmeticError("normalization failed")
        self.f, self.g = f, g
        self.A, self.B, self.C = A, B, C
        self.L, self.M, self.H = l1, l2, l3
        self.beta, self.a = beta, a
        self.curve = HyperellipticCurve(g)
        self.J = self.curve.jacobian()(self.k)
        self._roots = None

    @property
    def roots(self):
        """The five affine branch points of the codomain."""
        if self._roots is None:
            self._roots = tuple(_roots(self.L) + _roots(self.M) + _roots(self.H))
        return self._roots

    def base_extend(self, field, embed):
        """Transport via a specified field map. Return a separate evaluator."""
        R = PolynomialRing(field, self.f.variable_name())
        ext = object.__new__(type(self))
        ext.k, ext._extensions = field, {}
        for name in ("f", "g", "A", "B", "C", "L", "M", "H"):
            setattr(ext, name, R([embed(v) for v in getattr(self, name).list()]))
        ext.beta, ext.a = embed(self.beta), embed(self.a)
        ext.curve = HyperellipticCurve(ext.g)
        ext.J = ext.curve.jacobian()(field)
        ext._roots = tuple(embed(r) for r in self.roots)
        return ext

    def over(self, field):
        """Use the same correspondence over a compatible extension."""
        if field == self.k:
            return self
        if field not in self._extensions:
            ext = object.__new__(type(self))
            ext.k, ext._extensions = field, {}
            for name in ("f", "g", "A", "B", "C", "L", "M", "H"):
                setattr(ext, name, getattr(self, name).change_ring(field))
            ext.beta, ext.a = field(self.beta), field(self.a)
            ext.curve = self.curve.change_ring(field)
            ext.J = ext.curve.jacobian()(field)
            ext._roots = tuple(field(r) for r in self.roots)
            self._extensions[field] = ext
        return self._extensions[field]

    def _branch(self, u):
        # Branch points of A (resp. B) map to the branch divisor M
        # (resp. L). The root of C and infinity map to zero.
        j = self.J(0)
        if self.A.gcd(u).degree() == 1:
            j = self.J([self.M.monic(), self.g.parent().zero()])
        if self.B.gcd(u).degree() == 1:
            j += self.J([self.L.monic(), self.g.parent().zero()])
        return j

    def _evaluate(self, u, v):
        if not u.degree():
            return self.J(0)
        if not v:
            return self._branch(u)
        t = self.g.parent().gen()
        if u.degree() == 1:
            x = -u[0]
            U = (self.A(x) * self.L + self.B(x) * self.M).monic()
            V = ((self.A(x) / v[0]) * self.L * ((x - self.beta) * t - self.a)) % U
            return self.J([U, V])
        A, B = self.A % u, self.B % u
        # Eliminate x between u(x)=0 and R0(t)+x R1(t)=0 by a norm.
        # Work in k[t]/(U), so no extension to split u is required.
        R0 = A[0] * self.L + B[0] * self.M
        R1 = A[1] * self.L + B[1] * self.M
        U = (R0**2 - u[1] * R0 * R1 + u[0] * R1**2).monic()
        # v^{-1} mod u by conjugation, accounting for branch support.
        vbar = v[0] - u[1] * v[1]
        n = v[0] * vbar + u[0] * v[1] ** 2
        if not n:
            w = u.gcd(v)
            r = u // w
            return self._branch(w) + self._evaluate(r, v % r)
        W = ((A * (vbar - v[1] * t)) % u) / n
        norm, coeff, _ = R1.xgcd(U)
        if norm.degree() != 0:
            # The two affine points have the same A:B ratio and hence
            # the same image abscissas. A double point maps by doubling.
            if u[1] ** 2 == 4 * u[0]:
                x = -u[1] / 2
                return 2 * self._evaluate(t - x, t.parent()(v(x)))
            # Otherwise the signed ordinate is V0(t)+x V1(t). Where V1
            # vanishes both images agree, elsewhere opposite signs cancel.
            # This support computation also works for irreducible u.
            Y = (R1 if R1 else R0).monic()
            e = -self.beta * t - self.a
            V0 = self.L * (W[0] * e - u[0] * W[1] * t)
            V1 = self.L * (W[0] * t + W[1] * (e - u[1] * t))
            shared = Y.gcd(V1)
            if shared.degree() == 0:
                return self.J(0)
            return 2 * self.J([shared, V0 % shared])
        x = (-R0 * coeff) % U
        V = ((W[0] + W[1] * x) * self.L * ((x - self.beta) * t - self.a)) % U
        if U.degree() > 2:
            U, rem = (self.g - V**2).quo_rem(U)
            if rem:
                raise ArithmeticError("Richelot support failed the curve equation")
            U = U.monic()
            V = (-V) % U
        return self.J([U, V])

    def __call__(self, P):
        if P[0].base_ring() != self.k:
            return self.over(P[0].base_ring())(P)
        R = self.f.parent()
        return self._evaluate(R(P[0]), R(P[1]))
