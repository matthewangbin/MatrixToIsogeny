"""Signed (2,2) quotients starting at a product of two elliptic curves.

Use phi = quotient(E,F,(P1,Q1),(P2,Q2)) and phi.evaluate(P,Q).
If phi.split is true the output is a pair on phi.E x phi.F. Otherwise
the output is a Mumford divisor on phi.J = phi.curve.jacobian()(k).
The elliptic equations may have nonzero a2 but must have a1=a3=0.
For gluing we assume that all branch points split over k (automatic in
the maximal superspecial setting with odd p). The formulas give
the maps themselves, with signs fixed, also after explicit base change.
"""

from sage.all import EllipticCurve, HyperellipticCurve, PolynomialRing, matrix, vector

from .kg_glue import _divisor, _map_poly
from .kg_half import sqrt_fp2


def _key(a):
    from .fastfield import coefficients

    return tuple(int(v) for v in coefficients(a))


def _root(a):
    z = sqrt_fp2(a)
    return min((z, -z), key=_key)


def _curve(E, L, embed):
    return EllipticCurve(L, [embed(a) for a in E.a_invariants()])


def _rhs(E, x):
    _, a, _, b, c = E.a_invariants()
    return ((x + a) * x + b) * x + c


class _Map:
    def __call__(self, P, Q=None):
        return self.evaluate(*P) if Q is None else self.evaluate(P, Q)

    def change_ring(self, L, embed):
        return self.base_extend(L, embed)


class _EllipticTwo:
    """Translate the chosen root to zero and quotient by (0,0)."""

    def __init__(self, E, P):
        k = E.base_field()
        t = self.t = P[0]
        a = self.a = 3 * t + E.a2()
        b = self.b = 3 * t * t + 2 * E.a2() * t + E.a4()
        # On y^2=w^3+a*w^2+b*w with w=x-t, the image has
        # X=w+a+b/w and Y=y*(1-b/w^2). Poles are exactly O and P.
        self.out = EllipticCurve(k, [0, -2 * a, 0, a * a - 4 * b, 0])

    def __call__(self, P):
        if not P or P[0] == self.t:
            return self.out(0)
        w = P[0] - self.t
        b_over_w = self.b / w
        return self.out(w + self.a + b_over_w, P[1] * (1 - b_over_w / w))

    def base_extend(self, L, embed):
        obj = object.__new__(type(self))
        obj.out = _curve(self.out, L, embed)
        obj.t, obj.a, obj.b = map(embed, (self.t, self.a, self.b))
        return obj


class _Axes(_Map):
    split = True
    kind = "axes"

    def __init__(self, E, F, P, Q):
        self.left = _EllipticTwo(E, P)
        self.right = _EllipticTwo(F, Q)
        self.E, self.F = self.left.out, self.right.out

    def evaluate(self, P, Q):
        return self.left(P), self.right(Q)

    def base_extend(self, L, embed):
        obj = object.__new__(type(self))
        obj.left = self.left.base_extend(L, embed)
        obj.right = self.right.base_extend(L, embed)
        obj.E, obj.F = obj.left.out, obj.right.out
        return obj


class _IsoGraph(_Map):
    split = True
    kind = "isomorphism"

    def __init__(self, E, F, a, b):
        self.E, self.F = E, F
        self.a, self.b, self.c = a, b, a * _root(a)
        x = PolynomialRing(E.base_field(), "x").gen()
        if _rhs(F, a * x + b) != self.c**2 * _rhs(E, x):
            raise ArithmeticError("invalid isomorphism on elliptic factors")

    def evaluate(self, P, Q):
        # The graph of tau on E[2] is killed by (P-tau^-1 Q,tau P+Q).
        TP = self.F(self.a * P[0] + self.b, self.c * P[1]) if P else self.F(0)
        TQ = self.E((Q[0] - self.b) / self.a, Q[1] / self.c) if Q else self.E(0)
        return P - TQ, TP + Q

    def base_extend(self, L, embed):
        obj = object.__new__(type(self))
        obj.E = _curve(self.E, L, embed)
        obj.F = _curve(self.F, L, embed)
        obj.a, obj.b, obj.c = map(embed, (self.a, self.b, self.c))
        return obj


class _Glue(_Map):
    """Two double covers, allowing different elliptic factors."""

    split = False
    kind = "glue"

    def __init__(self, E, F, x0, t, tp, h):
        k = E.base_field()
        c = self.c = _rhs(F, tp)
        d = self.d = (h + t * tp) / c
        self.t, self.tp = t, tp
        # Branch triples are matched by (x-t)(x'-tp) = c*d.
        # Elliptic maps (t+c*z^2,Y), (tp+d/z^2,Y/(c*z^3)) share
        # the same sextic by matching its roots and leading coefficient.
        X = PolynomialRing(k, "x").gen()
        R = X.parent()
        G = _rhs(E, t + c * X**2)
        v = tp * X**2 + d
        G2 = v**3 + F.a2() * v**2 * X**2 + F.a4() * v * X**4 + F.a6() * X**6
        if G != c * c * G2:
            raise ArithmeticError("incompatible double covers")
        s = _root((x0 - t) / c)
        # z = L(X)/X sends z=s to infinity and normalizes the quintic.
        B = self.L = s * X + 1 / G.derivative()(s)
        self.f = R(sum(G[j] * B**j * X ** (6 - j) for j in range(7)))
        if self.f.degree() != 5 or not self.f.is_monic() or not self.f.is_squarefree():
            raise ArithmeticError("invalid odd model of the glued curve")
        self.curve = HyperellipticCurve(self.f)
        self.J = self.curve.jacobian()(k)

    def evaluate(self, P, Q):
        X, L = self.f.parent().gen(), self.L
        A = _divisor(self.J, L**2 - ((P[0] - self.t) / self.c) * X**2, P[1] * X**3) if P else self.J(0)
        B = (
            _divisor(self.J, (Q[0] - self.tp) * L**2 - self.d * X**2, self.c * Q[1] * L**3)
            if Q
            else self.J(0)
        )
        return A + B

    def base_extend(self, L, embed):
        obj = object.__new__(type(self))
        R = PolynomialRing(L, self.f.parent().variable_name())
        obj.L, obj.f = (_map_poly(g, R, embed) for g in (self.L, self.f))
        obj.t, obj.tp, obj.c, obj.d = map(embed, (self.t, self.tp, self.c, self.d))
        obj.curve = HyperellipticCurve(obj.f)
        obj.J = obj.curve.jacobian()(L)
        return obj


def quotient(E, F, T1, T2):
    """Quotient E x F by two independent isotropic generators of order two."""
    k = E.base_field()
    if k != F.base_field() or k.characteristic() == 2:
        raise ValueError("expected a common field of odd characteristic")
    if E.a1() or E.a3() or F.a1() or F.a3():
        raise ValueError("expected y^2 = monic cubic on each elliptic factor")
    P, Q = T1
    R, S = T2
    if any(T.curve() != C or (T and T[1]) for T, C in ((P, E), (R, E), (Q, F), (S, F))):
        raise ValueError("expected points on the specified two-torsion")
    nonzero = ((P, Q), (R, S), (P + R, Q + S))
    if not all(A or B for A, B in nonzero):
        raise ValueError("kernel generators must be independent")
    first = [A for A, B in nonzero if not B]
    second = [B for A, B in nonzero if not A]
    if first or second:
        if len(first) != 1 or len(second) != 1:
            raise ValueError("the kernel is not isotropic")
        return _Axes(E, F, first[0], second[0])
    pairs = sorted(((A[0], B[0]) for A, B in nonzero), key=lambda pair: _key(pair[0]))
    (x0, y0), (x1, y1), (x2, y2) = pairs
    a = (y1 - y0) / (x1 - x0)
    b = y0 - a * x0
    if a * x2 + b == y2:
        out = _IsoGraph(E, F, a, b)
    else:
        mat = matrix(k, [[y, x, 1] for x, y in pairs])
        t, tp, h = mat.solve_right(vector(k, [x * y for x, y in pairs]))
        out = _Glue(E, F, x0, t, tp, h)
    for A, B in nonzero:
        im = out.evaluate(A, B)
        if any(im) if out.split else bool(im):
            raise ArithmeticError("gluing does not kill the prescribed kernel")
    return out
