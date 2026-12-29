"""Signed geometric maps used in SQIsignD2 key-generation experiments.

The gluing uses two degree-two elliptic covers specialized to E0 : y^2 = x^3 + x. The independent Rosenhain change of
coordinates works for a split odd quintic in odd characteristic.
"""

from .fastfield import coefficients
from .params import P, TOWER_SHIFT
from itertools import permutations

from sage.all import EllipticCurve, HyperellipticCurve, PolynomialRing, matrix, vector


def _key(a):
    """Field coefficients from constant to highest, as unsigned integers."""
    return tuple(int(z) for z in coefficients(a))


def _sqrt(a):
    r = a.sqrt()
    return min((r, -r), key=_key)


def _divisor(J, u, v):
    """A zero of u at infinity contributes the identity in the odd model."""
    if u.is_zero():
        raise ArithmeticError("invalid pullback polynomial")
    if u.degree() == 0:
        return J(0)
    u = u.monic()
    v = v % u
    return J([u, v])


def _map_poly(f, R, embed):
    return R([embed(x) for x in f.list()])


def extend_mumford(D, J, embed):
    """Transfer D to the Jacobian J through an explicit field embedding."""
    R = J.curve().hyperelliptic_polynomials()[0].parent()
    return J([_map_poly(D[0], R, embed), _map_poly(D[1], R, embed)])


class _Gluing:
    """Quotient by the graph matching the two ordered bases on E0[2]."""

    def __init__(self, E, P1, Q1, P2, Q2):
        K = self.field = E.base_field()
        self.E = E
        if tuple(E.a_invariants()) != (0, 0, 0, 1, 0):
            raise ValueError("expected E0 : y^2 = x^3 + x")
        if any(P.curve() != E or not P or P[1] for P in (P1, Q1, P2, Q2)):
            raise ValueError("expected nonzero two-torsion on each factor")
        if P1 == P2 or Q1 == Q2:
            raise ValueError("both projections of the kernel must be bases")
        matching = [(P1, Q1), (P2, Q2), (P1 + P2, Q1 + Q2)]
        self.matching = sorted(matching, key=lambda pair: _key(pair[0][0]))
        # The fractional linear map between branch triples has form
        # (x-t)(x'-t') = c*d. If it is affine the quotient is a product.
        pairs = [(P[0], Q[0]) for P, Q in self.matching]
        M = matrix(K, [[b, a, 1] for a, b in pairs])
        if not M.det():
            raise ValueError("decomposable gluing induced by an elliptic isomorphism")
        t, tp, e = M.solve_right(vector(K, [a * b for a, b in pairs]))
        c = tp**3 + tp
        d = (e + t * tp) / c
        self.t, self.tp, self.c, self.d = t, tp, c, d

        # C0: Y^2 = (t+c*x^2)^3 + (t+c*x^2).
        # C0 -> E0 has maps (t+c*x^2,Y), (t'+d/x^2,Y/(c*x^3)).
        R = self.R = PolynomialRing(K, "x")
        X = R.gen()
        u = t + c * X**2
        F = u**3 + u
        v = tp * X**2 + d
        if F != c**2 * (v**3 + v * X**4):
            raise ArithmeticError("inconsistent second elliptic cover")

        # Send a branch point s above the elliptic root 0 to infinity.
        # x = L(X)/X and Y = Y_new/X^3, with monic transformed quintic.
        s = _sqrt(-t / c)
        l = F.derivative()(s)
        L = self.L = s * X + 1 / l
        f = self.f = sum(F[j] * L**j * X ** (6 - j) for j in range(7))
        if f.degree() != 5 or not f.is_monic() or not f.is_squarefree():
            raise ArithmeticError("invalid glued curve")
        self.curve = HyperellipticCurve(f)
        self.J = self.curve.jacobian()(K)
        if any(self.evaluate(P, Q) != self.J(0) for P, Q in self.matching):
            raise ArithmeticError("gluing does not kill the prescribed graph")

    def _pull(self, P, second):
        # Each elliptic origin pulls back to a hyperelliptic fiber,
        # linearly equivalent to twice the odd model's infinity.
        if not P:
            return self.J(0)
        X, L = self.R.gen(), self.L
        if second:
            u = (P[0] - self.tp) * L**2 - self.d * X**2
            v = self.c * P[1] * L**3
        else:
            u = L**2 - ((P[0] - self.t) / self.c) * X**2
            v = P[1] * X**3
        # These polynomial formulas retain multiplicities at ramified
        # fibers and also work when the fiber contains infinity.
        return _divisor(self.J, u, v)

    def evaluate(self, U, V):
        """Return the signed image of the input (U,V) in J(k)."""
        return self._pull(U, False) + self._pull(V, True)

    def base_extend(self, L, embed):
        """Map the existing cover coefficients without choosing new square roots."""
        B = object.__new__(_Gluing)
        B.field = L
        B.E = E = EllipticCurve(L, [embed(a) for a in self.E.a_invariants()])
        B.matching = [(E(embed(P[0]), 0), E(embed(Q[0]), 0)) for P, Q in self.matching]
        B.t, B.tp = embed(self.t), embed(self.tp)
        B.c, B.d = embed(self.c), embed(self.d)
        B.R = R = PolynomialRing(L, self.R.variable_name())
        B.L = _map_poly(self.L, R, embed)
        B.f = _map_poly(self.f, R, embed)
        B.curve = HyperellipticCurve(B.f)
        B.J = B.curve.jacobian()(L)
        return B

    change_ring = base_extend


def glue(E, P1, Q1, P2, Q2):
    """The (2,2)-isogeny with kernel generated by (P1,Q1), (P2,Q2)."""
    return _Gluing(E, P1, Q1, P2, Q2)


def _nonsquare(K):
    if K.characteristic() == P and K.degree() == 2 and K.gen()**2 == -1:
        return TOWER_SHIFT + K.gen()
    z = K.gen()
    for _ in range(int(K.characteristic())):
        if z and not z.is_square():
            return z
        z += 1
    raise ValueError("no nonsquare on generator plus prime field")


def _transport(J, D, T, scale):
    """Signed transport along t=(ax+b)/(cx+d), Y=scale*y*(-ct+a)^3."""
    if not D:
        return J(0)
    u, v = D[0], D[1]
    x = u.parent().gen()
    a, b, c, d = T
    n = int(u.degree())
    A, B = d * x - b, a - c * x
    transformed_u = sum(u[j] * A**j * B ** (n - j) for j in range(n + 1))
    transformed_v = scale * B**2 * (v[0] * B + v[1] * A)
    image = _divisor(J, transformed_u, transformed_v)
    # In Mumford notation D is a sum of n finite points minus n*infinity.
    # The original base point may become a finite Weierstrass point.
    if n % 2 and c:
        image += J([x - a / c, x.parent().zero()])
    return image


class _Rosenhain:
    def __init__(self, curve, delta0=None):
        f, h = curve.hyperelliptic_polynomials()
        if h or f.degree() != 5 or not f.is_squarefree():
            raise ValueError("expected a smooth odd model y^2=f(x) of genus two")
        K = self.field = f.base_ring()
        self.source = curve
        self.sourceJ = curve.jacobian()(K)
        delta0 = self.delta0 = _nonsquare(K) if delta0 is None else K(delta0)
        if not delta0 or delta0.is_square():
            raise ValueError("delta0 must be a nonsquare")
        roots = sorted(
            getattr(curve, "_ntheta2_roots", None) or f.roots(multiplicities=False), key=_key
        )
        if len(roots) != 5:
            raise ValueError("the five finite branch points must split over k")
        X = f.parent().gen()
        # Represent each branch point by its linear form, including infinity.
        forms = [(K(0), K(1))] + [(K(1), -r) for r in roots]

        def value(L, P):
            return L[1] * P[0] - L[0] * P[1]

        best = None
        # Choose the preimages of infinity, 0, 1. Sorting the other
        # three images is equivalent to testing the six remaining orders.
        for pole, zero, one in permutations(forms, 3):
            m = value(pole, one) / value(zero, one)
            a, b = (m * z for z in zero)
            c, d = pole
            tail = [
                m * value(zero, P) / value(pole, P) for P in forms if P not in (pole, zero, one)
            ]
            tail.sort(key=_key)
            key = tuple(_key(z) for z in tail)
            if best is not None and key > best[0]:
                continue
            # Homogenize f to degree six, then substitute (dX-b, a-cX).
            # Exactly one factor becomes constant, leaving a quintic.
            lc = f.leading_coefficient()
            for r, s in forms:
                linear = r * d - s * c
                lc *= linear if linear else s * a - r * b
            bit = int(not lc.is_square())
            if best is None or (key, bit) < best:
                best = key, bit
                self.T = a, b, c, d
                selected = tail, bit, lc

        tail, self.twist_bit, lc = selected
        delta = delta0 if self.twist_bit else K.one()
        self.params = (*tail, delta)
        self.scale = _sqrt(delta / lc)
        a, b, c, d = self.T
        new = delta * X * (X - 1)
        for t in tail:
            new *= X - t
        check = self.scale**2 * sum(f[j] * (d * X - b) ** j * (a - c * X) ** (6 - j) for j in range(6))
        if new != check:
            raise ArithmeticError("Rosenhain transformation identity failed")
        self.f = new
        self.curve = HyperellipticCurve(new)
        self.J = self.curve.jacobian()(K)
        self.inverse_T = d, -b, -c, a
        self.inverse_scale = 1 / (self.scale * (a * d - b * c) ** 3)

    def evaluate(self, D):
        return _transport(self.J, D, self.T, self.scale)

    def inverse(self, D):
        return _transport(self.sourceJ, D, self.inverse_T, self.inverse_scale)

    def base_extend(self, L, embed):
        """Preserve the original public model and the sign of its y-coordinate."""
        B = object.__new__(_Rosenhain)
        B.field = L
        B.delta0 = embed(self.delta0)
        B.twist_bit = self.twist_bit
        B.params = tuple(map(embed, self.params))
        B.T = tuple(map(embed, self.T))
        B.inverse_T = tuple(map(embed, self.inverse_T))
        B.scale = embed(self.scale)
        B.inverse_scale = embed(self.inverse_scale)
        R = PolynomialRing(L, self.f.parent().variable_name())
        B.f = _map_poly(self.f, R, embed)
        B.curve = HyperellipticCurve(B.f)
        B.J = B.curve.jacobian()(L)
        f = self.source.hyperelliptic_polynomials()[0]
        B.source = HyperellipticCurve(_map_poly(f, R, embed))
        B.sourceJ = B.source.jacobian()(L)
        return B

    change_ring = base_extend


def rosenhain(curve, delta0=None):
    """Least Rosenhain tuple and signed isomorphism of Jacobians over k.

    Return fields are .params=(a1,a2,a3,delta), .twist_bit, .delta0,
    .curve, .J, .T=(a,b,c,d) and .scale. Sort by field coefficients
    (constant first), breaking ties by the twist bit. Methods .evaluate(D)
    and .inverse(D) transport signed divisor classes in either direction.
    """
    return _Rosenhain(curve, delta0)
