"""Weil pairing on a genus-two Jacobian of a split odd model y^2 = f(x).

The Miller loop works for n a power of two, including small divisors of n.
No discrete logarithms, isogeny data, or private marking are used. The
normalization at infinity uses t = x^2/y so nonsquare twists are supported.
"""

from sage.all import ZZ, matrix


class _Collision(ArithmeticError):
    pass


def _double(u, v, f):
    """Return 2D and the normalized function with divisor 2D - [2D].

    Each Mumford divisor [u,v] denotes its positive part minus deg(u)*oo.
    The function is vertical * (y-r) / reduced, divided by its leading
    coefficient at infinity. The last two factors are omitted if no
    Cantor reduction was necessary.
    """
    R, lc = u.parent(), f.leading_coefficient()
    vertical = u.gcd(v).monic()
    q = u // vertical
    # The roots of vertical are Weierstrass points and contribute
    # vertical(x) to the function, with zero contribution to [2D].
    leading = lc ** (-vertical.degree())
    if not q.degree():
        return R.one(), R.zero(), (vertical, None, None, leading)
    v = v % q
    # Tangent interpolation modulo q^2 for the remaining positive part.
    r = v + q * ((((f - v * v) // q) * (2 * v).inverse_mod(q)) % q)
    doubled = q * q
    if q.degree() == 1:
        return doubled, r, (vertical, None, None, leading)
    reduced, rem = (f - r * r).quo_rem(doubled)
    if rem or reduced.degree() not in (1, 2):
        raise ArithmeticError("Cantor tangent reduction failed")
    reduced = reduced.monic()
    # x ~ t^-2/lc, y ~ t^-5/lc^2. If r is cubic its leading term
    # dominates y; otherwise y dominates and the reduction is linear.
    leading *= (-r[3] if r.degree() == 3 else 1) / lc
    return reduced, (-r) % reduced, (vertical, r, reduced, leading)


def _norm(u, h):
    """Norm of h modulo the monic Mumford polynomial u of degree 1 or 2."""
    h = h % u
    if h.degree() <= 0:
        return h[0] ** u.degree()
    a, b = h[0], h[1]
    return a * (a - b * u[1]) + b * b * u[0]


class _Miller:
    def __init__(self, D, n):
        self.D, self.n = D, n
        self.J = J = D.parent()
        f, h = J.curve().hyperelliptic_polynomials()
        if h or f.degree() != 5 or f.base_ring().characteristic() == 2:
            raise ValueError("expected an odd quintic y^2=f(x) in odd characteristic")
        self.K = J.curve().base_ring()
        if f.base_ring() != self.K:
            f = f.change_ring(self.K)
        self.f = f
        self.steps = []
        u, v = D[0], D[1]
        for _ in range(n.nbits() - 1):
            u, v, step = _double(u, v, f)
            self.steps.append(step)
        if u.degree():
            raise ValueError("the point is not killed by n")

    def evaluate(self, E):
        """Evaluate f_{n,D}, normalized at infinity, on the finite part of E."""
        u, v = E[0], E[1]
        d = u.degree()
        num = den = self.K.one()
        if not d:
            return num
        for vertical, r, reduced, leading in self.steps:
            num = num * num
            den = den * den * leading**d
            if vertical.degree():
                num *= _norm(u, vertical)
            if r is not None:
                num *= _norm(u, v - r)
                den *= _norm(u, reduced)
        if not num or not den:
            raise _Collision("support intersects a Miller function")
        return num / den


def _translations(J, B, n, f):
    """Move B by an auxiliary class to avoid intersecting Miller supports.

    This fallback is for the maximal models used here. Over F_(p^2) their
    rational group is killed by p+1, so [ (p+1)/n ] yields n-torsion.
    """
    k = J.curve().base_ring()
    p = ZZ(k.characteristic())
    if k.degree() != 2 or (p + 1) % n:
        raise ArithmeticError("collision outside the maximal-model fallback")
    X = f.parent().gen()
    seed = k.gen()
    points = []
    for i in range(96):
        x = seed + i
        y2 = f(x)
        if not y2 or not y2.is_square():
            continue
        y = y2.sqrt()
        points.append(J([X - x, X.parent()(y)]))
        if len(points) < 2:
            continue
        S = ((p + 1) // n) * (points[-1] + points[-2])
        T = B + S
        if not S or not T:
            continue
        yield T, S


def _translated_pairing(A, B):
    n = A.n
    for T, S in _translations(A.J, B.D, n, A.f):
        try:
            # B is represented by T-S. Since n is even the common-infinity
            # sign is 1, and the normalizations cancel all constant factors.
            return (
                A.evaluate(T)
                * _Miller(S, n).evaluate(A.D)
                / (A.evaluate(S) * _Miller(T, n).evaluate(A.D))
            )
        except _Collision:
            continue
    raise ArithmeticError("could not move divisors away from Miller supports")


def _pair(A, B):
    if A.J != B.J:
        raise ValueError("both points must be on the same Jacobian")
    if not A.D or not B.D or A.D == B.D or A.D == -B.D:
        return A.K.one()
    if A.n == 2:
        # The even branch subsets intersect at infinity for degree-one u.
        u, v = A.D[0], B.D[0]
        return A.K(-1) ** (u.gcd(v).degree() + u.degree() * v.degree())
    try:
        # Weil reciprocity with the common base point at infinity gives
        # sign (-1)^(n*deg(u_A)*deg(u_B)), equal to one here.
        ans = A.evaluate(B.D) / B.evaluate(A.D)
    except _Collision:
        ans = _translated_pairing(A, B)
    if ans**A.n != 1:
        raise ArithmeticError("pairing is not an n-th root of unity")
    return ans


def _level(n):
    n = ZZ(n)
    if n < 2 or not n.is_power_of(2):
        raise ValueError("expected a power of two n >= 2")
    return n


def weil_pairing(D, E, n):
    """Weil pairing on the canonically polarized Jacobian, n a power of two."""
    return pairing_matrix([D, E], n)[0, 1]


def pairing_matrix(divisors, n):
    """All ordered Weil pairings, as a multiplicative matrix over k."""
    n = _level(n)
    divisors = list(divisors)
    paths = [_Miller(D, n) for D in divisors]
    if not paths:
        raise ValueError("expected at least one point")
    result = matrix(paths[0].K, len(paths), len(paths))
    for i, A in enumerate(paths):
        result[i, i] = 1
        for j in range(i + 1, len(paths)):
            result[i, j] = v = _pair(A, paths[j])
            result[j, i] = 1 / v
    return result
