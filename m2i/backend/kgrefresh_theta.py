"""Level-two theta calculation for the private E x Jac(C) projection.

The input is three actual points generating an isotropic 4m-lift. The
change of coordinates uses two-torsion translations on the classical
Kummers. Subsequent maps are the square/Hadamard and translate formulas
of Dartois, https://arxiv.org/abs/2407.15492, equations (20)-(25).
The implementation checks the chart and stops on an unsupported zero.
"""

from sage.all import matrix, vector, identity_matrix
from .kg_base import k
from .kg_half import sqrt_fp2


def add(X, Y):
    return X[0] + Y[0], X[1] + Y[1]


def times(n, X):
    return n * X[0], n * X[1]


def kumE(T):
    return [T[0], T[2]] if T else [T.curve().base_ring().one(), 0]


def kumJ(T, f):
    """Classical Kummer of a smooth y^2=f(x), deg f=5 (not necessarily monic)."""
    field = T.parent().curve().base_ring()
    one = field.one()
    if not T:
        return [0, 0, 0, one]
    u, v = T[0], T[1]
    if u.degree() == 1:
        x = -u[0]
        return [0, one, x, f[5] * x * x]
    s, t = -u[1], u[0]
    num = 2 * f[0] + s * f[1] + 2 * t * f[2] + s * t * f[3] + 2 * t * t * f[4] + s * t * t * f[5]
    a, b = v[1], v[0]
    disc = s * s - 4 * t
    if not disc:
        # Along x1=x+h, x2=x-h, the first nonzero coefficient is h^2.
        x = s / 2
        w = a * a - (f[2] + 2 * x * f[3] + 4 * x * x * f[4] + 6 * x**3 * f[5])
    else:
        w = (num - 2 * (a * a * t + a * b * s + b * b)) / disc
    return [one, s, t, w]


def translate(T, points, kummer):
    """Projectivity from a projective frame and its translate by T."""

    def frame(pts):
        c = [vector(k, kummer(x)) for x in pts]
        F = matrix(k, c[:-1]).T
        h = F.inverse() * c[-1]
        assert all(h)
        return matrix(k, [a * b for a, b in zip(h, c[:-1])]).T

    return frame([x + T for x in points]) * frame(points).inverse()


def tensor(A, B):
    return A.tensor_product(B)


def normal(Y):
    a = next(t for t in Y if t)
    return [v / a for v in Y]


def equal(Y, Z):
    return normal(Y) == normal(Z)


def theta_change(bases, f, T4, S2):
    """Diagonalize kernel translations. T4 fixes the canonical signs."""
    p, q = bases[:2]
    a, b, c, d = bases[2:]
    K = lambda X: kumJ(X, f)
    pts = [a + b, c + d, a + d, b + c, a + b + c + d]

    def kum(X):
        return vector(k, [x * y for x in kumE(X[0]) for y in K(X[1])])

    def lift(X):
        return tensor(translate(X[0], [p, q, p + q], kumE), translate(X[1], pts, K))

    U = []
    V = []
    I = identity_matrix(k, 8)
    L = I
    for T, S in zip(T4, S2):
        A = lift(times(2, T))
        B = lift(S)
        z = kum(T)
        i = next(i for i, x in enumerate(z) if x)
        A = A / (A * z)[i] * z[i]
        B = B / sqrt_fp2((B * B)[0, 0])
        assert A * A == B * B == I and A * z == z
        U.append(A)
        V.append(B)
        L = L * (I + A)
    assert L.rank() == 1
    for i in range(3):
        for j in range(3):
            assert U[i] * V[j] == (-1 if i == j else 1) * V[j] * U[i]
            assert V[i] * V[j] == V[j] * V[i]
    rows = [next(r for r in L.rows() if r)]
    for B in V:
        rows.extend([r * B for r in rows])
    Y = matrix(k, rows)
    assert Y.is_invertible()
    return Y


def had(v):
    a, b, c, d, e, f, g, h = v
    a, b, c, d, e, f, g, h = a + b, a - b, c + d, c - d, e + f, e - f, g + h, g - h
    a, c, b, d, e, g, f, h = a + c, a - c, b + d, b - d, e + g, e - g, f + h, f - h
    return [a + e, b + f, c + g, d + h, a - e, b - f, c - g, d - h]


def hs(v):
    return had([x * x for x in v])


def null_ratios(z, samples):
    """Return dual null coordinates b s.t. b_i^2 are proportional to z_i."""
    first = next(i for i, x in enumerate(z) if x)
    b = [k.zero()] * 8
    b[first] = k.one()
    for _ in range(8):
        for l, y in samples:
            for j in range(8):
                u = j ^ l
                if not b[j] or not z[u] or not y[j] or not y[u]:
                    continue
                v = b[j] * y[u] / y[j]
                if b[u] and b[u] != v:
                    raise ArithmeticError("inconsistent theta sign from the 8-lift")
                b[u] = v
        if all(bool(x) == bool(y) for x, y in zip(z, b)):
            break
    if not equal(z, [v * v for v in b]):
        raise ArithmeticError("disconnected theta constants or incompatible chart")
    return b


class Theta3:
    def __init__(self, bases, W, S, t):
        """bases=(P,Q,B1,...,B4) of E x J. W and S are lists of points."""
        assert len(W) == len(S) == 3 and t >= 3
        self.f = f = bases[-1].parent().curve().hyperelliptic_polynomials()[0]
        self.t = t
        # Each tower starts at the order-four point and ends at the
        # chosen lift. Step j uses its point of order 2^(j+3).
        towers = []
        for X in W:
            R = [X]
            for _ in range(t):
                R.append(add(R[-1], R[-1]))
            towers.append(R[::-1])
        H = [r[0] for r in towers]
        lifts = [r[1] for r in towers]
        self.half = H
        self.Y = theta_change(bases, f, H, S)
        self.inv = []
        self.shifts = None
        zero = (bases[0].curve()(0), bases[-1].parent()(0))
        y0 = self.initial(zero)
        for j in range(t):
            if j == 0:
                samples = [(1 << i, hs(self.initial(X))) for i, X in enumerate(lifts)]
            else:
                samples = [(1 << i, hs(self.forward(r[j + 1]))) for i, r in enumerate(towers)]
            z = hs(y0)
            if j == 0 and not all(z):
                for mask in (3, 5, 6, 7):
                    X = zero
                    for i, R in enumerate(lifts):
                        if mask >> i & 1:
                            X = add(X, R)
                    samples.append((mask, hs(self.initial(X))))
            b = null_ratios(z, samples)
            self.inv.append([1 / x if x else k.zero() for x in b])
            if not all(b):
                if j != 0:
                    raise ArithmeticError("interior gluing not supported")
                missing = {i for i in range(8) if not b[i]}
                self.shifts = []
                for i, T in enumerate(H):
                    l = 1 << i
                    keep = [a for a in missing if b[a ^ l]]
                    common = [a for a in range(8) if b[a] and b[a ^ l]]
                    if keep and common:
                        self.shifts.append((T, l, keep, common))
                        missing.difference_update(keep)
                if missing:
                    raise ArithmeticError("insufficient gluing shifts")
            y0 = had(b)
        self.origin = y0
        for X in W:
            assert equal(self.forward(times(4, X)), y0)

    def initial(self, X, embed=None):
        A, T = X
        h = A.curve().base_ring()
        Y = self.Y if embed is None else embed
        f = self.f if h == k else T.parent().curve().hyperelliptic_polynomials()[0]
        return list(Y * vector(h, [x * y for x in kumE(A) for y in kumJ(T, f)]))

    def forward(self, X, ext=None):
        if ext is None:
            Y, inv, shifts = self.Y, self.inv, self.shifts
        else:
            Y, inv, shifts = ext
        v = self.initial(X, Y)
        for j, iv in enumerate(inv):
            z = [a * b for a, b in zip(hs(v), iv)]
            if j == 0 and shifts:
                for T, l, keep, common in shifts:
                    w = [a * b for a, b in zip(hs(self.initial(add(X, T), Y)), iv)]
                    match = next((a for a in common if w[a ^ l]), None)
                    if match is None:
                        raise ArithmeticError("gluing overlap vanished")
                    c = z[match] / w[match ^ l]
                    assert c and all(z[a] == c * w[a ^ l] for a in common)
                    for a in keep:
                        z[a] = c * w[a ^ l]
            v = had(z)
        return v
