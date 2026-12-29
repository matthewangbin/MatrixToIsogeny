"""Compatible lifts of the public elliptic basis and the order action."""

from .fastfield import coefficients
from .params import TOWER_SHIFT
from functools import lru_cache
from sage.all import ZZ, GF, PolynomialRing, EllipticCurve, matrix, block_matrix, Zmod, identity_matrix
from . import kg_base as kg
from .kg_base import D, p, k, ii, E, fe, input_basis, order_images, PrimeSquare

from .kg_half import sqrt_fp2

order = 4 * D
R = Zmod(order)
J4 = matrix(R, [[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]])


@lru_cache(None)
def field(s):
    """K_s = k[z_s], z_s^(2^s)=TOWER_SHIFT+i, z_s^2=z_(s-1) when s>1."""
    if s == 0:
        return k
    m = 1 << s
    Z = PolynomialRing(GF(p), "Z").gen()
    assert not (TOWER_SHIFT + ii).is_square()
    L = GF(p ** (2 * m), "z" + str(s), modulus=(Z**m - TOWER_SHIFT) ** 2 + 1)
    assert (L.gen() ** m - TOWER_SHIFT) ** 2 == -1
    return L


@lru_cache(None)
def embed(s):
    L = field(s)
    return k.hom([L.gen() ** (1 << s) - TOWER_SHIFT], L) if s else k.hom([ii], k)


def up(x, s):
    """K_(s-1) to K_s."""
    if s == 1:
        return embed(1)(x)
    data = [0] * (2 << s)
    data[::2] = coefficients(x)
    return field(s)(data)


def restrict(x, s, t):
    """K_s to K_t after checking descent, with t>=1."""
    assert s >= t >= 1
    r = 1 << (s - t)
    coeffs = coefficients(x)
    assert not any(a for j, a in enumerate(coeffs) if j % r)
    return field(t)(coeffs[::r])


def root(z, s):
    """Square root in the indicated field via recursive quadratic norms."""
    if not z:
        return z
    if s == 0:
        if not z.is_square():
            raise ValueError("nonsquare")
        return sqrt_fp2(z)
    K = field(s - 1)
    xs = coefficients(z)
    if s == 1:
        a, b = (k(xs[j] + TOWER_SHIFT * xs[j + 2]) + k(xs[j + 2]) * ii for j in (0, 1))
        d = TOWER_SHIFT + ii
    else:
        a, b = K(xs[::2]), K(xs[1::2])
        d = K.gen()
    if not b:
        try:
            c, e = root(a, s - 1), K.zero()
        except ValueError:
            c, e = K.zero(), root(a / d, s - 1)
    else:
        norm = root(a * a - d * b * b, s - 1)
        try:
            c = root((a + norm) / 2, s - 1)
        except ValueError:
            c = root((a - norm) / 2, s - 1)
        e = b / (2 * c)
    answer = up(c, s) + field(s).gen() * up(e, s)
    assert answer * answer == z
    return answer


def halve(T, s):
    L = field(s)
    EL = EllipticCurve(L, [1, 0])
    EL.set_order((1 - (-p) ** ZZ(1 << s)) ** 2, num_checks=0)
    x, y = up(T[0], s), up(T[1], s)
    i = L.gen() ** (1 << s) - TOWER_SHIFT
    r, v, w = (root(a, s) for a in (x, x - i, x + i))
    if r * v * w != -y:
        r = -r
    assert r * v * w == -y
    h = r * v + v * w + w * r
    H = EL(x + h, -y - (r + v + w) * h)
    assert 2 * H == EL(x, y)
    return H


def basis_tower(P, Q, height):
    A = [(P, Q)]
    for s in range(1, height + 1):
        A.append(tuple(halve(T, s) for T in A[-1]))
    return A


def vector_coeffs(x):
    return [int(a) for a in coefficients(x)]


def div(T):
    return {n: [vector_coeffs(a) for a in T[j].list()] for j, n in enumerate(["u", "v"])}


def point(T):
    return [vector_coeffs(T[0]), vector_coeffs(T[1])]


def high_order_action(base, lifts, c, s=2, low=None):
    """Lift the known action on E[D] to a basis of E[2^s D].

    The default supplies the level 4D used in a response. Higher levels
    can occur in the first block of the chain from the split surface.
    """
    if s < 1:
        raise ValueError("a positive lift level is required")
    m = 1 << s
    ring = Zmod(m * D)
    if low is None:
        P, Q, z = kg.basis()
        _, low = kg.order_matrix(P, Q, z, c)
    EL = base[0].curve()
    out = []
    top = D * base[0], D * base[1]
    multiples = [[a * T for a in range(m)] for T in top]
    delta = {A + B: (a, b) for a, A in enumerate(multiples[0]) for b, B in enumerate(multiples[1])}
    assert len(delta) == m * m
    images = [order_images(H, embed(s + 1)(ii)) for H in lifts]
    for pair, action in zip(zip(*images), low):
        cols = []
        for j, Y in enumerate(pair):
            T = EL(restrict(Y[0], s + 1, s), restrict(Y[1], s + 1, s)) if Y else EL(0)
            x, y = map(ZZ, action.column(j))
            rem = T - x * base[0] - y * base[1]
            a, b = delta[rem]
            x, y = x + a * D, y + b * D
            assert x * base[0] + y * base[1] == T
            cols.append([x, y])
        out.append(matrix(ring, cols).T)
    return public_action(c, out), out


def public_action(c, out):
    def rho(q):
        return sum(a * W for a, W in zip(kg.coords(q), out))

    for x in c.basis:
        for y in c.basis:
            assert rho(x * y) == rho(x) * rho(y)
    return kg.action_function(out, out[0].base_ring())
