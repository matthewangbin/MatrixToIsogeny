"""Public parameters, torsion bases, order action and model encoding."""

from .fastfield import coefficients
from .params import F, COFACTOR, P, FIELD_BITS, MODEL_BITS, MODEL_BYTES, TOWER_SHIFT
from sage.all import (
    GF,
    ZZ,
    EllipticCurve,
    PolynomialRing,
    HyperellipticCurve,
    identity_matrix,
    matrix,
    set_random_seed,
)
from .sqid2_prime import PrimeSquare, coords, star
from .kg_glue import glue, rosenhain
from .kg_half import sqrt_fp2
from . import ncore
from .fastjac import lincomb, mul as jmul, multi

f = F
D = ZZ(2) ** f
p = ZZ(P)
N0 = p.next_prime()
k = GF(p**2, "ii", modulus=[1, 0, 1])
ii = k.gen()
E = EllipticCurve(k, [1, 0])
E.set_order((p + 1) ** 2, num_checks=0)  # trace zero over Fp, Fr_p^2 = [-p]


def fe(x):
    return [int(c) for c in coefficients(x)]


def mat(A):
    return [[int(x) for x in r] for r in A.rows()]


def weil_pairing(P, Q, level):
    """Weil pairing of elliptic curve points via SageMath."""
    return P.weil_pairing(Q, level)


def basis():
    """Deterministic ordered basis P,Q. Independent reductions mod 2 suffice."""
    out, tops = [], []
    for a, b in ((s - b, b) for s in range(1, 129) for b in range(s + 1)):
        x = k(a) + k(b) * ii
        y2 = x**3 + x
        if not y2 or not y2.is_square():
            continue
        y = sqrt_fp2(y2)
        P = COFACTOR * E(x, min((y, -y), key=fe))
        top = (D // 2) * P
        if not top or top in tops:
            continue
        assert not 2 * top
        tops.append(top)
        out.append(P)
        if len(out) == 2:
            break
    if len(out) != 2:
        raise ArithmeticError("deterministic torsion basis search exhausted")
    P, Q = out
    zeta = weil_pairing(P, Q, D)
    assert zeta ** (D // 2) == -1
    return P, Q, zeta


def input_basis(P, Q):
    O = P.curve()(0)
    return [(P, O), (O, P), (Q, O), (O, Q)]


def order_images(lift, iota):
    """Evaluate the four fixed order generators at 2*lift in a single pass."""
    if not lift:
        return (lift,) * 4

    def I(T):
        return T.curve()(-T[0], iota * T[1]) if T else T

    J = lift.curve()(lift[0] ** p, lift[1] ** p)
    P = 2 * lift
    return P, I(P), I(lift) + J, lift + I(J)


def dyadic_field(u):
    """Fixed inclusion k -> L, [L:k]=2^(u+1); L contains E[2*M*D]."""
    r = 2 << u
    Z = PolynomialRing(GF(p), "Z").gen()
    # z^r = TOWER_SHIFT + i. Keep the embedding and its inverse explicit.
    L = GF(p ** (2 * r), "z", modulus=(Z**r - TOWER_SHIFT) ** 2 + 1)
    iw = L.gen() ** r - TOWER_SHIFT
    assert iw**2 == -1 and pow(-p, r, r * D) == 1

    def up(x):
        a, b = coefficients(x)
        return L(a) + L(b) * iw

    def down(x):
        v = coefficients(x)
        y = k(v[0] + TOWER_SHIFT * v[r]) + k(v[r]) * ii
        if up(y) != x:
            raise ArithmeticError("point does not descend to k")
        return y

    return L, iw, up, down


def lift_point(P, EL, up, iw, levels):
    """Signed [2^levels]-preimage. Every sign choice with correct product works."""
    if not P:
        return EL(0)
    T = EL(up(P[0]), up(P[1]))
    start = T
    for _ in range(levels):
        x, y = T[0], T[1]
        r, s, t = [a.sqrt(extend=False) for a in (x, x - iw, x + iw)]
        if r * s * t != -y:
            r = -r
        assert r * s * t == -y
        h = r * s + s * t + t * r
        T = EL(x + h, -y - (r + s + t) * h)
    assert (2**levels) * T == start
    return T


from sage.all import Zmod, vector, block_matrix
from .kg_pairing import pairing_matrix

R = Zmod(D)
I4 = identity_matrix(R, 4)
I2 = identity_matrix(R, 2)
J4 = block_matrix(R, [[0, I2], [-I2, 0]])


def log_mu(x, zeta):
    """Coordinates in the public smooth group mu_D, fixed public basis."""
    r, w = ZZ(0), 1 / zeta
    for j in range(f):
        if x ** (D >> (j + 1)) != 1:
            r += ZZ(1) << j
            x *= w
        w *= w
    if x != 1:
        raise ValueError("incorrect pairing subgroup")
    return R(r)


def order_matrix(P, Q, zeta, ctx):
    """Action in the actual E0[D] basis. Abstract rho_N is not used here."""
    L, iw, up, down = dyadic_field(0)
    EL = EllipticCurve(L, [1, 0])
    images = [order_images(lift_point(T, EL, up, iw, 1), iw) for T in (P, Q)]
    mats = []
    for pair in zip(*images):
        cols = []
        for A in pair:
            A = E(down(A[0]), down(A[1])) if A else E(0)
            x = log_mu(weil_pairing(A, Q, D), zeta)
            y = log_mu(weil_pairing(P, A, D), zeta)
            assert ZZ(x) * P + ZZ(y) * Q == A
            cols.append([x, y])
        mats.append(matrix(R, cols).T)

    def rho(b):
        return sum(c * M for c, M in zip(coords(b), mats))

    for a in ctx.basis:
        for b in ctx.basis:
            assert rho(a * b) == rho(a) * rho(b)
    return action_function(mats, R), mats


def action_function(mats, ring):
    # Fixed order basis. Build the four interleaved blocks directly, avoiding
    # a Sage block-matrix parent and all its coercions at every call.
    columns = list(zip(*(list(map(ZZ, b.list())) for b in mats)))

    def action(A):
        if A.dimensions() != (2, 2):
            raise ValueError("expected a 2x2 matrix")
        blocks = []
        for q in A.list():
            a, b, c, d = coords(q)
            blocks.append([a * i + b * j + c * u + d * v for i, j, u, v in columns])
        x, y, z, w = blocks
        return matrix(
            ring,
            4,
            4,
            [
                x[0],
                y[0],
                x[1],
                y[1],
                z[0],
                w[0],
                z[1],
                w[1],
                x[2],
                y[2],
                x[3],
                y[3],
                z[2],
                w[2],
                z[3],
                w[3],
            ],
        )

    return action


def public_candidates(model, encoded):
    """Four independent reproducible points from just the public model."""
    if getattr(model, "_public_code", None) == encoded:
        return list(model._public_points)
    basis4, span = [], [model.J(0)]
    for a, b in ncore.reference_abscissas(encoded, 2048):
        x = k(a) + ii * k(b)
        c = model.f(x)
        if not c or not c.is_square():
            continue
        y = sqrt_fp2(c)
        y = min([y, -y], key=fe)
        X = model.f.parent().gen()
        T = jmul(COFACTOR, model.J([X - x, model.f.parent()(y)]))
        top = jmul(D // 2, T)
        if top in span:
            continue
        if top + top:
            raise ValueError("candidate point outside D-torsion")
        span += [S + top for S in span]
        basis4.append(T)
        if len(basis4) == 4:
            model._public_points = tuple(basis4)
            model._public_code = encoded
            return basis4
    raise ArithmeticError("public basis search exhausted")


def symplectic_change(G):
    rest = list(I4.columns())
    U, V = [], []

    def e(v, w):
        return v.dot_product(G * w)

    while rest:
        a = rest.pop(0)
        b = rest.pop(next(i for i, x in enumerate(rest) if e(a, x).is_unit()))
        b = e(a, b) ** (-1) * b
        rest = [t + e(b, t) * a - e(a, t) * b for t in rest]
        U.append(a)
        V.append(b)
    S = matrix(R, U + V).T
    assert S.T * G * S == J4
    return S


def encode_surface(model):
    values = [v for a in model.params[:3] for v in fe(a)]
    code = 0
    for v in values:
        code = (code << FIELD_BITS) | v
    code = (code << 1) | int(model.twist_bit)
    assert len(values) == 6 and code.bit_length() <= MODEL_BITS
    return code.to_bytes(MODEL_BYTES, "big")
