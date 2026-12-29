"""Fixed torsion data and quotient matrices for free rank-two kernels."""

from itertools import combinations, product
from functools import lru_cache
from sage.all import GF, ZZ, Zmod, matrix, vector
from . import kg_base as kg
from .kg_base import p, k, E, D, ii, PrimeSquare, star, mat, lincomb
from . import kg_lift as high
from .kg_pairing import pairing_matrix
from .kg_glue import rosenhain, extend_mumford
from .kg_richelot import Richelot, Decomposable
from .sqid2_prime import _scale, _integral, coords
from . import kgseg_product

F = GF(2)
R = Zmod(D)
B0 = kg.basis()
P, Q, zeta = B0
ctx2 = PrimeSquare(p, 2)
O = ctx2.B
I = ctx2.I
rho, low_matrices = kg.order_matrix(P, Q, zeta, ctx2)


def kernel(A):
    """Free kernel in the actual alternating (factor-interleaved) basis."""
    S = A.base_ring()
    for rows in combinations(range(4), 2):
        B = A.matrix_from_rows(list(rows))
        for cols in combinations(range(4), 2):
            L = B.matrix_from_columns(list(cols))
            if not L.det().is_unit():
                continue
            free = [n for n in range(4) if n not in cols]
            G = matrix(S, 4, 2)
            C = -L.inverse() * B.matrix_from_columns(free)
            for i in range(2):
                G[free[i], i] = 1
                G[cols[i], :] = C[i, :]
            if A * G != 0:
                raise ValueError("not free at this level")
            return G
    raise ValueError("rank below two")


def ker_to_mat(K, actions, H=I):
    """Recover the quotient marking from the geometric kernel coordinates."""
    S = K.base_ring()
    n = ZZ(S.order())
    A, B = K.matrix_from_rows([0, 2]), K.matrix_from_rows([1, 3])
    lift = matrix(S, [M.list() for M in actions]).inverse()

    def quat(U):
        return sum(
            (((ZZ(y) + n // 2) % n) - n // 2) * basis
            for y, basis in zip(vector(S, U.list()) * lift, ctx2.basis)
        )

    for zvec in product((0, 1), repeat=4):
        Z = matrix(S, 2, 2, zvec)
        if (A + Z * B).det().is_unit():
            break
    else:
        raise ValueError("kernel rank")
    z, b = quat(Z), quat(B * (A + Z * B).inverse())
    W = matrix(O, [[n, n * z], [-b, 1 - b * z]])
    adj = matrix(O, [[1 - z * b, -n * z], [b, n]])
    G = _scale(star(adj) * H * adj, 1, n)
    _integral(G, W, adj)
    assert W * adj == adj * W == n * I
    assert star(W) * G * W == n * H
    return W, G, adj


def times(n, T):
    if isinstance(T, tuple):
        return (n * T[0], n * T[1])
    return kg.jmul(n, T) if hasattr(T.parent(), "curve") else n * T


def zero(T):
    return not any(T) if isinstance(T, tuple) else not T


def mulbasis(PQ, v):
    A, B = PQ
    a, b, c, d = map(ZZ, v)
    return a * A + c * B, b * A + d * B


def two_step(A, T, U):
    assert not zero(T) and not zero(U) and T != U
    assert zero(times(2, T)) and zero(times(2, U))
    if isinstance(A, tuple):
        return kgseg_product.quotient(*A, T, U)
    try:
        return Richelot(A, T, U)
    except Decomposable:
        from .kgseg_split import Split

        return Split(A, T, U)


def cod(step):
    return (step.E, step.F) if getattr(step, "split", False) else step.curve


def source(K, level):
    pair = (times(D >> level, P), times(D >> level, Q))
    return [mulbasis(pair, v) for v in K.columns()]


@lru_cache(None)
def tower_info():
    T = high.basis_tower(P, Q, 3)
    # Derive the public action from these very lifts, including both high bits.
    A, L = high.high_order_action(T[2], T[3], ctx2, low=low_matrices)
    assert [M.change_ring(R) for M in L] == low_matrices
    return T, A, L


@lru_cache(None)
def high_zeta():
    P4, Q4 = tower_info()[0][2]
    z = kg.weil_pairing(P4, Q4, 4 * D)
    assert z**4 == high.embed(2)(zeta)
    return z


@lru_cache(None)
def lifted_product(s):
    """Public basis of E[2^s D] with the compatible action of the order."""
    tower, action, _ = tower_info()
    if s == 2:
        return tower[2], action
    if s < 1:
        raise ValueError("expected a positive lift height")
    T = list(tower)
    for level in range(len(T), s + 2):
        T.append(tuple(high.halve(X, level) for X in T[-1]))
    action, mats = high.high_order_action(T[s], T[s + 1], ctx2, s=s, low=low_matrices)
    assert [M.change_ring(R) for M in mats] == low_matrices
    return T[s], action
