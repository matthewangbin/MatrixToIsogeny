"""Build and evaluate an elliptic projection during honest key generation."""

from itertools import combinations
from sage.all import ZZ, Zmod, vector, matrix, block_matrix, identity_matrix
from .kgseg import k, R, F, kg, D, P, Q, E, ii, zeta, low_matrices, star, lincomb, coords, mat
from .kg_base import fe
from .kgrefresh_theta import Theta3
from .kgrefresh_cols import rho_col
from .kg_half import sqrt_fp2

J2 = matrix(R, [[0, 1], [-1, 0]])


def liftmat(M, S):
    return matrix(S, M.nrows(), M.ncols(), [ZZ(x) for x in M.list()])


def complete(gram, W):
    """Dual columns V with W^t gram V=I. Working over Z/2^a."""
    B = W.T * gram
    for cols in combinations(range(B.ncols()), W.ncols()):
        L = B.matrix_from_columns(list(cols))
        if L.det().is_unit():
            C = matrix(gram.base_ring(), W.nrows(), W.ncols())
            for i, v in zip(cols, L.inverse().rows()):
                C.set_row(i, v)
            return C
    raise ArithmeticError("dependent columns modulo two")


def upper(M):
    return matrix(M.base_ring(), M.nrows(), M.ncols(), lambda i, j: M[i, j] if i < j else 0)


def isotropic(gram, r, t, eta, trial=0):
    """K=< (eta,r)(E[m]),(0,T)> and an isotropic 4m-lift.

    The lift is allowed to depart from the graph. Only its reduction to m
    prescribes the actual quotient kernel.
    """
    m = ZZ(1) << t
    z = Zmod(m)
    R4 = Zmod(4 * m)
    U = gram.change_ring(z)
    r = r.change_ring(z)
    G = r.T * U * r
    assert G.det().is_unit()
    O = identity_matrix(z, 4) - r * G.inverse() * r.T * U
    orth = [v for v in O.columns() if v.change_ring(F)]
    v = orth[trial % len(orth)]
    assert not r.T * U * v
    A = eta.change_ring(z).stack(r).augment(vector(z, [0, 0] + list(v)))
    Q = block_matrix(R, [[J2, 0], [0, gram]])
    assert not A.T * Q.change_ring(z) * A
    G = Q.change_ring(R4)
    W = liftmat(A, R4)
    X = complete(G, W)
    W = W + X * (-upper(W.T * G * W))
    assert not W.T * G * W and W.change_ring(z) == A
    X = complete(G, W)
    X = X + W * upper(X.T * G * X)
    assert not X.T * G * X and W.T * G * X == identity_matrix(R4, 3)
    return W, X.change_ring(F)


def onproduct(bases, c, level):
    # c is a vector of coefficients mod level, not mod D.
    mult = D // level
    a, b = map(ZZ, c[:2])
    return (a * mult) * P + (b * mult) * Q, kg.jmul(mult, lincomb(bases, c[2:]))


def calibrate(geom, a, b):
    """Identify the E projection without computing equations for the other factor.

    On a product E x A' the level-two coordinates are a Segre product in
    some linear basis. Four independent pairs of linear forms recover the
    projective x coordinate. Rank 12 identifies this entire space.
    """
    J0 = geom.half[0][1].parent()(0)
    etaP = a * P - b * E(-P[0], ii * P[1])
    assert etaP and (D // 2) * etaP
    rows = []
    for i in range(16):
        y = geom.forward((i * P, J0))
        T = i * etaP
        rows.append([T[2] * x for x in y] + [-(T[0] if T else 1) * x for x in y])
    M = matrix(k, rows)
    C = M.right_kernel().basis_matrix()
    if C.nrows() != 4:
        raise ArithmeticError("elliptic projection ambiguity, rank " + str(M.rank()))
    assert (
        C.matrix_from_columns(list(range(8))).stack(C.matrix_from_columns(list(range(8, 16)))).rank()
        == 8
    )
    return C, etaP


def project(geom, C, T, shift=None, ext=None):
    if shift is None:
        shift = E(0)
    y = geom.forward((shift, T), ext)
    L = shift.curve().base_ring()
    V = vector(L, y)
    u = C[:, :8] * V
    w = C[:, 8:] * V
    if not w:
        assert u
        return None
    i = next(j for j, x in enumerate(w) if x)
    x = u[i] / w[i]
    assert u == x * w
    return x


def signed(geom, C, T, U, V, ext=None):
    E0 = U.curve()
    x = project(geom, C, T, E0(0), ext)
    xs = project(geom, C, T, U, ext)
    if x is None:
        assert xs == V[0]
        return E0(0)
    y = sqrt_fp2(x**3 + x)
    Y = E0(x, y)

    def match(Z):
        A = Z + V
        return (A[0] if A else None) == xs

    if match(Y):
        assert (not y) or not match(-Y)
        return Y
    assert match(-Y)
    return -Y


def elliptic_coords(T):
    return [kg.log_mu(kg.weil_pairing(T, Q, D), zeta), kg.log_mu(kg.weil_pairing(P, T, D), zeta)]


def one_column(state, low, bits, col, trial=0):
    v, n, a, b, t = col
    m = ZZ(1) << t
    assert t <= bits and m == n + a * a + b * b and n % 2 == 1
    assert (star(v) * state.H * v)[0, 0] == n
    z = Zmod(m)
    V = rho_col(v)
    r = low.change_ring(z) * V.change_ring(z)
    eta = a * identity_matrix(R, 2) + b * low_matrices[1]
    assert eta.T * J2 * eta == (m - n) * J2
    assert r.T * state.gram.change_ring(z) * r == n * J2.change_ring(z)
    W, S = isotropic(state.gram, r, t, eta, trial)

    def points(C, level):
        if not hasattr(state, "raw"):
            return [onproduct(state.bases, c, level) for c in C.columns()]
        mult = D // level
        coords = [[mult * ZZ(x) for x in c] for c in C.columns()]
        vals = kg.multi(state.raw, [c[2:] for c in coords])
        return [(c[0] * P + c[1] * Q, state.model.inverse(T)) for c, T in zip(coords, vals)]

    L = points(W, 4 * m)
    dual = points(S, 2)
    geom = Theta3([P, Q] + state.bases, L, dual, t)
    C, etaP = calibrate(geom, a, b)
    out = [signed(geom, C, T, P, etaP) for T in state.bases]
    B = matrix(R, [elliptic_coords(T) for T in out]).T
    for T, (x, y) in zip(out, B.columns()):
        assert ZZ(x) * P + ZZ(y) * Q == T
    Y = state.gram.inverse() * B.T * J2
    assert Y.T * state.gram * Y == n * J2
    assert Y.change_ring(z) == r
    assert Y.change_ring(low.base_ring()) == low * V.change_ring(low.base_ring())
    return (
        V,
        Y,
        (geom, C, etaP, B),
        dict(
            v=[[int(x) for x in coords(q)] for q in v.list()],
            n=int(n),
            a=int(a),
            b=int(b),
            t=t,
            lift4m=mat(W),
            supplement2=mat(S),
            projection_dual=mat(B),
            images_in_basis=mat(Y),
            dual_points=[[fe(T[0]), fe(T[1])] if T else None for T in out],
            calibration_rank=12,
            theta_zero=[fe(x) for x in geom.origin],
        ),
    )
