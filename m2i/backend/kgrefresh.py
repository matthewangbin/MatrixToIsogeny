"""Transport point images to the public basis and recover matrix columns."""

from itertools import combinations
from types import SimpleNamespace
from sage.all import ZZ, Zmod, matrix
from .kgseg import kg, rosenhain, pairing_matrix, R, D, zeta


def geom_basis(curve, images=None):
    model = rosenhain(curve)
    # On the raw model, transporting the public pole adds a common
    # Weierstrass point to weight-one inputs. Work in the public model
    # for Miller and multi-scalar operations to avoid these intersections.
    raw = kg.public_candidates(model, kg.encode_surface(model))
    B = kg.ncore.transport(model, raw, True)
    assert kg.ncore.transport(model, B) == raw
    state = SimpleNamespace(A=curve, bases=B, raw=raw, model=model)
    if images is None:
        state.gram = gram_of(pairing_matrix(raw, D))
    else:
        state.M = geometric_action(state, images)
    return state


def gram_of(Z):
    # One batch gives all six entries below the diagonal.
    G = matrix(R, 4)
    assert all(Z[i, i] == 1 for i in range(4))
    pairs = [(i, j) for i in range(4) for j in range(i)]
    assert all(Z[j, i] * Z[i, j] == 1 for i, j in pairs)
    values = [Z[i, j] for i, j in pairs]
    logs = kg.ncore.coords(values, zeta)
    for (i, j), a in zip(pairs, logs):
        G[i, j] = a
        G[j, i] = -a
    assert G.det().is_unit()
    return G


def geometric_action(state, ys):
    if not hasattr(state, "raw"):
        state.raw = kg.ncore.transport(state.model, state.bases)
    images = kg.ncore.transport(state.model, ys)
    Z = pairing_matrix(state.raw + images, D)
    if not hasattr(state, "gram"):
        state.gram = gram_of(Z)
    count = len(images)
    vals = [Z[i, 4 + j] for i in range(4) for j in range(count)]
    coords = kg.ncore.coords(vals, zeta)
    M = state.gram.inverse() * matrix(R, 4, count, coords)
    assert images == kg.multi(state.raw, M.columns())
    return M


def divide(B, d):
    assert all(ZZ(c) % (1 << d) == 0 for c in B.list())
    return matrix(Zmod(D >> d), B.nrows(), B.ncols(), [ZZ(c) >> d for c in B.list()])


def combine(X, Y):
    # X and Y concatenate all known columns in domain and codomain.
    for S in combinations(range(X.ncols()), 4):
        A = X.matrix_from_columns(list(S))
        if A.det().is_unit():
            M = Y.matrix_from_columns(list(S)) * A.inverse()
            assert M * X == Y
            return M
    raise ArithmeticError("columns do not span")
