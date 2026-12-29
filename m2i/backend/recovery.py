"""Recovery on one block and the final change of basis, adapted from SQIsignD2."""

from sage.all import ZZ, Zmod, matrix, identity_matrix
from . import surface_blocks as m
from .kgseg import D, O, R, high, high_zeta, kg, rho, tower_info
from .kgseg import extend_mumford, lifted_product, mulbasis
from .kgrefresh import divide, combine, gram_of, geometric_action
from .kgrefresh_project import liftmat, upper, one_column
from .kgrefresh_ext import extend_program
from .kgrefresh_cols import find_columns
from .kgrefresh_high import lift_basis
from .params import F as TORSION_BITS, TOWER_SHIFT
from .theta2 import evaluate_path

if not __debug__:
    raise RuntimeError("Assertions are required")


def _lift_data(model, raw, gram, J4, basis_change=None):
    """Keep the signed lifts and all checks independent of materialization."""
    if raw is None:
        raw = kg.public_candidates(model, kg.encode_surface(model))
    if gram is None:
        gram = gram_of(m.pairing_matrix(raw, D))
    B4 = lift_basis(model.J, raw)
    if J4 is not None and B4[0].parent() is not J4:
        if B4[0].parent().curve() != J4.curve():
            raise ArithmeticError("lifted basis has the wrong curve")
        B4 = [J4([P[0], P[1]]) for P in B4]
    Z = m.pairing_matrix(B4, 4 * D)
    z = high_zeta()
    small = {z ** (i * D): i for i in range(4)}
    G = liftmat(gram, high.R)
    for i in range(4):
        for j in range(i + 1, 4):
            G[i, j] += D * small[Z[i, j] / z ** ZZ(G[i, j])]
            G[j, i] = -G[i, j]
    if basis_change is None:
        basis_change = kg.symplectic_change(gram)
    S = liftmat(basis_change, high.R)
    delta = S.T * G * S - high.J4
    assert not delta.change_ring(R)
    S = S * (identity_matrix(high.R, 4) + high.J4 * upper(delta))
    assert S.T * G * S == high.J4
    return B4, G, S


def high_marking(end, programs, basis_change):
    ext = end.model.base_extend(high.field(2), high.embed(2))
    raw, G, S = _lift_data(end.model, end.raw, end.gram, ext.J, basis_change)
    # The retained projection is evaluated on the block model. Transfer the
    # canonical signed lifts back through the exact same curve isomorphism.
    T = kg.ncore.transport(ext, raw, True)
    assert kg.ncore.transport(ext, T) == raw
    _, act, _ = tower_info()
    V = matrix(high.R, 4, 0)
    Y = matrix(high.R, 4, 0)
    J2 = matrix(high.R, [[0, 1], [-1, 0]])
    Ginv = G.inverse()
    for (v, n, _, _, _), prog in programs:
        B = extend_program(prog, T)
        a = act(v.augment(matrix(O, 2, 1))).matrix_from_columns([0, 2])
        b = Ginv * B.T * J2
        assert b.T * G * b == n * J2
        V = V.augment(a)
        Y = Y.augment(b)
    F = combine(V, Y)
    assert F.change_ring(R) == end.mu
    mu = S.inverse() * F
    assert mu.T * high.J4 * mu == high.J4 * act(end.H)
    return mu, (raw, S)


def _first_precision(state, block, steps, low, V, extra):
    """Recover extra low bits through the already known first block.

    Write A for two columns of the action of W^dagger at level 2^s D
    and split A = U + 2^s T, with 0 <= U_ij < 2^s. On the lifted
    product basis the image of A is divisible by 2^(b-s) at level D.
    The term 2^s T has known image M T. Only U needs an evaluation
    over the extension. Its image is D-torsion, hence descends to k.
    """
    pair, action = lifted_product(extra)
    pivots = V.change_ring(m.F).T.pivots()
    missing = [i for i in range(4) if i not in pivots]
    assert len(missing) == 2 and extra <= block.b
    A = action(block.adj).matrix_from_columns(missing)
    U = A.change_ring(Zmod(1 << extra))
    assert not V.change_ring(U.base_ring()) * U
    T = matrix(R, 4, len(missing), [ZZ(x) >> extra for x in A.list()])
    inputs = [mulbasis(pair, col) for col in U.columns()]
    L, up = high.field(extra), high.embed(extra)
    images = evaluate_path(steps, inputs, L, up)

    def down(x):
        coeffs = high.coefficients(x)
        z = kg.k(coeffs[0]) + kg.k(coeffs[1 << extra]) * (TOWER_SHIFT + kg.ii)
        if up(z) != x:
            raise ArithmeticError("first-block image did not descend")
        return z

    images = [extend_mumford(X, state.model.sourceJ, down) for X in images]
    columns = divide(geometric_action(state, images) + state.M * T, block.b - extra)
    ring = columns.base_ring()
    X = V.change_ring(ring).augment(identity_matrix(ring, 4).matrix_from_columns(missing))
    Y = state.M.change_ring(ring).augment(columns)
    result = combine(X, Y)
    assert result.change_ring(low.base_ring()) == low
    assert result.T * state.gram.change_ring(ring) * result == (kg.J4 * rho(state.H)).change_ring(
        ring
    )
    return result


def RecoverTorsionMatrix(state, block, last, level, seed, first_steps=None):
    low = divide(state.M * rho(block.adj), block.b)
    V = rho(block.X)
    Y = state.M
    assert low * V.change_ring(low.base_ring()) == Y.change_ring(low.base_ring())
    assert low.T * state.gram.change_ring(low.base_ring()) * low == (
        kg.J4 * rho(state.H)
    ).change_ring(low.base_ring())
    bits = level
    precision = TORSION_BITS - block.b
    if last and isinstance(bits, int) and bits <= precision:
        # A short final block already determines enough bits for the requested level.
        state.mu = low.change_ring(Zmod(1 << bits))
        return []
    extra = min(m.FIRST_EXTRA, max(0, block.b - 3)) if first_steps is not None else 0
    columns = find_columns(
        state.H,
        min(TORSION_BITS - 2, precision + extra),
        known=None if last and level == "4D" else V,
        seed=seed,
    )
    needed = max((col[-1] for col in columns), default=0)
    if needed > precision:
        low = _first_precision(state, block, first_steps, low, V, needed - precision)
        precision = needed
    programs = []
    for col in columns:
        a, b, prog, _ = one_column(state, low, precision, col)
        programs.append((col, prog))
        V = V.augment(a)
        Y = Y.augment(b)
    state.mu = combine(V, Y)
    assert state.mu.change_ring(low.base_ring()) == low
    assert state.mu.T * state.gram * state.mu == kg.J4 * rho(state.H)
    return programs
