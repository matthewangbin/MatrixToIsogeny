"""Sections 4 and 5. A retained signed chain fixes one identification mu_B."""

from dataclasses import dataclass
from types import SimpleNamespace
from sage.all import ZZ, Zmod, identity_matrix, vector
from .backend import surface_blocks as blocks
from .backend.kgseg import D, E, I, P, Q, R, high, kg, mulbasis, rho, tower_info
from .backend.params import F
from .backend.recovery import RecoverTorsionMatrix, high_marking
from .backend.theta2 import evaluate_path, pathlength, prescribed
from .matrices import (
    Certificate,
    ConversionFailure,
    HamiltonKLPT2,
    action,
    check_certificate,
    check_level,
    integer,
    integral,
)


def _require(ok, detail):
    if not ok:
        raise ConversionFailure(detail)


def _same(a, b):
    # Distinct Sage parents can describe the same base-extended Jacobian.
    return a[0] == b[0] and a[1] == b[1]


@dataclass(frozen=True)
class Marking:
    H: object
    certificate: Certificate
    s: object
    B: object
    F_B: object
    steps: tuple
    lengths: tuple
    basis_data: object

    @property
    def curve(self):
        """The actual Rosenhain equation, or the two elliptic curves."""
        return self.B.J.curve() if self.steps else self.B

    def point(self, column):
        """Materialize coordinates in the public basis of B[s]."""
        c = vector(self.F_B.base_ring(), column)
        if len(c) != 4:
            raise ValueError("expected four coordinates")
        ambient = D if self.s <= D else 4 * D
        coeffs = (ambient // self.s) * vector(ZZ, [ZZ(x) for x in c])
        if not self.steps:
            return mulbasis((P, Q) if self.s <= D else tower_info()[0][2], coeffs)
        points, S = self.basis_data
        return kg.lincomb(points, S * coeffs.change_ring(S.base_ring()))

    def evaluate_aux(self, pair, *, field=None, embed=None):
        if (field is None) != (embed is None):
            raise ValueError("supply the extension and embedding together")
        if not self.steps:
            return tuple(pair)
        model = self.B if field is None else self.B.base_extend(field, embed)
        return model.evaluate(evaluate_path(self.steps, [pair], field, embed)[0])

    def check_signed_chain(self):
        """Re-evaluate X on four actual points, including the final isomorphism."""
        if not self.steps:
            _require(self.F_B == identity_matrix(Zmod(self.s), 4), "wrong product marking")
            return
        if self.s > D:
            basis, ambient = tower_info()[0][2], 4 * D
            field, embed = high.field(2), high.embed(2)
            model = self.B.base_extend(field, embed)
        else:
            basis, ambient, field, embed, model = (P, Q), D, None, None, self.B
        inputs = kg.input_basis(*[(ambient // self.s) * T for T in basis])
        images = evaluate_path(self.steps, inputs, field, embed)
        predicted = self.F_B * action(self.certificate.X, self.s)
        _require(len(images) == 4, "missing signed image")
        for j, (image, col) in enumerate(zip(images, predicted.columns()), 1):
            _require(_same(model.evaluate(image), self.point(col)), f"signed image {j} disagrees")


def _one_block(previous, block, last, bits, seed):
    if previous is None:
        domain, basis, H, mark = (E, E), kg.input_basis(P, Q), I, identity_matrix(R, 4)
        points = blocks.source(block.K, block.b)
    else:
        domain, basis, H, mark = previous.A, previous.bases, previous.H, previous.mu
        K = mark.change_ring(block.K.base_ring()) * block.K
        points = kg.multi(basis, [[ZZ(x) << (F - block.b) for x in c] for c in K.columns()])
    chain = tuple(prescribed(domain, points, block.b))
    _require(pathlength(chain) == block.b, "mismatched block length")
    codomain = blocks.cod(chain[-1])
    _require(not isinstance(codomain, tuple), "decomposable block boundary")
    state = blocks.geom_basis(codomain, evaluate_path(chain, basis))
    state.H, state.M = block.H, state.M * mark
    _require(
        state.M.T * state.gram * state.M == (1 << block.b) * kg.J4 * rho(H),
        "block pairing identity",
    )
    programs = RecoverTorsionMatrix(
        state, block, last, bits, seed, chain if previous is None else None
    )
    return state, chain, programs


def EvaluateBlocks(H, X, h, s=D, *, span=70, projection_seed=33):
    """Algorithm 3. Never infer geometric success from a matrix certificate."""
    s, H = check_level(s), integral(H)
    cert = check_certificate(H, X, h)
    X, h = cert.X, cert.h
    ring = Zmod(s)
    if H == I:
        if h or X != I:
            raise ValueError("the product convention uses the identity chain")
        return Marking(H, cert, s, (E, E), identity_matrix(ring, 4), (), (), None)
    _require(h >= 3, "a non-product chain must have length at least three")
    _require(rho(X).change_ring(blocks.F).rank() == 2, "nonfree kernel modulo two")
    plan = blocks.blocks(SimpleNamespace(H=H), X, h, int(integer(span)))
    lengths = tuple(block.b for block in plan)
    _require(sum(lengths) == h, "invalid partition")
    bits = "4D" if s > D else max(2, int(s.valuation(2)))
    state, path = None, []
    for j, block in enumerate(plan, 1):
        try:
            state, chain, programs = _one_block(
                state, block, j == len(plan), bits, int(integer(projection_seed))
            )
        except (
            ArithmeticError,
            ValueError,
            RuntimeError,
            AssertionError,
            blocks.AttemptFailed,
        ) as exc:
            raise ConversionFailure(f"block {j}/{len(plan)}: {type(exc).__name__} {exc}") from exc
        path.extend(chain)
    S = kg.symplectic_change(state.gram)
    if s > D:
        mu, basis = high_marking(state, programs, S)
        _require(S * mu.change_ring(R) == state.mu, "incompatible lift")
    else:
        low = Zmod(1 << bits)
        mu = S.change_ring(low).inverse() * state.mu.change_ring(low)
        basis = state.raw, S
    mu = mu.change_ring(ring)
    J = high.J4.change_ring(ring)
    _require(mu.T * J * mu == J * action(H, s), "marking pairing identity")
    _require(pathlength(path) == h, "incomplete signed chain")
    mu.set_immutable()
    result = Marking(H, cert, s, state.model, mu, tuple(path), lengths, basis)
    result.check_signed_chain()
    return result


def ModelFromBlocks(H, s=D, *, span=70, projection_seed=33, **search):
    """Algorithm 4. Reusable when several inputs use exactly the same marking."""
    s = check_level(s)
    cert = HamiltonKLPT2(H, **search)
    return EvaluateBlocks(H, cert.X, cert.h, s, span=span, projection_seed=projection_seed)
