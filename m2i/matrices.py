"""The input and output conventions of Sections 2, 3 and 5."""

from dataclasses import dataclass, field
from operator import index
from random import Random
from sage.all import ZZ, Zmod, matrix
from .backend.kgseg import D, I, O, ctx2, rho, tower_info
from .backend import surface_blocks as blocks
from .backend.sqid2_prime import _integral, _inv_hermitian, _scale, coords, star

CAP = blocks.CAP


class ConversionFailure(ArithmeticError):
    """A valid request for which the bounded computation returned bottom."""


def integer(value):
    if isinstance(value, bool):
        raise TypeError("expected an exact integer")
    return ZZ(index(value))


def check_level(s):
    s = integer(s)
    if s < 1 or (4 * D) % s:
        raise ValueError("give the order s, a positive divisor of 4D")
    return s


def integral(M):
    A = matrix(O, M)
    if A.dimensions() != (2, 2):
        raise ValueError("expected a 2 by 2 matrix")
    _integral(A)
    A.set_immutable()
    return A


def decode(rows):
    """Decode a 2 x 2 x 4 JSON array in the integral basis, not the rational basis."""

    def require(xs, n):
        if not isinstance(xs, (tuple, list)) or len(xs) != n:
            raise ValueError("expected two rows of two integral four-tuples")
        return xs

    return integral(
        [
            [
                sum((integer(c) * w for c, w in zip(require(v, 4), ctx2.basis)), O.zero())
                for v in require(row, 2)
            ]
            for row in require(rows, 2)
        ]
    )


def encode(M):
    A = integral(M)
    return [[[int(c) for c in coords(A[i, j])] for j in range(2)] for i in range(2)]


def recover_parameters(M):
    """For Y = MM*, compute N = sqrt(det Y) and H_B = adj(Y)/N."""
    M = integral(M)
    Y = M * star(M)
    u, v = (ZZ(Y[i, i].coefficient_tuple()[0]) for i in range(2))
    b = Y[0, 1]
    det = ZZ(u * v - b.reduced_norm())
    if det <= 0 or not det.is_square():
        raise ValueError("the Hermitian determinant must be a positive square")
    N = det.isqrt()
    H = integral(_scale(matrix(O, [[v, -b], [-b.conjugate(), u]]), 1, N))
    if v <= 0 or _inv_hermitian(H) * H != I or star(M) * H * M != N * I:
        raise ValueError("invalid input polarization")
    return N, H


def action(A, s):
    """Order action in the interleaved basis (R1,0),(0,R1),(R2,0),(0,R2)."""
    s = check_level(s)
    return (rho if s <= D else tower_info()[1])(A).change_ring(Zmod(s))


def sample_matrix(seed):
    """Draw a test input independently of the auxiliary search."""
    return integral(
        blocks.parameter_context(blocks.PRIMES["large"]).sample(Random(index(seed))).U
    )


@dataclass(frozen=True)
class Certificate:
    X: object
    h: int
    stats: dict = field(default_factory=dict, compare=False, repr=False)

    def as_dict(self):
        return dict(X=encode(self.X), h=int(self.h))


def check_certificate(H, X, h, *, cap=CAP):
    """Algebraic check only. A nonfree kernel can still pass this check."""
    H, X = integral(H), integral(X)
    h = int(integer(h))
    if not 0 <= h <= integer(cap) <= CAP:
        raise ValueError("invalid exponent or cap")
    if star(X) * H * X != (ZZ.one() << h) * I:
        raise ValueError("X* H X does not equal 2^h I")
    return Certificate(X, h)


def HamiltonKLPT2(H, *, method="direct", cap=CAP, budget=12, **walk):
    """Algorithm 2 (walk), or its bounded direct alternative from Section 6."""
    H = integral(H)
    G = _inv_hermitian(H)
    if H[0, 0].coefficient_tuple()[0] <= 0:
        raise ValueError("a positive principal Hermitian form is required")
    cap, budget = int(integer(cap)), int(integer(budget))
    if method not in ("direct", "walk") or not 0 <= cap <= CAP or budget < 1:
        raise ValueError("invalid method, cap or budget")
    if method == "direct" and walk:
        raise TypeError("walk options require method='walk'")
    if H == I:
        return check_certificate(H, I, 0, cap=cap)
    if method == "walk":
        from .walk import with_walk

        ans, stats = with_walk(H, cap=cap, trials=budget, **walk)
    else:
        ans, stats = blocks.connect_square(I, G, seconds=None, attempts=budget, cap=cap)
    if ans is None:
        raise ConversionFailure(f"{method} search exhausted its budget")
    cert = check_certificate(H, *ans, cap=cap)
    return Certificate(cert.X, cert.h, stats)
