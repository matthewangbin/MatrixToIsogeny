"""Prepare the prime-degree sampler and factor the path used by EvaluateBlocks."""

from functools import lru_cache
from math import isqrt
from types import SimpleNamespace
from sage.all import ZZ, Zmod
from .kgseg import (
    p,
    I,
    F,
    kg,
    PrimeSquare,
    star,
    source,
    cod,
    low_matrices,
    kernel,
    ker_to_mat,
    rho,
    pairing_matrix,
)
from .kgrefresh import geom_basis
from .params import F as TORSION_BITS, COFACTOR
from .hamilton_square import connect_square
from .sqid2_prime import _integral, _scale, _inv_hermitian

CAP = int(((p**5).nbits() - 1) // 2)
BLOCK_SPAN = 70
# Only the first block has a split domain with public, compatible lifts.
FIRST_EXTRA = 4 if COFACTOR >= 32 else 3
PRIMES = {"large": ZZ(isqrt(int(p) ** 3)).next_prime(), "near": p.next_prime()}
assert PRIMES["large"] ** 2 > p**3


class AttemptFailed(Exception):
    """The conversion cannot continue with these data."""


@lru_cache(maxsize=4)
def parameter_context(N):
    # Only the public order and fixed prime norm. No sampled kernel here.
    return PrimeSquare(p, N)


def cuts(h, span=BLOCK_SPAN):
    if not 3 <= span <= TORSION_BITS - 3:
        raise ValueError("blocks must leave at least three bits for the projection")
    if h < 3:
        raise AttemptFailed("degenerate short path")
    r = (h + span - 1) // span
    a, b = divmod(h, r)
    return [a + int(i < b) for i in range(r)]


def blocks(q, X, h, span=BLOCK_SPAN):
    """Factor only the private X, stopping at the prescribed polarization."""
    if rho(X).change_ring(F).rank() != 2:
        raise AttemptFailed("dyadic matrix has nonfree kernel")
    residual, prod, G = X, I, I
    n = h
    out = []
    for b in cuts(h, span):
        S = Zmod(1 << b)
        K = kernel(rho(residual).change_ring(S))
        assert not K.T * (kg.J4 * rho(G)).change_ring(S) * K
        assert K.change_ring(F).rank() == 2
        if n == b:
            W, H = residual, q.H
            adj = _inv_hermitian(G) * star(W) * H
        else:
            W, H, adj = ker_to_mat(K, low_matrices, G)
        _integral(W, H, adj)
        assert G * adj == star(W) * H and adj * W == W * adj == (1 << b) * I
        assert not rho(W).change_ring(S) * K
        residual = _scale(residual * adj, 1, 1 << b)
        n -= b
        _integral(residual)
        prod = W * prod
        assert residual * prod == X and star(residual) * q.H * residual == (ZZ(1) << n) * H
        out.append(SimpleNamespace(X=W, H=H, adj=adj, b=b, K=K))
        G = H
    assert prod == X and residual == I and n == 0 and G == q.H
    return out
