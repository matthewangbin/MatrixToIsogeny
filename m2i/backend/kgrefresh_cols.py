"""Small elliptic columns used to refresh a private PPAS marking.

For a 2-by-2 quaternion Hermitian Gram H in kgseg's integral basis, each
(v,n,a,b,t) satisfies v^* H v = n, n odd and n+a^2+b^2 = 2^t.  The images
of the returned columns and the input columns 'known' span all mod 2.
This module does the lattice search only.  It never infers a geometric
torsion action from a matrix.  A failed bounded search is inconclusive.
"""

from itertools import product
from math import isqrt
from functools import lru_cache
from random import Random

from sage.all import ZZ, matrix
from .kgseg import F, O, ctx2, rho, star, coords


class ColumnSearchExhausted(ArithmeticError):
    """A bounded search found no spanning columns for this attempt."""


def _gram(H, reuse=None):
    if H.dimensions() != (2, 2) or H != star(H):
        raise ValueError("H must be a 2-by-2 Hermitian polarization")
    a, d = ZZ(H[0, 0]), ZZ(H[1, 1])
    if a <= 0 or a * d - H[0, 1].reduced_norm() != 1:
        raise ValueError("expected a positive principal polarization")
    for x in H.list():
        coords(x)
    e = ctx2.basis
    G = matrix(
        ZZ, 8, 8, lambda i, j: (e[i % 4].conjugate() * H[i // 4, j // 4] * e[j % 4]).reduced_trace()
    )
    L = G.LLL_gram(flag=1)
    if abs(L.det()) != 1:
        raise ArithmeticError("LLL changed the integral lattice")
    if reuse is not None:
        reuse.gram_reduction = (G, L)
    return L, L.T * G * L


def _column(x):
    return matrix(O, 2, 1, [sum(x[4 * i + j] * b for j, b in enumerate(ctx2.basis)) for i in range(2)])


def rho_col(v):
    """4-by-2 action in the actual basis of E0[D], not the abstract one."""
    return rho(v.augment(matrix(O, 2, 1))).matrix_from_columns([0, 2])


def _bits(column):
    return sum((int(c) & 1) << i for i, c in enumerate(column))


@lru_cache(maxsize=1)
def _basis_mod2():
    # The eight vectors in O^2 are public, independent of the key.
    return tuple(
        tuple(_bits(v) for v in rho_col(_column([int(i == j) for j in range(8)])).columns())
        for i in range(8)
    )


def _parity(x):
    a, b = 0, 0
    for u, (v, w) in zip(x, _basis_mod2()):
        if int(u) & 1:
            a, b = a ^ v, b ^ w
    return a, b


def _span(S, U):
    for a in U:
        if a not in S:
            S = S.union(x ^ a for x in S)
    return S


def _prime_squares(p):
    """Cornacchia for a positive prime 1 mod 4. Check its output exactly."""
    for b in range(2, 257):
        t = pow(b, (p - 1) // 4, p)
        if t * t % p == p - 1:
            break
    else:
        return None
    r, s = p, min(t, p - t)
    while s * s > p:
        r, s = s, r % s
        if not s:
            return None
    t = isqrt(p - s * s)
    return (s, t) if s * s + t * t == p else None


def _squares(q):
    """Only try small factors plus one probable prime. No full factorization."""
    if q <= 0 or q % 4 != 1:
        return None
    a, b = 1, 0
    for ell in (3, 7, 11, 19, 23, 31, 43, 47, 5, 13, 17, 29, 37, 41, 53, 61, 73, 89, 97):
        while q % (ell * ell) == 0:
            q //= ell * ell
            a, b = ell * a, ell * b
        if q % ell == 0:
            if ell % 4 == 3:
                return None
            q //= ell
            x, y = _prime_squares(ell)
            a, b = a * x - b * y, a * y + b * x
    if q > 1:
        if not ZZ(q).is_pseudoprime():
            return None
        pair = _prime_squares(q)
        if pair is None:
            return None
        x, y = pair
        a, b = a * x - b * y, a * y + b * x
    return abs(a), abs(b)


def _samples(diag, rng, attempts):
    """Try unit vectors, then small combinations. Vary the cheap half more."""
    for i in range(8):
        yield [int(j == i) for j in range(8)]
    indices = sorted(range(8), key=diag.__getitem__)
    thin = diag[indices[4]] > 8 * diag[indices[3]]
    if thin:
        # Near E0^2 only a few large coordinates fit below the cutoff.
        # Enumerate them up to sign. Varying the light coordinates changes
        # n modulo small primes with little effect on its size.
        heavy = [x for x in product((-1, 0, 1), repeat=4) if next((b for b in x if b), 0) == 1]
        rng.shuffle(heavy)
        heavy.sort(key=lambda x: sum(c * c for c in x))
    for i in range(attempts):
        if thin and i % 8 != 7:
            x = heavy[(i - i // 8) % len(heavy)]
            r = 1 << min(8, 1 + i // 400)
            u = [0] * 8
            for j in range(4):
                u[indices[j]] = rng.randint(-r, r)
                u[indices[4 + j]] = x[j]
            yield u
        else:
            r = 1 if i % 5 < 4 else 2
            yield [rng.randint(-r, r) for _ in range(8)]


def find_columns(H, bits, known=None, seed=33, *, attempts=12000, min_bits=3, reuse=None, stats=None):
    """Return a list of (v,n,a,b,t) covering the missing mod-2 directions.

    Pass known=rho(W) if the action on those columns is already available
    at the requested full output precision, or omit it for two fresh columns.
    bits bounds the *input* precision needed, t <= bits. Set min_bits=bits
    for a fixed exponent. Pass an empty dict as stats to collect counts.
    Exhaustion raises ColumnSearchExhausted, never a partial result.
    """
    bits, min_bits = int(bits), int(min_bits)
    if not 2 <= min_bits <= bits or attempts < 1:
        raise ValueError("invalid precision or search budget")
    if known is None:
        known = matrix(F, 4, 0)
    if known.nrows() != 4:
        raise ValueError("known must be a four-row torsion action matrix")
    have = _span({0}, [_bits(c) for c in known.columns()])
    if stats is None:
        stats = {}
    stats.update(tested=0, residuals=0, initial_rank=len(have).bit_length() - 1)
    if len(have) == 16:
        return []
    L, G = _gram(H, reuse)
    diag = [int(x // 2) for x in G.diagonal()]
    cross = [[int(G[i, j]) for j in range(i)] for i in range(8)]
    stats["basis_bits"] = [x.bit_length() for x in diag]
    # Precompute the 256 possible parity patterns. Each accepted column
    # spans a symplectic plane because n is odd.
    blocks = [_parity(x) for x in L.columns()]
    data = [(0, 0)]
    for a, b in blocks:
        data += [(x ^ a, y ^ b) for x, y in data]
    table = [_span(have, pair) for pair in data]
    limit = 1 << bits
    witnesses = {}
    backup = None

    def checked(items):
        covered = have
        out = []
        for u, n, a, b, t in items:
            v = _column(L * matrix(ZZ, 8, 1, u).column(0))
            if (
                (star(v) * H * v)[0, 0] != n
                or n % 2 != 1
                or n + a * a + b * b != 1 << t
                or not min_bits <= t <= bits
            ):
                raise ArithmeticError("incorrect elliptic column certificate")
            covered = _span(covered, [_bits(c) for c in rho_col(v).columns()])
            out.append((v, ZZ(n), ZZ(a), ZZ(b), t))
        if len(covered) != 16:
            raise ArithmeticError("returned columns do not span mod 2")
        return out

    for u in _samples(diag, Random(seed), attempts):
        # Once a pair spans, spend only a short prefix seeking one column.
        if backup is not None and stats["tested"] >= 1024:
            return checked(backup)
        stats["tested"] += 1
        key = sum((x & 1) << i for i, x in enumerate(u))
        span = table[key]
        if span == have or (backup is not None and len(span) != 16):
            continue
        tag = frozenset(span)
        if tag in witnesses:
            continue
        n = sum(
            x * (diag[i] * x + sum(y * z for y, z in zip(cross[i], u))) for i, x in enumerate(u) if x
        )
        if n >= limit or n % 4 != 3:
            continue
        for t in range(max(n.bit_length(), min_bits), bits + 1):
            stats["residuals"] += 1
            ab = _squares((1 << t) - n)
            if ab is not None:
                break
        else:
            continue
        item = (u, n, *ab, t)
        if len(span) == 16:
            return checked([item])
        for prev, first in witnesses.items():
            if len(_span(prev, span)) == 16:
                if len(have) < 4:
                    return checked([first, item])
                # Prefer one new column if the input already has rank >= 2.
                backup = [first, item]
                break
        witnesses[tag] = item
    if backup is not None:
        return checked(backup)
    raise ColumnSearchExhausted(
        "column search exhausted at %d bits after %d candidates" % (bits, stats["tested"])
    )
