"""Single-axis variant in lorentz_rotation.md. All three prime filters use BPSW.

This is a finite search for prime d, prime B and prime quadratic residual.
The final integer identities do not rely on the correctness of primality tests.
"""

from math import gcd
from sage.all import ZZ
from .lorentz_rotation import (
    _rotation,
    _rotation_lifts,
    _prime_root,
    _binary_prime,
    _moduli,
    _zigzag,
    reduce_form,
    length,
    dot,
    mul,
    add,
    restore,
)


def _axis(B, k):
    lam = _prime_root(length(k), B)
    if lam is None:
        return
    axis = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    lam = lam.inverse_mod(B)
    candidates = []
    for rho in _rotation_lifts(axis[0], mul(lam, k), B):
        g = gcd(*rho)
        rho = tuple(t // g for t in rho)
        norm = ZZ(length(rho))
        if not norm % B:
            continue
        h = ZZ.one() << norm.valuation(2)
        candidates.append((norm // h, h, rho))
    if not candidates:
        return
    n, h, rho = min(candidates)
    w, y, z = (_rotation(x, rho, h) for x in axis)
    r = (lam * n).inverse_mod(B)
    odd = sum(int(t % 2) for t in k)
    if odd not in (0, 1):
        raise ArithmeticError("unexpected parity")
    if r % 2 != odd:
        r -= B
    shift2 = tuple((r * x - t) // B for x, t in zip(w, k))
    if add(k, mul(B, shift2)) != mul(r, w) or length(shift2) % 2:
        raise ArithmeticError("incorrect half shift")
    return n, r, w, y, z, shift2, 6 if odd else 3


def prime_cone(A, B, k, cap, stats, *, radius=6, moduli=6, budget=768):
    A, B, k = ZZ(A), ZZ(B), tuple(map(ZZ, k))
    original = A, B, k
    stats.update(tested=0, moduli=0)
    g = ZZ(gcd(A, B, *k))
    if not g.is_power_of(2):
        return None
    shift = int(g.valuation(2))
    A, B, k, history = reduce_form(A // g, B // g, tuple(t // g for t in k))
    D = 4 * A * B - length(k)
    for _, m, h, hist in _moduli(A, B, k, history, radius):
        if m <= 3 or (-D).jacobi(m) != 1:
            continue
        if stats["moduli"] >= moduli:
            break
        stats["moduli"] += 1
        data = _axis(m, h)
        if data is None:
            continue
        n, r, w, y, z, shift2, j = data
        L = j * n * n
        A1, rem = divmod(D + r * r * n * n, 4 * m)
        if rem:
            raise ArithmeticError("nonintegral coefficient")
        inv = (r * n * n).inverse_mod(m)
        low = max(2, int((D * L // (4 * m)).nbits()))
        for e in range(low, cap - shift + 1):
            T = ZZ.one() << e
            phase = (T - A1 * L) * inv % m
            width = (j * (4 * m * T - D * L)).isqrt()
            base = r * L + 2 * m * phase
            period = 2 * m * m
            lo, hi = -((width + base) // period), (width - base) // period
            mid = min(hi, max(lo, (-base + period // 2) // period))
            if lo > hi:
                continue
            for idx, u in enumerate(_zigzag(mid, lo, hi)):
                if idx >= 2 * budget:
                    break
                t = phase + m * u
                S, rem = divmod(T - A1 * L - r * n * n * t, m)
                f = j * S - t * t
                if rem or f < 0:
                    raise ArithmeticError("wrong prime-search interval")
                if f % 4 != 1 or f <= 1:
                    continue
                stats["tested"] += 1
                if not f.is_pseudoprime():
                    continue
                pair = _binary_prime(f, ZZ(1))
                if pair is None:
                    continue
                x1, x2 = pair
                if x1 * x1 + x2 * x2 != f:
                    raise ArithmeticError("incorrect Cornacchia residual")
                v = add(mul(t, w), add(mul(x1, y), mul(x2, z)))
                S1 = S + dot(v, shift2) + L * length(shift2) // 4
                v1 = tuple(t + L * u // 2 for t, u in zip(v, shift2))
                l, s, a = restore(L, S1, v1, hist)
                a0, b0, h0 = original
                if l * s != length(a) or a0 * l + b0 * s + dot(h0, a) != T * g:
                    raise ArithmeticError("prime branch cone identity")
                stats.update(B=str(m), n=str(n), j=int(j), f=str(f), shift=shift)
                return l, s, a, e + shift
    return None
