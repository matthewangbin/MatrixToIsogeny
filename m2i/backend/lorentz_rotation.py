"""Dyadic pairing with an integral null vector of LS - x^2 - y^2 - z^2.

The input functional is A L + B S + 2 u.v, with integral A,B,2u.
The returned tuple is (L,S,v,e), or None after a bounded search.  The
algorithm does not factor unrestricted large integers.  Run in Sage.
"""

from itertools import product, combinations
from math import gcd, isqrt
from functools import lru_cache
from sage.all import ZZ, QQ, matrix, pari


def _quat_mul(a, b):
    w, x, y, z = a
    r, s, t, u = b
    return (
        w * r - x * s - y * t - z * u,
        w * s + x * r + y * u - z * t,
        w * t - x * u + y * r + z * s,
        w * u + x * t - y * s + z * r,
    )


def _prime_root(x, p):
    x = ZZ(x % p)
    if x.jacobi(p) != 1:
        return None
    r = ZZ(pari(x).Mod(p).sqrt().lift())
    if (r * r - x) % p:
        raise ArithmeticError("invalid modular root")
    return r


@lru_cache(None)
def _small_pair(m, d):
    for j in range(isqrt(m // d) + 1):
        i = isqrt(m - d * j * j)
        if i * i + d * j * j == m:
            return i, j
    return None


def _binary_prime(value, d):
    if not value:
        return ZZ(0), ZZ(0)
    common, x, y = ZZ(1), ZZ(1), ZZ(0)
    for z in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73):
        if value % z:
            continue
        v = value.valuation(z)
        value //= ZZ(z) ** v
        common *= ZZ(z) ** (v // 2)
        if v % 2:
            small = _small_pair(z, d)
            if small is None:
                return None
            i, j = small
            x, y = x * i - d * y * j, x * j + y * i
    if value == 1:
        return common * x, common * y
    if (-d).jacobi(value) != 1 or not value.is_pseudoprime():
        return None
    r = _prime_root(-d, value)
    if r is None:
        return None
    a, b = value, min(r, value - r)
    while b * b > value:
        a, b = b, a % b
    t, rem = divmod(value - b * b, d)
    if rem or not t.is_square():
        return None
    v = t.isqrt()
    return common * (b * x - d * v * y), common * (b * y + v * x)


def _rotation_lifts(a, b, m):
    """Lift r*a=b*r using one invertible 2 by 2 minor and rank-four LLL."""
    C = []
    for j in range(4):
        e = tuple(int(i == j) for i in range(4))
        C.append(tuple(x - y for x, y in zip(_quat_mul(e, (0, *a)), _quat_mul((0, *b), e))))
    for i, j in combinations(range(4), 2):
        for r, t in combinations(range(4), 2):
            minor = ZZ(C[i][r] * C[j][t] - C[i][t] * C[j][r])
            if gcd(minor, m) != 1:
                continue
            inv = minor.inverse_mod(m)
            basis = []
            for k in range(4):
                v = [0] * 4
                if k in (i, j):
                    v[k] = m
                else:
                    v[k] = 1
                    v[i] = inv * (C[k][t] * C[j][r] - C[k][r] * C[j][t]) % m
                    v[j] = inv * (C[k][r] * C[i][t] - C[k][t] * C[i][r]) % m
                basis.append(v)
            reduced = matrix(ZZ, basis).LLL().rows()
            yield from reduced
            for c, d in combinations(reduced, 2):
                yield c + d
                yield c - d
            return


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def mul(n, a):
    return tuple(n * x for x in a)


def cross(u, v):
    x, y, z = u
    a, b, c = v
    return (y * c - z * b, z * a - x * c, x * b - y * a)


def length(a):
    return dot(a, a)


def translate(A, B, k, z):
    return A + dot(k, z) + B * length(z), B, add(k, mul(2 * B, z))


def restore(L, S, v, history):
    for z in reversed(history):
        if z is None:
            L, S = S, L
        else:
            S += 2 * dot(z, v) + L * length(z)
            v = add(v, mul(L, z))
    return L, S, v


def reduce_form(A, B, k):
    """Unimodular reductions. A tuple k denotes 2*u."""
    history = []
    while True:
        z = tuple(-((x + B) // (2 * B)) for x in k)
        if any(z):
            A, B, k = translate(A, B, k, z)
            history.append(z)
        if A >= B:
            return A, B, k, history
        A, B = B, A
        history.append(None)


@lru_cache(None)
def _offsets(radius):
    return tuple(sorted(product(range(-radius, radius + 1), repeat=3), key=length))


@lru_cache(None)
def _offset_norms(radius):
    """Cache only the public offsets and their squared lengths."""
    return tuple((z, length(z)) for z in _offsets(radius))


def _moduli(A, B, k, history, radius):
    D4 = 4 * A * B - length(k)
    if B % 2 and gcd(B, D4) == 1 and (B == 1 or B.is_pseudoprime()):
        yield A, B, k, history
    seen = set()
    rows = []
    # Use Python integers for the small scalar operations in this loop.
    x, y, w = map(int, k)
    for swapped in (False, True):
        a, b = (B, A) if swapped else (A, B)
        ai, bi = int(a), int(b)
        for z, norm in _offset_norms(radius):
            m = ai + x * z[0] + y * z[1] + w * z[2] + bi * norm
            if m % 2 == 0 or m in seen:
                continue
            seen.add(m)
            rows.append((m, b, z, swapped))
    rows.sort()
    for m, b, z, swapped in rows:
        m = ZZ(m)
        if gcd(m, D4) != 1 or (m != 1 and not m.is_pseudoprime()):
            continue
        yield b, m, add(k, mul(2 * b, z)), history + ([None] if swapped else []) + [z, None]


def _directions(k):
    parity = tuple(x % 2 for x in k)
    odd = sum(parity)
    if odd == 3:
        for z in (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23):
            yield (1, 1, z), (1, -1, 0)
        return
    pairs = [
        (1, 0),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 3),
        (1, 4),
        (2, 5),
        (3, 5),
        (1, 6),
        (4, 5),
        (1, 7),
        (3, 7),
        (1, 8),
        (3, 8),
        (5, 7),
        (3, 9),
        (1, 10),
        (3, 10),
        (5, 9),
        (7, 9),
        (1, 12),
        (5, 11),
        (7, 11),
    ]
    for a, b in pairs:
        if odd and (a % 2 + b % 2) != odd:
            continue
        if odd and a % 2 == 0:
            a, b = b, a
        ind = sorted(range(3), key=lambda j: -parity[j])
        w = [0, 0, 0]
        w[ind[0]] = a
        w[ind[1]] = b
        y = [0, 0, 0]
        y[ind[2]] = 1
        yield tuple(w), tuple(y)


def _rotation(a, rho, h):
    q = _quat_mul(_quat_mul(rho, (0, *a)), (rho[0], -rho[1], -rho[2], -rho[3]))
    if q[0] or any(v % h for v in q):
        raise ArithmeticError("nonintegral orthogonal rotation")
    return tuple(v // h for v in q[1:])


def _frames(B, k, directions=3):
    """Rows w,y,z of squared lengths n^2*(d,c,c*d), with k=r*w mod 2B."""
    count = 0
    normk = length(k)
    parity = any(x % 2 for x in k)
    for a, y in _directions(k):
        d = ZZ(length(a))
        if gcd(d, B) != 1:
            continue
        if B == 1:
            lam = ZZ(1)
            lifts = ((ZZ.one(), ZZ.zero(), ZZ.zero(), ZZ.zero()),)
        else:
            lam = _prime_root(d * normk, B)
            if lam is None:
                continue
            lam = lam * normk.inverse_mod(B) % B
            lifts = _rotation_lifts(a, mul(lam, k), B)
        seen = set()
        frames = []
        for q in lifts:
            g = ZZ(gcd(*q))
            rho = tuple(t // g for t in q)
            norm = length(rho)
            h = ZZ(1) << norm.valuation(2)
            n = norm // h
            if n in seen or gcd(n, B) != 1:
                continue
            r = (lam * n).inverse_mod(B) % B if B > 1 else ZZ(0)
            if r % 2 != parity:
                r -= B
            w = _rotation(a, rho, h)
            if any((r * t - u) % (2 * B) for t, u in zip(w, k)):
                continue
            ry = _rotation(y, rho, h)
            rz = _rotation(cross(a, y), rho, h)
            if (
                length(w) != d * n * n
                or length(ry) != length(y) * n * n
                or length(rz) != d * length(y) * n * n
                or dot(w, ry)
                or dot(w, rz)
                or dot(ry, rz)
            ):
                raise ArithmeticError("incorrect rotated frame")
            seen.add(n)
            frames.append((n, w, ry, rz, r, d, ZZ(length(y))))
        if frames:
            yield min(frames)
            count += 1
        if count >= directions:
            break


def _zigzag(start, lo, hi):
    if lo <= start <= hi:
        yield start
    j = 1
    while start - j >= lo or start + j <= hi:
        if start - j >= lo:
            yield start - j
        if start + j <= hi:
            yield start + j
        j += 1


def _shell(A, B, D4, frame, history, e, budget, stats, common):
    n, w, y, z, r, d, c = frame
    n2 = n * n
    T = ZZ.one() << e
    last = (4 * B * T) // (D4 * n2)
    if last < 1:
        return
    A1, rem = divmod(D4 + r * r * d * n2, 4 * B)
    if rem:
        raise ArithmeticError("nonintegral translated form")
    if B > 1:
        inv = (r * d * n2).inverse_mod(B)
    else:
        inv = ZZ(0)
    count = 0
    period = 2 * B * B
    for j in _zigzag((last + 1) // 2, 1, last):
        L = j * n2
        phase = (T - A1 * L) * inv % B
        centre = -(2 * B * phase + r * L + B * B) // period
        # Also check the adjacent residue. All positive candidates are in the
        # symmetric interval |2*B*t+r*L|^2 <= (4*B*T*j-D4*n^2*j^2)/d.
        width = ((4 * B * T * j - D4 * n2 * j * j) // d).isqrt()
        h0 = r * L + 2 * B * phase
        start = -((width + h0) // period)
        end = (width - h0) // period
        centre = min(end, max(start, centre))
        for h in _zigzag(centre, start, end):
            t = phase + h * B
            S, rem = divmod(T - A1 * L - r * d * n2 * t, B)
            if rem:
                raise ArithmeticError("incorrect linear congruence")
            f, rem = divmod(j * S - d * t * t, c)
            if f < 0:
                raise ArithmeticError("negative residual inside the exact interval")
            count += 1
            if count > budget:
                return
            stats["tested"] += 1
            if rem:
                continue
            pair = _binary_prime(f, d) if f else (ZZ(0), ZZ(0))
            if pair is None:
                continue
            stats["binary_hits"] += 1
            a, b = pair
            for i, h2 in ((a, b), (a, -b), (-a, b), (-a, -b)):
                v = add(mul(t, w), add(mul(i, y), mul(h2, z)))
                l, s, u = restore(L, S, v, history)
                if common is not None and gcd(l, s) > common:
                    continue
                yield l, s, u, e
        # Do not scan a geometric range without a separate iteration budget.
        if abs(2 * j - last) > 4 * budget + 4:
            return


def solve(
    A,
    B,
    u,
    emin,
    emax,
    *,
    doubled=False,
    stats=None,
    radius=7,
    moduli=6,
    directions=3,
    budget=384,
    common=1,
):
    """Return L,S,v,e with LS=v.v, A L+B S+2 u.v=2^e, or None.

    If doubled=True the third argument is already 2*u. By default the result
    has gcd(L,S)=1. common=None permits arbitrary common factors.
    """
    A, B = ZZ(A), ZZ(B)
    k = tuple(ZZ(x if doubled else 2 * QQ(x)) for x in u)
    if len(k) != 3 or A <= 0 or B <= 0 or 4 * A * B <= length(k):
        raise ValueError("need a positive functional on the forward cone")
    if stats is None:
        stats = {}
    stats.update(tested=0, binary_hits=0, frames=0, moduli=0)
    original = A, B, k
    g = ZZ(gcd(A, B, *k))
    if not g.is_power_of(2):
        return None
    shift = int(g.valuation(2))
    A, B, k = A // g, B // g, tuple(t // g for t in k)
    D4 = 4 * A * B - length(k)
    A, B, k, history = reduce_form(A, B, k)
    stats["reduced_B_bits"] = int(B.nbits())
    specs = []
    for a, b, K, hist in _moduli(A, B, k, history, radius):
        stats["moduli"] += 1
        for frame in _frames(b, K, directions):
            n, w, _, _, r, d, c = frame
            z = tuple((r * x - t) // (2 * b) for x, t in zip(w, K))
            bottom = (D4 * n * n + 4 * b - 1) // (4 * b)
            low = max(0, int(emin) - shift, int((bottom - 1).nbits()))
            if low + shift > emax:
                continue
            stats["frames"] += 1
            specs.append((low, a, b, frame, hist + [z]))
        if stats["moduli"] >= moduli:
            break
    specs.sort(key=lambda r: (r[0], r[3][5], r[3][0]))
    if not specs:
        return None
    for e in range(specs[0][0], int(emax) - shift + 1):
        for low, a, b, frame, hist in specs:
            if low > e:
                break
            for L, S, v, h in _shell(a, b, D4, frame, hist, e, budget, stats, common):
                eout = h + shift
                a0, b0, k0 = original
                if (
                    L < 0
                    or S < 0
                    or L * S != length(v)
                    or a0 * L + b0 * S + dot(k0, v) != (ZZ.one() << eout)
                ):
                    raise ArithmeticError("Lorentz witness failed exact verification")
                stats.update(chosen_d=int(frame[5]), B=str(b), n=str(frame[0]), shift=shift)
                return L, S, v, eout
    return None
