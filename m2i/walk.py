"""Section 3 with explicit finite experimental budgets and Sage prime proofs.

This is the walk variant of Algorithm 2. The practical variant of Section 6
uses backend.hamilton_square.connect_square instead. Both require a marking.
"""

from itertools import combinations
from random import Random
from sage.all import ZZ, GF, Zmod, matrix, vector, pari, identity_matrix, QuaternionAlgebra
from .backend.hamilton_lattice import GlobalRowBlock, _gaussian_prime
from .backend.hamilton_square import make_cone, _short, _lift_kernel
from .backend.kgseg import I, kg, ker_to_mat, low_matrices, rho, star, p
from .backend.sqid2_prime import _inv_hermitian, _scale, coords
from .matrices import integer

P = ZZ(p)
LIPSCHITZ = QuaternionAlgebra(-1, -1)


def _planes(H):
    """Reduced row echelon representatives of the 15 isotropic planes."""
    F = GF(2)
    form = (kg.J4 * rho(H)).change_ring(F)
    reps = set()
    for a, b in combinations(list(F**4)[1:], 2):
        if a * form * b == 0:
            reps.add(tuple(matrix(F, [a, b]).echelon_form().list()))
    assert len(reps) == 15
    return [matrix(Zmod(2), 2, 4, [ZZ(x) for x in row]).T for row in sorted(reps)]


def _walk(H, rng, length):
    B, T, j = H, I, 0
    for _ in range(length):
        if rng.randrange(2):
            W, B, _ = ker_to_mat(rng.choice(_planes(B)), low_matrices, B)
            T, j = W * T, j + 1
    assert star(T) * B * T == (ZZ.one() << j) * H
    return B, T, j


def _short_vectors(G, limit, cutoff):
    """Test the minimum first. Enumerate one vector per sign with PARI."""
    v = _short(G)
    if v * G * v <= cutoff:
        return
    U = G.LLL_gram().change_ring(ZZ)
    Q = U.T * G * U
    result = pari(Q).qfminim(limit, None, 2)
    assert int(result[0]) == 2 * result[2].ncols()
    for column in result[2]:
        c = U * vector(ZZ, column.python())
        yield c * G * c, c


def _rotations(m, u, gamma, Z1):
    """Enumerate the paper's rotations using the integral Lipschitz basis."""
    axes = list(LIPSCHITZ.gens())
    (odd,) = [j for j in range(3) if u[j] % 2]
    axes.insert(0, axes.pop(odd))
    pure = LIPSCHITZ([0, *u])

    def col(a):
        return list((gamma * a * axes[0] - pure * a).coefficient_tuple())

    U = _lift_kernel(matrix(ZZ, [col(a) for a in (LIPSCHITZ.one(), *LIPSCHITZ.gens())]).T, m)
    assert abs(U.det()) == m * m
    for n, c in _short_vectors(U.T * U, m - 1, (m - 1) // (Z1 * Z1)):
        if 2 * n < m or n % 2 == 0:
            continue
        r = LIPSCHITZ(list(U * c))
        W = [vector(ZZ, (r * a * r.conjugate()).coefficient_tuple()[1:]) for a in axes]
        assert matrix(W) * matrix(W).T == n * n * identity_matrix(ZZ, 3)
        yield n, W


def _candidate(cone, n, W, gamma, b):
    """Exact positive interval and the odd congruence class of Section 3.3."""
    m, delta = cone.A, P * cone.d
    r = (gamma * n.inverse_mod(m)) % m
    if not r % 2:
        r -= m
    L = 6 * n**2
    Astar = (delta + r * r * n * n) // (4 * m)
    assert 4 * m * Astar == delta + r * r * n * n
    bound = max((3 * delta * n * n + m - 1) // m, m**3 * P.nbits() ** ZZ(b))
    h0 = int((bound - 1).nbits())
    Dstar = ZZ.one() << h0
    radius = (24 * m * Dstar - 36 * delta * n * n - 1).isqrt()
    offset = 6 * r * n * n
    lo = -((radius + offset) // (2 * m))
    hi = (radius - offset) // (2 * m)
    residue = (Dstar - Astar * L) * (r * n * n).inverse_mod(m) % m
    if not residue % 2:
        residue += m
    t = lo + (residue - lo) % (2 * m)
    while t <= hi:
        S0, rem = divmod(Dstar - Astar * L - r * n * n * t, m)
        F = 6 * S0 - t * t
        assert not rem and F > 0 and F % 4 == 1
        if F.is_prime(proof=True):
            x, y = _gaussian_prime(F)
            xi = ((r * W[0] - cone.h) / (2 * m)).change_ring(ZZ)
            v0 = t * W[0] + x * W[1] + y * W[2]
            S = S0 + 2 * (xi * v0) + L * (xi * xi)
            v = v0 + L * xi
            # The shared backend takes the x norm first. In the paper
            # this is S, whereas the norm on y is called L.
            return cone.recover(S, L, v, h0)
        t += 2 * m
    return None


def with_walk(H, *, cap, trials, seed=20261229, b=2, walk_length=1, Z1=8, Z2=8):
    """Finite budgets only. No asymptotic success bound is attached to them."""
    b, walk_length, Z1, Z2 = map(integer, (b, walk_length, Z1, Z2))
    if min(b, Z1, Z2) < 1 or walk_length < 0:
        raise ValueError("invalid walk parameters")
    rng = Random(int(integer(seed)))
    dmax = (11**5 * P**3 // 10**5).nth_root(5, truncate_mode=True)[0]
    cutoff = (P**3 - 1).nth_root(5, truncate_mode=True)[0] // Z2**2
    stats = dict(marks=0, rotations=0)
    for trial in range(1, trials + 1):
        B, T, j = _walk(H, rng, walk_length)
        lattice = GlobalRowBlock(_inv_hermitian(B))
        for norm, c in _short_vectors(lattice.gram, 2 * dmax, 2 * cutoff):
            d = norm // 2
            if d**5 < P**3 or d % 4 != 1 or not d.is_prime(proof=True):
                continue
            stats["marks"] += 1
            uv = sorted(_gaussian_prime(d), reverse=True)
            try:
                cone = make_cone(lattice, c, d, uv)
            except ArithmeticError as exc:
                if str(exc) == "shortest point was not isotropic":
                    continue
                raise
            m = cone.A
            if cone.ell != 1 or m % 4 != 3 or not (3 * m) ** 5 <= P**4 <= (4 * m) ** 5:
                continue
            if not m.is_prime(proof=True) or pow(-P * d, (m - 1) // 2, m) != 1:
                continue
            power_root = pow(-P * d, (m + 1) // 4, m)
            gamma = min(power_root, m - power_root)
            for n, W in _rotations(m, cone.h, gamma, Z1):
                stats["rotations"] += 1
                found = _candidate(cone, n, W, gamma, b)
                if found is None:
                    continue
                X, h0 = found
                X = _inv_hermitian(H) * star(T) * B * X
                h = h0 + j
                while h >= 2 and all(a % 2 == 0 for q in X.list() for a in coords(q)):
                    X, h = _scale(X, 1, 2), h - 2
                if h <= cap:
                    stats.update(trial=trial, h0=h0, j=j, divisions=(h0 + j - h) // 2)
                    return (X, h), stats
    return None, stats
