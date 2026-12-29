"""Fixed-rank lattice operations for hamilton_square. Requires only Sage."""

from functools import lru_cache
from sage.all import ZZ, identity_matrix, matrix, vector, pari


def plain_matrix(M):
    if hasattr(M, "gram") and not hasattr(M, "nrows"):
        M = M.gram()
    return matrix(M.base_ring(), M.nrows(), M.ncols(), M.list())


def coords(q):
    a, b, c, d = q.coefficient_tuple()
    return a - d, b - c, 2 * c, 2 * d


def from_coords(B, rows):
    """Decode a 2 by 2 matrix stored as four lists of order coordinates."""
    i, j, k = B.gens()
    return matrix(
        B, 2, 2, [ZZ(a) + ZZ(b) * i + ZZ(c) * (i + j) / 2 + ZZ(d) * (1 + k) / 2 for a, b, c, d in rows]
    )


def _small_rows(gram, count):
    if count < 1:
        return
    U = gram.LLL_gram().change_ring(ZZ)
    G = U.T * gram * U
    bound = min(G.diagonal())
    form = pari(G)
    while True:
        V = form.qfminim(bound, 4 * count, 2)[2]
        if V.ncols() >= count:
            break
        bound *= 2
    # Keep the enumeration in PARI. The column index preserves the order
    # of ties, and we only materialize the vectors the caller consumes.
    rows = sorted((int(form.qfeval(x)), j) for j, x in enumerate(V))
    space = ZZ ** G.nrows()
    for value, j in rows[:count]:
        yield ZZ(value), U * space(V[j].python())


@lru_cache(maxsize=512)
def _gaussian_prime(p):
    a = ZZ(p)
    b = ZZ(pari(-1).Mod(a).sqrt().lift())
    while b * b > p:
        a, b = b, a % b
    c = (p - b * b).isqrt()
    if b * b + c * c != p:
        raise ArithmeticError("failed Gaussian norm")
    return b, c


def sum_of_two_squares(value):
    """Recognize primitive odd Gaussian norms using only bounded trial division."""
    n = ZZ(value)
    if n < 1 or n % 4 != 1:
        return None
    x, y = ZZ(1), ZZ(0)
    while n > 1:
        p = n.trial_division(2000)
        if p % 4 != 1 or (p == n and not p.is_pseudoprime()):
            return None
        a, b = _gaussian_prime(p)
        while not n % p:
            x, y = a * x - b * y, b * x + a * y
            n //= p
    if x * x + y * y != value:
        raise ArithmeticError("invalid Gaussian product")
    return abs(x), abs(y)


@lru_cache(maxsize=512)
def _standard_prime(p):
    return p % 4 == 3 and p.is_prime()


class RowLattice:
    def __init__(self, M):
        B = M.base_ring()
        i, j, k = B.gens()
        a, b = B.invariants()
        if a != -1 or not _standard_prime(ZZ(-b)):
            raise ValueError("expected (-1,-p) for a prime p congruent to 3 mod 4")
        if (
            M.dimensions() != (2, 2)
            or M != M.conjugate_transpose()
            or M[0, 0].reduced_trace() <= 0
            or M[0, 0] * M[1, 1] - M[0, 1].reduced_norm() != 1
            or any(z not in ZZ for q in M.list() for z in coords(q))
        ):
            raise ValueError("expected an integral positive principal Gram")
        self.M = M
        self._units = u = (B.one(), i, (i + j) / 2, (1 + k) / 2)
        self.trace_gram = matrix(
            ZZ, 8, 8, lambda r, s: (u[r % 4] * M[r // 4, s // 4] * u[s % 4].conjugate()).reduced_trace()
        )
        actions = []
        for q in u:
            R = matrix(ZZ, [coords(q * z) for z in u]).T
            actions.append(R.block_sum(R))
        self.action_matrices = tuple(actions)

    def square_frame(self):
        """Find U with U*M*U^+=I, or certify absence of an orthogonal unit pair."""
        M = self.M
        B = M.base_ring()
        unit = identity_matrix(B, 2)
        if M == unit:
            return unit
        G = self.trace_gram
        U = G.LLL_gram().change_ring(ZZ)
        R = U.T * G * U
        # Distinct unit rows are distinct modulo 3, so 3^8 suffices.
        vectors = pari(R).qfminim(2, 3**8, 2)[2].sage().columns()
        if len(vectors) < 2:
            return None

        def row(x):
            t = U * x
            return [sum(a * b for a, b in zip(t[s : s + 4], self._units)) for s in (0, 4)]

        first = row(vectors[0])
        for y in vectors[1:]:
            Z = matrix(B, [first, row(y)])
            if Z * M * Z.conjugate_transpose() == unit:
                return Z
        return None


class GlobalRowBlock:
    """Trace-zero self-adjoint parameters with entries in the inverse different."""

    def __init__(self, M):
        self.lattice = RowLattice(M)
        B = M.base_ring()
        k = B.gen(2)
        p = self.p = ZZ(-B.invariants()[1])
        params = [matrix(B, [[1, 0], [0, 0]]), matrix(B, [[0, 0], [0, 1]])]
        for u in self.lattice._units:
            z = (~k) * u
            params.append(matrix(B, [[0, z], [z.conjugate(), 0]]))

        def tr(H):
            return H[0, 0].reduced_trace() + H[1, 1].reduced_trace()

        all_ops = [M * P for P in params]
        kernel = matrix(ZZ, [[tr(H)] for H in all_ops]).T.right_kernel_matrix()
        F = [sum((v * H for v, H in zip(c, all_ops)), 0 * M) for c in kernel]
        self.basis = F
        self.gram = matrix(ZZ, 5, 5, lambda r, s: p * tr(F[r] * F[s]) / 2)
        if self.gram.det() != 2 * p**3:
            raise ArithmeticError("incorrect quinary determinant")

    def certificate(self, c):
        M = self.lattice.M
        k = M.base_ring().gen(2)
        A = sum((r * H for r, H in zip(c, self.basis)), 0 * M)
        d = ZZ(c * self.gram * c / 2)
        if A * M != M * A.conjugate_transpose() or self.p * A * A != d * identity_matrix(
            M.base_ring(), 2
        ):
            raise ArithmeticError("incorrect self-adjoint operator")
        columns = [
            [t for s in range(2) for t in coords(k * u * A[r, s])]
            for r in range(2)
            for u in self.lattice._units
        ]
        C = matrix(ZZ, columns).T
        G = self.lattice.trace_gram
        if C * C != -d * identity_matrix(ZZ, 8) or C.T * G * C != d * G:
            raise ArithmeticError("incorrect row operator")
        return C, d, A
