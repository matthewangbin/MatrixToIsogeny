"""Prime-degree quotients of E_0^2 and compatible dyadic maps (SageMath).

Column convention: U^* H U = N I. The row Gram used by qt-KLPT^2 is G=H^-1.
Only exact algebraic representations are returned. Geometric models and the
action of the chosen order on actual points require a separate realization.
"""

from dataclasses import dataclass
from itertools import combinations
from math import isqrt
from random import SystemRandom

from sage.all import GF, QQ, ZZ, QuaternionAlgebra, identity_matrix, matrix, vector


def star(A):
    return matrix(A.base_ring(), A.ncols(), A.nrows(), lambda i, j: A[j, i].conjugate())


def coords(q):
    a, b, c, d = q.coefficient_tuple()
    return tuple(ZZ(x) for x in (a - d, b - c, 2 * c, 2 * d))


def _integral(*mats):
    for A in mats:
        for q in A.list():
            coords(q)


def _inv_hermitian(A):
    if A != star(A) or A[0, 0] * A[1, 1] - A[0, 1].reduced_norm() != 1:
        raise ArithmeticError("expected a principal Hermitian form")
    return matrix(A.base_ring(), [[A[1, 1], -A[0, 1]], [-A[1, 0], A[0, 0]]])


def _scale(A, n, d=1):
    return A.base_ring()(QQ(n) / d) * A


@dataclass
class Quotient:
    N: int
    K: object  # 4 by 2 matrix, columns span the kernel
    U: object  # map from the square into the marked target
    H: object  # polarization matrix of that target
    G: object  # row Gram matrix


class PrimeSquare:
    """A common abstract order action on both elliptic factors."""

    def __init__(self, p, N):
        p, N = ZZ(p), ZZ(N)
        if p <= 3 or p % 4 != 3 or not p.is_prime(proof=True):
            raise ValueError("p must be prime, >3, and 3 modulo 4")
        if N == p or not N.is_prime(proof=True):
            raise ValueError("N must be prime and different from p")
        self.p, self.N = int(p), int(N)
        self.count = (self.N + 1) * (self.N**2 + 1)
        self.B = B = QuaternionAlgebra(-1, -p)
        i, j, k = B.gens()
        self.basis = (B.one(), i, (i + j) / 2, (1 + k) / 2)
        self.I = identity_matrix(B, 2)
        self.F = F = GF(N)
        I = identity_matrix(F, 2)
        J = matrix(F, [[0, -1], [1, 0]])
        self.pair = J.block_sum(J)
        if N == 2:
            # Work with the half-integral order basis before reducing mod 2.
            A = matrix(F, [[1, 1], [0, 1]])
            C = matrix(F, [[0, (p + 1) // 4], [1, 0]])
        else:
            A = J
            # Deterministic choice of splitting for reproducible kernel indices.
            s = F(0)
            while not (-p - s * s).is_square():
                s += F(1)
            root = (-p - s * s).sqrt()
            t = F(min(ZZ(root), ZZ(-root)))
            C = (A + matrix(F, [[s, t], [t, -s]])) / F(2)
        images = (I, A, C, I + A * C)
        self.action = matrix(F, [X.list() for X in images])
        self.section = self.action.inverse()
        for x, X in zip(self.basis, images):
            for y, Y in zip(self.basis, images):
                if self.rho(x * y) != X * Y:
                    raise ArithmeticError("inconsistent order action")

    def rho(self, q):
        return matrix(self.F, 2, 2, list(vector(self.F, coords(q)) * self.action))

    def lift(self, C):
        v = vector(self.F, C.list()) * self.section
        h = self.N // 2
        return sum((((ZZ(c) + h) % self.N) - h) * x for c, x in zip(v, self.basis))

    def blocks(self, A):
        return (
            self.rho(A[0, 0])
            .augment(self.rho(A[0, 1]))
            .stack(self.rho(A[1, 0]).augment(self.rho(A[1, 1])))
        )

    def plane(self, index):
        """Unrank all Lagrangians exactly once, including both-axis kernels."""
        n, F = self.N, self.F
        index = int(ZZ(index))
        if not 0 <= index < self.count:
            raise ValueError("plane index out of range")
        if index < n * (n * n - 1):
            code, param = divmod(index, n)
            x, y = map(F, divmod(code + 1, n))
            if x:
                z, w = F(param), (y * param - 1) / x
            else:
                z, w = 1 / y, F(param)
            return identity_matrix(F, 2).stack(matrix(F, [[x, z], [y, w]]))

        def line(k):
            return [1, k] if k < n else [0, 1]

        r, s = divmod(index - n * (n * n - 1), n + 1)
        return matrix(F, [line(r) + [0, 0], [0, 0] + line(s)]).transpose()

    def _kill(self, K):
        """Return U, N U^-1 for any two-plane. Isotropy is checked separately."""
        F, B, n = self.F, self.B, self.N
        P, Q = K[:2, :], K[2:, :]
        h = matrix(F, 2, 2)
        if P.rank() == 0:
            h = identity_matrix(F, 2)
        elif P.rank() == 1:
            # Choose h so P+hQ is invertible, including nonstandard polarizations.
            idx = 0 if P.column(0) else 1
            u, v = P.column(idx), Q.column(idx)
            w = Q * P.right_kernel().basis()[0]
            z = vector(F, [0, 1] if u[0] else [1, 0])
            if matrix(F, [w, v]).det():
                functional = matrix(F, [w, v]).solve_right(vector(F, [1, 0]))
            else:
                functional = vector(F, [1 / w[0], 0] if w[0] else [0, 1 / w[1]])
            h = z.column() * functional.row()
        a = self.lift(h)
        t = self.lift(Q * (P + h * Q).inverse())
        U = matrix(B, [[n, n * a], [-t, 1 - t * a]])
        adj = matrix(B, [[1 - a * t, -n * a], [t, n]])
        if adj * U != n * self.I:
            raise ArithmeticError("incorrect basis lift")
        return U, adj

    def quotient(self, K):
        K = matrix(self.F, K)
        if K.dimensions() != (4, 2) or K.rank() != 2 or K.T * self.pair * K != 0:
            raise ValueError("expected two independent isotropic columns")
        U, _ = self._kill(K)
        G = _scale(U * star(U), 1, self.N)
        H = _inv_hermitian(G)
        _integral(U, H, G)
        if star(U) * H * U != self.N * self.I or self.blocks(U) * K != 0:
            raise ArithmeticError("quotient verification failed")
        return Quotient(self.N, K, U, H, G)

    def sample(self, rng=None):
        """Uniform over kernels. Supplying a seeded rng is for experiments."""
        rng = SystemRandom() if rng is None else rng
        return self.quotient(self.plane(rng.randrange(self.count)))


def _sum_two(r):
    """Cornacchia with a probable-prime filter and exact final verification."""
    if r == 1:
        return 0, 1
    if r <= 0 or r % 4 != 1 or not ZZ(r).is_pseudoprime():
        return None
    for base in range(2, 130):
        t = pow(base, int((r - 1) // 4), int(r))
        if (t * t + 1) % r == 0:
            x, y = r, min(t, r - t)
            while y * y > r:
                x, y = y, x % y
            z = isqrt(r - y * y)
            if y * y + z * z == r:
                return y, z
            break
    return None
