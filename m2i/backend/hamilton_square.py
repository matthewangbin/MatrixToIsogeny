"""Direct square-source matrix construction via an integral Hamilton lattice.

Use SageMath 10.8 with hamilton_lattice.py and lorentz_rotation.py.
The input includes the marked row Gram matrix G = H^(-1).
"""

from dataclasses import dataclass
from itertools import product
from time import perf_counter
from math import gcd

from sage.all import QQ, ZZ, identity_matrix, matrix, vector, pari
from .hamilton_lattice import (
    GlobalRowBlock,
    RowLattice,
    _small_rows,
    coords,
    plain_matrix,
    sum_of_two_squares,
)
from .lorentz_rotation import solve


def _right(a):
    """Columns encode b -> b*a in the Lipschitz basis 1,i,j,ij."""
    x, y, z, w = map(ZZ, a)
    return matrix(ZZ, [[x, -y, -z, -w], [y, x, w, -z], [z, -w, x, y], [w, z, -y, x]])


def _short(G):
    U = G.LLL_gram().change_ring(ZZ)
    R = U.T * G * U
    return U * pari(R).qfminim(None, 1, 2)[2].sage().column(0)


def _lift_kernel(F, q):
    """Column lattice of z such that F*z is divisible by q."""
    dual = pari((F % q).T.augment(q * identity_matrix(ZZ, F.ncols()))).mathnf().sage()
    return (q * dual.T.inverse()).change_ring(ZZ)


def _hamilton_factors(L, S, v):
    """Solve N(a)=L, N(b)=S, b.conjugate()*a=(0,v)."""
    L, S = ZZ(L), ZZ(S)
    v = vector(ZZ, v)
    if L < 0 or S < 0 or v * v != L * S:
        raise ValueError("not on the forward cone")
    if gcd(int(S), int(L), *map(int, v)) != 1:
        raise ValueError("expected a primitive point")
    if not L or not S:
        unit = vector(ZZ, [1, 0, 0, 0])
        return L * unit, S * unit
    if not S % 2:
        if not L % 2:
            raise ValueError("both cone diagonals even")
        b, a = _hamilton_factors(S, L, -v)
        return a, b
    R = _right([0, *v])
    K = _lift_kernel(R, S)
    if abs(K.det()) != S * S:
        raise ArithmeticError("Hamilton ideal index")
    b = K * _short(K.T * K)
    a = (R * b / S).change_ring(ZZ)
    if a * a != L or b * b != S or a * b or R * b != S * a:
        raise ArithmeticError("Hamilton norm identity")
    return a, b


def marks(block, limit=256, prime_only=False):
    """Yield small primitive Gaussian norms represented by the rank-five form."""
    seen = set()
    for norm, c in _small_rows(block.gram, limit):
        d = ZZ(norm // 2)
        if d in seen or d % 4 != 1 or d % block.p == 0:
            continue
        seen.add(d)
        if prime_only and not d.is_pseudoprime():
            continue
        uv = sum_of_two_squares(d)
        if uv is None or gcd(*map(int, uv)) != 1:
            continue
        yield c, d, tuple(map(ZZ, uv))


def _transverse_marks(block, prime_only):
    """In a thin lattice ordinary enumeration can see just one rational line."""
    G = block.gram
    U = G.LLL_gram().change_ring(ZZ)
    Q = U.T * G * U
    if Q[1, 1] < 1024 * Q[0, 0]:
        return
    base = []
    for tail in product((0, 1, -1), repeat=4):
        if tail > (0, 0, 0, 0):
            x = vector(ZZ, [0, *tail])
            base.append((ZZ(x * Q * x // 2), x))
    for constant, x in sorted(base, key=lambda t: t[0]):
        linear = (Q * x)[0]
        for j in range(160):
            for t in (j, -j - 1):
                d = ZZ(constant + t * linear + t * t * (Q[0, 0] // 2))
                if d % 4 != 1 or d % block.p == 0 or (prime_only and not d.is_pseudoprime()):
                    continue
                uv = sum_of_two_squares(d)
                if uv is not None:
                    yield U * x + t * U.column(0), d, uv


@dataclass
class HamiltonCone:
    block: object
    c: object
    mark: object
    d: object
    ell: object
    A: object
    B: object
    h: object
    rows: object
    J: object

    @property
    def discriminant4(self):
        return 4 * self.A * self.B - self.h * self.h

    def recover(self, L, S, v, e=None):
        """Recover an integral matrix. If e is supplied require multiplier 2^e."""
        if e is not None:
            if self.A * L + self.B * S + self.h * vector(ZZ, v) != (ZZ.one() << int(e)):
                raise ArithmeticError("input cone multiplier mismatch")
            while L % 2 == S % 2 == 0 and e > 0:
                if any(c % 2 for c in v):
                    raise ArithmeticError("impossible cone parity")
                L, S, v, e = L // 2, S // 2, tuple(c // 2 for c in v), e - 1
        a, b = _hamilton_factors(L, S, v)
        n = ZZ(self.A * L + self.B * S + self.h * vector(ZZ, v))
        if n <= 0 or (e is not None and n != ZZ.one() << int(e)):
            raise ArithmeticError("wrong cone multiplier")
        y = self.rows * vector(ZZ, [*a, *b])
        y2 = (self.J * y).change_ring(ZZ)
        lat = self.block.lattice
        M = lat.M
        B = M.base_ring()
        z = lat._units

        def row(c):
            return [sum((k * u for k, u in zip(c[j : j + 4], z)), B.zero()) for j in (0, 4)]

        X = matrix(B, [row(y), row(y2)])
        if X * M * X.conjugate_transpose() != n * identity_matrix(B, 2):
            raise ArithmeticError("row orthogonality or norm")
        g = M * X.conjugate_transpose()
        if g * g.conjugate_transpose() != n * M or any(
            t not in ZZ for q in g.list() for t in coords(q)
        ):
            raise ArithmeticError("incorrect original Gram certificate")
        return g, int(e if e is not None else n)


def _frame(G, Q, I, J):
    """Hamilton basis for a unimodular indefinite form, up to index 16."""
    U = G.LLL_gram().change_ring(ZZ)
    R = U.T * G * U
    x = U * pari(R).qfminim(None, 1, 2)[2].sage().column(0)
    if x * Q * x:
        raise ArithmeticError("shortest point was not isotropic")

    def orbit(a):
        return matrix(ZZ, [a, I * a, J * a, I * (J * a)]).T

    X = orbit(x)
    if X.T * Q * X or X.T * G * X != (x * G * x) * identity_matrix(ZZ, 4):
        raise ArithmeticError("isotropic line")
    half = sum(X.columns(), vector(ZZ, 8))
    ell = 2 if all(t % 2 == 0 for t in half) else 1
    H, T = (X.T * Q * U).T.hermite_form(transformation=True, include_zero_rows=False)
    target = vector(ZZ, [ell, 0, 0, 0])
    y = U * T.T * H.T.solve_right(target)
    y = y.change_ring(ZZ)
    # Subtract a dual point on the saturated line to make y null.
    dual = x if ell == 1 else (half / 2).change_ring(ZZ)
    y -= ZZ(y * Q * y / 2) * dual
    if y * Q * y or X.T * Q * y != target:
        raise ArithmeticError("dual point")
    # Reduce the imaginary cross terms while retaining both null lines.
    for z in X.columns()[1:]:
        r = QQ(z * G * y) / (x * G * x)
        y -= ZZ((r + QQ(1) / 2).floor()) * z
    Y = orbit(y)
    if X.T * Q * Y != ell * identity_matrix(ZZ, 4) or Y.T * Q * Y:
        raise ArithmeticError("cross pairing")
    A = ZZ(x * G * x / 2)
    B = ZZ(y * G * y / 2)
    h = vector(ZZ, (X.T * G * y)[1:])
    if x * G * y or X.T * G * Y != _right([0, *h]):
        raise ArithmeticError("Hamilton trace pairing")
    return ell, A, B, h, X.augment(Y)


def make_cone(block, c, d, uv):
    """Reduce a prime-to-p Gaussian mark to L*S=v.v, A*L+B*S+h.v=2^e."""
    p = block.p
    lat = block.lattice
    G = lat.trace_gram
    E, I, _, half = lat.action_matrices
    k = 2 * half - E
    C, val, _ = block.certificate(c)
    a, b = map(ZZ, uv)
    if d != val or a * a + b * b != d or gcd(int(a), int(b)) != 1:
        raise ValueError("invalid Gaussian normalization")
    U = -k * C
    J0 = (a * E - b * I) * C
    J = J0 / d
    if U * U != p * d * E or J0 * J0 != -(d * d) * E or J0 * I != -I * J0:
        raise ArithmeticError("operator identities")
    V = _lift_kernel(J0, d)
    if abs(V.det()) != d**2:
        raise ArithmeticError("lattice index")
    # Reduce in the original positive metric before computing a dual point.
    V = V * (V.T * G * V).LLL_gram().change_ring(ZZ)
    R = V.T * G * V
    Q = ((V.T * G * U * V) / (p * d)).change_ring(ZZ)
    if Q.det() != 1 or not Q.is_symmetric() or any(t % 2 for t in Q.diagonal()):
        raise ArithmeticError("split trace form is not even unimodular")
    V0 = V.inverse()
    I1 = (V0 * I * V).change_ring(ZZ)
    J1 = (V0 * J * V).change_ring(ZZ)
    ell, A, B, h, frame = _frame(R, Q, I1, J1)
    model = HamiltonCone(block, c, (a, b), d, ell, A, B, h, V * frame, J)
    if model.discriminant4 != ell**2 * p * d:
        raise ArithmeticError("inconsistent cone determinant")
    return model


def connect_square(M1, M2, *, seconds=2.65, limit=None, attempts=8, cap=None, prime_only=False):
    """Return ((g,e),stats), or (None,stats) on bounded-search exhaustion.

    M1 must be integrally isometric to I. The multiplier is strictly
    below p^(5/2). The optional time budget is checked between attempts.
    """
    t0 = perf_counter()
    M1, M2 = map(plain_matrix, (M1, M2))
    B = M2.base_ring()
    if M1.base_ring() != B or M1.dimensions() != (2, 2):
        raise ValueError("incompatible source and target")
    block = GlobalRowBlock(M2)
    p = block.p
    cap5 = int(((p**5).nbits() - 1) // 2)
    cap = cap5 if cap is None else min(cap5, int(cap))
    if cap < 0:
        raise ValueError("negative exponent limit")
    ident = identity_matrix(B, 2)
    U1 = ident if M1 == ident else RowLattice(M1).square_frame()
    if U1 is None:
        raise ValueError("source not isometric to I")
    U1 = plain_matrix(U1)
    if U1 * M1 * U1.conjugate_transpose() != ident:
        raise ValueError("invalid source Gram")
    st = dict(cap=cap, marks=0, tests=0)

    def finish(g, e):
        g = g * U1
        vals = [ZZ(a) for q in g.list() for a in coords(q)]
        v = int(min(a.valuation(2) for a in vals if a))
        if v:
            g = (QQ(1) / (ZZ.one() << v)) * g
            e -= 2 * v
        if (
            not 0 <= e <= cap
            or (ZZ.one() << (2 * e)) >= p**5
            or g * M1 * g.conjugate_transpose() != (ZZ.one() << e) * M2
            or any(t not in ZZ for q in g.list() for t in coords(q))
        ):
            raise ArithmeticError("invalid final certificate")
        st.update(central_twos=v, elapsed=perf_counter() - t0)
        return (g, int(e)), st

    U2 = block.lattice.square_frame()
    if U2 is not None:
        return finish(M2 * plain_matrix(U2).conjugate_transpose(), 0)

    def candidates():
        limits = [1024, 4096, 16384] if limit is None else [limit]
        seen = set()
        for count in limits:
            if seconds is not None and perf_counter() - t0 > seconds:
                return
            st["limit"] = count
            for c, d, uv in marks(block, count, prime_only):
                if d not in seen:
                    seen.add(d)
                    yield c, d, uv
                    if st["marks"] >= attempts:
                        return
            if count == 1024 and limit is None:
                for c, d, uv in _transverse_marks(block, prime_only):
                    if d not in seen:
                        st["transverse"] = True
                        seen.add(d)
                        yield c, d, uv
                        if st["marks"] >= attempts:
                            return

    for c, d, uv in candidates():
        if st["marks"] >= attempts or (seconds is not None and perf_counter() - t0 > seconds):
            break
        st["marks"] += 1
        H = make_cone(block, c, d, uv)
        detail = {}
        if prime_only:
            from .hamilton_prime import prime_cone

            sol = prime_cone(H.A, H.B, H.h, cap, detail)
        else:
            sol = solve(
                H.A,
                H.B,
                H.h,
                0,
                cap,
                doubled=True,
                stats=detail,
                moduli=3,
                directions=2,
                radius=5,
                common=None,
            )
        st.update(rotation=detail, tests=st["tests"] + detail["tested"])
        if sol is None:
            continue
        L, S, v, e = sol
        st.update(
            c=list(map(str, c)),
            d=str(d),
            uv=list(map(str, uv)),
            ell=int(H.ell),
            A=str(H.A),
            B=str(H.B),
            h=list(map(str, H.h)),
            L=str(L),
            S=str(S),
            v=list(map(str, v)),
            cone_e=int(e),
        )
        return finish(*H.recover(*sol))
    st.update(elapsed=perf_counter() - t0)
    return None, st
