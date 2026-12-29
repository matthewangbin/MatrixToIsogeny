"""Two-dimensional level-two theta quotients for the research implementation."""

from itertools import combinations
from functools import lru_cache
from sage.all import (
    diagonal_matrix,
    matrix,
    vector,
    identity_matrix,
    PolynomialRing,
    HyperellipticCurve,
)
from .kg_base import k, ii, fe
from .params import TOWER_SHIFT
from .kgrefresh_theta import kumJ, equal
from .kg_half import sqrt_fp2
from .kg_glue import extend_mumford
from .kumlift import lift, lift_relative


class Unsupported(ArithmeticError):
    """A split or exceptional chart. Do not silently switch to a different kernel."""


def had(X):
    a, b, c, d = X
    r, s, t, u = a + b, a - b, c + d, c - d
    return [r + t, s + u, r - t, s - u]


def hs(X):
    return had([v * v for v in X])


def dot(a, b):
    return (a & b & 3).bit_count() & 1


def odd(i):
    return dot(i, i >> 2)


def pair(i, j):
    return odd(i ^ j) ^ odd(i) ^ odd(j)


def node(y, i):
    return [(-y[j ^ (i & 3)] if dot(i >> 2, j) else y[j ^ (i & 3)]) for j in range(4)]


trope = sorted(i ^ 5 for i in range(16) if odd(i))
planes = sorted(
    set(tuple(sorted((a, b, a ^ b))) for a, b in combinations(range(1, 16), 2) if not pair(a, b))
)
assert trope[0] == 0 and len(trope) == 6 and len(planes) == 15


def frame(N, ix):
    V = matrix(k, [N[j] for j in ix[:4]]).T
    if not V.is_invertible():
        return None
    c = V.inverse() * vector(k, N[ix[4]])
    if not all(c):
        return None
    return V * diagonal_matrix(k, list(c))


def frame_index(N):
    if frame(N, (0, 1, 2, 4, 6)) is not None:
        return (0, 1, 2, 4, 6)
    for ix in combinations(range(16), 5):
        if frame(N, ix) is not None:
            return ix
    raise Unsupported("no projective frame")


def nodes(f, roots):
    # Ordered Weierstrass differences. The node with label zero is infinity.
    B = {0: [k.zero(), k.zero(), k.zero(), k.one()]}
    for j, r in zip(trope[1:], roots):
        B[j] = [k.zero(), k.one(), r, f[5] * r * r]
    for i, j in combinations(trope[1:], 2):
        a, b = B[i][2], B[j][2]
        s, t = a + b, a * b
        w = (
            2 * f[0] + s * f[1] + 2 * t * f[2] + s * t * f[3] + 2 * t * t * f[4] + s * t * t * f[5]
        ) / (a - b) ** 2
        B[i ^ j] = [k.one(), s, t, w]
    assert len(B) == 16
    return B


def normalize(A):
    m = (A * A)[0, 0]
    assert m and A * A == m * identity_matrix(k, 4)
    return A / sqrt_fp2(m)


def diagonal(A, B):
    I = identity_matrix(k, 4)
    L = (I + A[0]) * (I + A[1])
    assert L.rank() == 1
    rows = [next(r for r in L.rows() if r)]
    for T in B:
        rows.extend([r * T for r in rows])
    M = matrix(k, rows)
    assert M.is_invertible()
    return M


def enter(C):
    f = C.hyperelliptic_polynomials()[0]
    roots = getattr(C, "_ntheta2_roots", None)
    if roots is None:
        roots = sorted(f.roots(multiplicities=False), key=fe)
    if len(roots) != 5:
        raise Unsupported("expected five distinct finite branch points")
    N = nodes(f, roots)
    ix = frame_index(N)
    base = frame(N, ix).inverse()

    def tr(j):
        return normalize(frame(N, [i ^ j for i in ix]) * base)

    Y = diagonal([tr(4), tr(8)], [tr(1), tr(2)])
    y = list(Y.column(3))
    assert all(equal(Y * vector(k, N[i]), node(y, i)) for i in range(16))
    return Y, y


def exit_model(y, delta):
    # Project the conic in a trope through the origin node. The resulting
    # pencil identifies infinity with its tangent, computed from the conic.
    N = {i: node(y, i) for i in range(16)}
    A = matrix(k, [N[i] for i in trope]).T
    if A.rank() != 3:
        raise Unsupported("singular trope")
    B = A.matrix_from_rows(list(A.pivot_rows()))
    L = B[:, :3].inverse() * B
    # In these coordinates the first three points are e0,e1,e2, and the
    # conic is a*x*y+b*x*z+c*y*z=0.
    C = matrix(k, [[x * v, x * z, v * z] for x, v, z in L.columns()[3:]])
    a, b, c = C.right_kernel().basis()[0]
    assert a and b and c
    # Project from e0 to (y:z), pole at a*y+b*z=0, e1 -> 0, e2 -> 1.
    roots = [b * z / (a * v + b * z) for _, v, z in L.columns()[1:]]
    assert len(set(roots)) == 5
    R = PolynomialRing(k, "x")
    X = R.gen()
    f = R(delta)
    for x in roots:
        f *= X - x
    B = nodes(f, roots)
    ix = frame_index(N)
    T = frame(B, ix) * frame(N, ix).inverse()
    assert all(equal(T * vector(k, N[i]), B[i]) for i in N)
    curve = HyperellipticCurve(f)
    curve._ntheta2_roots = tuple(sorted(roots, key=fe))
    return curve, T


@lru_cache(None)
def adapt(index):
    a, b, _ = planes[index]
    c = next(i for i in range(1, 16) if pair(a, i) and not pair(b, i))
    d = next(i for i in range(1, 16) if pair(b, i) and not pair(a, i) and not pair(c, i))
    I = identity_matrix(k, 4)

    def tr(j):
        return matrix(k, [node(row, j) for row in I.rows()]).T * (ii if odd(j) else 1)

    return diagonal([tr(a), tr(b)], [tr(c), tr(d)])


class ProductExit(Exception):
    def __init__(self, indices, plan, y, index):
        self.indices, self.plan, self.y, self.index = indices, plan, y, index


def split_null(y):
    # Even theta constants from Riemann's duplication relation.
    return any(not sum(a * b for a, b in zip(y, node(y, i))) for i in range(16) if not odd(i))


def step(y, index):
    M = adapt(index)
    z = hs(M * vector(k, y))
    if not all(z):
        raise Unsupported("vanishing dual coordinate")
    b = [sqrt_fp2(x / z[0]) for x in z]
    inv = [1 / x for x in b]
    dest = had(b)
    return dest, (M, inv)


def send(v, program, K=k):
    for M, inv in program:
        z = hs(M * vector(K, v))
        v = had([x * a for x, a in zip(z, inv)])
    return v


def identify(y, v):
    for j in range(1, 16):
        if equal(node(y, j), v):
            return j
    raise ArithmeticError("projected kernel is not a node")


def power(v, y, h):
    if h == 0:
        return v
    a = hs(y)
    if not all(y) or not all(a):
        # A neighbouring plane can lead to a decomposable quotient. Change
        # coordinates for doubling only, then return to the original chart.
        for i in range(15):
            S = adapt(i)
            w = S * vector(k, y)
            if all(w) and all(hs(w)):
                return S.inverse() * vector(k, power(S * vector(k, v), w, h))
        raise Unsupported("no non-vanishing doubling chart")
    I = [1 / x for x in a]
    J = [1 / x for x in y]
    for _ in range(h):
        w = [x * x * t for x, t in zip(hs(v), I)]
        v = [x * t for x, t in zip(had(w), J)]
    return v


def free_program(y, U, n):
    """Given the two generators in Kummer coordinates, follow their kernel."""
    seq = []
    plan = []

    def rec(y, V, h):
        if h == 1:
            a, b = [identify(y, v) for v in V]
            i = planes.index(tuple(sorted([a, b, a ^ b])))
            dest, row = step(y, i)
            assert all(equal(send(v, [row]), dest) for v in V)
            if split_null(dest):
                raise ProductExit(seq, plan, y, i)
            seq.append(i)
            plan.append(row)
            return dest
        j = h // 2
        start = len(plan)
        m = rec(y, [power(v, y, h - j) for v in V], j)
        return rec(m, [send(v, plan[start:]) for v in V], h - j)

    end = rec(y, U, n)
    assert all(equal(send(v, plan), end) for v in U)
    return seq, plan, end


def _anchors(C):
    f = C.hyperelliptic_polynomials()[0]
    J = C.jacobian()(k)
    R = f.parent()
    for i in range(100):
        x = ii + i
        z = f(x)
        if z and z.is_square():
            a = sqrt_fp2(z)
            yield J([R.gen() - x, R(min(a, -a, key=fe))])


def upper_field(C, L, up):
    f = C.hyperelliptic_polynomials()[0]
    S = PolynomialRing(L, f.parent().variable_name())
    return HyperellipticCurve(S([up(c) for c in f.list()]))


class Block:
    kind = "theta"

    def __init__(self, C, n, points=None, indices=None, partial=None):
        if n < 1:
            raise ValueError("a theta block needs at least one step")
        if points is not None and (len(points) != 2 or any(not P or P.parent().curve() != C for P in points)):
            raise ValueError("expected two nonzero kernel generators on the domain")
        self.domain = C
        self.b = n
        self.Y, y = enter(C)
        self.f = C.hyperelliptic_polynomials()[0]
        self.K = k
        if partial is not None:
            self.indices, self.plan, end = partial.indices, partial.plan, partial.y
        elif points is not None:
            self.indices, self.plan, end = free_program(y, [self.begin(P) for P in points], n)
        else:
            if indices is None or len(indices) != n or any(not 0 <= i < len(planes) for i in indices):
                raise ValueError('expected one plane index per step')
            self.indices = list(indices)
            self.plan = []
            end = y
            for i in indices:
                nxt, row = step(end, i)
                if split_null(nxt):
                    raise ProductExit(self.indices[: len(self.plan)], self.plan, end, i)
                end = nxt
                self.plan.append(row)
        self.null = end
        self._high = None
        for R in _anchors(C):
            Z = send(self.begin(R), self.plan)
            if not any(equal(Z, node(end, j)) for j in range(16)):
                break
        else:
            raise Unsupported("no signed anchor")
        self.anchor = R
        for delta in (k.one(), TOWER_SHIFT + ii):
            self.curve, self.T = exit_model(end, delta)
            self.J = self.curve.jacobian()(k)
            try:
                out = lift(self.J, self.T * vector(k, Z))
            except ValueError:
                continue
            if out and out != -out:
                self.image = min(out, -out, key=lambda T: tuple(fe(x) for x in T[1].list()))
                break
        else:
            raise Unsupported("no rational lift in either twist")
        assert self(self.anchor) == self.image

    def begin(self, P):
        return self.Y * vector(self.K, kumJ(P, self.f))

    def project(self, P):
        v = self.begin(P)
        return self.T * vector(self.K, send(v, self.plan, self.K))

    def __call__(self, P):
        if not P:
            return self.J(0)
        return lift_relative(self.J, self.project(P), self.image, self.project(P + self.anchor))

    def base_extend(self, L, up):
        if self._high is not None and self._high.K == L and self._high.embedding == up:
            return self._high
        B = object.__new__(Block)
        B.K = L
        B.embedding = up

        def mat(A):
            return matrix(L, 4, 4, [up(x) for x in A.list()])

        B.Y = mat(self.Y)
        B.T = mat(self.T)
        B.curve = upper_field(self.curve, L, up)
        B.J = B.curve.jacobian()(L)
        B.domain = upper_field(self.domain, L, up)
        B.f = B.domain.hyperelliptic_polynomials()[0]
        B.plan = [(mat(M), [up(x) for x in v]) for M, v in self.plan]
        B.anchor = extend_mumford(self.anchor, B.domain.jacobian()(L), up)
        B.image = extend_mumford(self.image, B.J, up)
        self._high = B
        return B


def split_segment(C, split):
    from .kgseg_split import Split

    path = []
    if split.plan:
        first = Block(C, len(split.indices), partial=split)
        path.append(first)
        C = first.curve
        T = first.T
    else:
        T = enter(C)[0].inverse()
    J = C.jacobian()(k)
    pts = [lift(J, T * vector(k, node(split.y, j))) for j in planes[split.index][:2]]
    path.append(Split(C, *pts))
    return path


def pathlength(path):
    return sum(getattr(m, "b", 1) if isinstance(m, Block) else 1 for m in path)


def _product_step(A, kernel):
    from .kgseg import two_step

    step = two_step(A, *kernel)
    if step.kind == "glue":
        # The three x-coordinates on the first factor are known. The
        # cover z -> t+c*z^2 gives their six lifts. One branch goes to
        # infinity under z=L[1]+L[0]/X, leaving the five finite roots.
        x, y = kernel[0][0][0], kernel[1][0][0]
        s, t = step.L[1], step.L[0]
        roots = []
        for u in (x, y, -A[0].a2() - x - y):
            a = sqrt_fp2((u - step.t) / step.c)
            for z in (a, -a):
                if z != s:
                    roots.append(t / (z - s))
        if len(set(roots)) != 5 or any(step.f(x) for x in roots):
            raise ArithmeticError("invalid branch change on the glued model")
        step.curve._ntheta2_roots = tuple(sorted(roots, key=fe))
    return step


def prescribed(A, pts, n):
    """Follow the given kernel, including any product vertices along the way."""
    from .kgseg import cod, times

    path = []
    while isinstance(A, tuple) and n:
        kernel = [times(1 << (n - 1), T) for T in pts]
        step = _product_step(A, kernel)
        A = cod(step)
        path.append(step)
        pts = [step(T) for T in pts]
        n -= 1
    if n:
        try:
            path.append(Block(A, n, points=pts))
        except ProductExit as split:
            seg = split_segment(A, split)
            path.extend(seg)
            pts = evaluate_path(seg, pts)
            path.extend(prescribed(cod(seg[-1]), pts, n - pathlength(seg)))
    return path


def evaluate_path(path, points, L=None, up=None):
    """Evaluate the signed maps over the base field or the specified extension."""
    images = list(points)
    for step in path:
        phi = step if L is None else step.base_extend(L, up)
        images = [phi(P) for P in images]
    return images
