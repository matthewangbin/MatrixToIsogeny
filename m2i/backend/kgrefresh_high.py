"""Signed lifts of a genus-two D-basis to 4D in the fixed field tower.

Use lift_basis(A, B) for arbitrary lifts, or symplectic_lift(A, B, zeta4)
to preserve a symplectic basis. A is a split odd quintic curve over k,
its Jacobian point group, or an object carrying the curve in .curve.
The returned points retain the exact curve equation, including its twist.
"""

from .fastfield import coefficients
from sage.all import HyperellipticCurve, PolynomialRing, Zmod, matrix
from . import kg_base as kg
from .kg_base import D, k
from .kg_glue import extend_mumford
from .kg_half import Halver
from .kg_lift import field, embed, up, root
from .kg_pairing import pairing_matrix


def _curve(A):
    if hasattr(A, "hyperelliptic_polynomials"):
        return A
    C = A.curve
    return C if hasattr(C, "hyperelliptic_polynomials") else C()


def _key(P):
    return tuple(tuple(tuple(map(int, coefficients(a))) for a in P[i].list()) for i in (0, 1))


def _layer(f, roots, B, s):
    L = field(s)
    emb = embed(s)
    R = PolynomialRing(L, f.parent().variable_name())
    fs = R([emb(a) for a in f.list()])
    J = HyperellipticCurve(fs).jacobian()(L)
    branches = [emb(a) for a in roots]
    # The leading coefficient, even for a quadratic twist over k, has a
    # square root in the first extension. Normalize only inside Halver.
    c = root(fs.leading_coefficient(), s)
    Jm = J if c == 1 else HyperellipticCurve(fs.monic()).jacobian()(L)
    half = Halver(Jm, branches)
    # A half is defined up to the sixteen points of J[2]. Choose a
    # reproducible representative independent of square-root choices.
    W = [J([R.gen() - a, R.zero()]) for a in branches]
    two = [J(0)] + W + [W[i] + W[j] for i in range(5) for j in range(i)]
    out = []
    for P in B:
        T = extend_mumford(P, J, lambda a: up(a, s))
        H = half(Jm([T[0], T[1] / c]))
        H = J([H[0], c * H[1]])
        Y = min((H + S for S in two), key=_key)
        if Y + Y != T:
            raise ArithmeticError("signed Jacobian lift failed at layer %s" % s)
        out.append(Y)
    return out


def basis_tower(A, B):
    """Return [B, B2, B4] over k, Fp^4 and Fp^8, each list in input order.

    The input is assumed to be a D-basis. Both signed halvings and the
    direct embedding of the original points into the last field are checked.
    """
    C = _curve(A)
    f, h = C.hyperelliptic_polynomials()
    if f.base_ring() != k or h or f.degree() != 5:
        raise ValueError("expected a genus-two odd quintic over kg_base.k")
    roots = f.roots(multiplicities=False)
    if len(roots) != 5:
        raise ValueError("the five finite branch points must be distinct and split")
    tower = [list(B)]
    if len(tower[0]) != 4 or any(P.parent().curve() != C for P in tower[0]):
        raise ValueError("expected four points of the given Jacobian")
    for s in (1, 2):
        tower.append(_layer(f, roots, tower[-1], s))
    _check_reduction(tower[0], tower[-1])
    return tower


def _check_reduction(B, B4):
    emb = embed(2)
    for P, Q in zip(B, B4):
        if 4 * Q != extend_mumford(P, Q.parent(), emb):
            raise ArithmeticError("signed [4] reduction failed")


def lift_basis(A, B):
    """Return four signed [4]-preimages in J(field(2))."""
    return basis_tower(A, B)[-1]


def symplectic_lift(A, B, zeta4):
    """Lift B standard for zeta4^4 to a standard basis for zeta4 of order 4D.

    For the uncorrected pairings write the exponent matrix as J + D*delta
    modulo 4D. A change I + D*X fixes the signed [4]-images, and adds
    J*X - (J*X)^t to delta. Choose J*X upper triangular modulo four.
    """
    if zeta4.parent() != field(2) or zeta4 ** (2 * D) != -1:
        raise ValueError("expected a primitive 4D-th root of unity in field(2)")
    B = list(B)
    raw = lift_basis(A, B)
    pair = pairing_matrix(raw, 4 * D)
    logs = {zeta4 ** (D * t): t for t in range(4)}
    upper = matrix(Zmod(4), 4, 4)
    J = kg.J4.change_ring(Zmod(4))
    for i in range(4):
        for j in range(i + 1, 4):
            z = pair[i, j] / (zeta4 if J[i, j] else 1)
            if z not in logs:
                raise ValueError("base points are not standard for zeta4^4")
            upper[i, j] = -logs[z]
    X = -J * upper
    tops = [D * P for P in raw]
    out = [P + kg.lincomb(tops, col) for P, col in zip(raw, X.columns())]
    _check_reduction(B, out)
    check = pairing_matrix(out, 4 * D)
    for i in range(4):
        for j in range(i + 1, 4):
            if check[i, j] != (zeta4 if J[i, j] else 1):
                raise ArithmeticError("high-level symplectic correction failed")
    return out
