"""Extend an elliptic projection to level 4D."""

from sage.all import ZZ, matrix
from .kgseg import D, P, Q, high, tower_info, extend_mumford
from .kgrefresh_project import signed


def extend_program(prog, B4):
    geom, C, etaP, B = prog
    F4 = high.field(2)
    up = high.embed(2)
    tower, action, _ = tower_info()
    P4, Q4 = tower[2]
    E4 = P4.curve()

    def ell(T):
        return E4(up(T[0]), up(T[1])) if T else E4(0)

    def extend(A):
        return matrix(F4, A.nrows(), A.ncols(), [up(x) for x in A.list()])

    sh = []
    for (Y, X), l, keep, common in geom.shifts or []:
        sh.append(((ell(Y), extend_mumford(X, B4[0].parent(), up)), l, keep, common))
    ext = (extend(geom.Y), [[up(c) for c in row] for row in geom.inv], sh)
    T = extend(C)
    exact = [signed(geom, T, X, ell(P), ell(etaP), ext) for X in B4]
    rems = {a * (D * P4) + b * (D * Q4): (a, b) for a in range(4) for b in range(4)}
    assert len(rems) == 16
    cols = []
    for Y, v in zip(exact, B.columns()):
        x, y = map(ZZ, v)
        assert 4 * Y == ell(x * P + y * Q)
        r, s = rems[Y - x * P4 - y * Q4]
        x += D * r
        y += D * s
        assert x * P4 + y * Q4 == Y
        cols.append([x, y])
    return matrix(high.R, cols).T
