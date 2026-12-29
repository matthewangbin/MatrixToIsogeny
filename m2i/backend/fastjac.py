"""Linear combinations and doublings of SageMath Jacobian points."""

from sage.all import ZZ


def multi(points, cols):
    """Return one signed linear combination per column in the Jacobian."""
    points = list(points)
    cols = [tuple(map(ZZ, col)) for col in cols]
    if not cols:
        return []
    if not points or any(len(col) != len(points) for col in cols):
        raise ValueError("one coefficient per input point required")
    zero = points[0].parent()(0)
    if len(points) > 4 or any(c < 0 for col in cols for c in col):
        return [sum((c * P for c, P in zip(col, points)), zero) for col in cols]

    # Share the sums of subsets of the same four input points across columns.
    # The table is local to this call, including when the inputs are private.
    table = [zero]
    for P in points:
        table += [T + P for T in table]
    out = []
    for col in cols:
        value = zero
        for bit in range(max(c.nbits() for c in col) - 1, -1, -1):
            value = value + value
            mask = sum(((int(c) >> bit) & 1) << i for i, c in enumerate(col))
            if mask:
                value = value + table[mask]
        out.append(value)
    return out


def lincomb(points, col):
    return multi(points, [col])[0]


def mul(n, P):
    return ZZ(n) * P


def double_many(A, pts, n):
    """Apply [2^n] to each point of one Jacobian. A may be J or its curve."""
    n = int(ZZ(n))
    if not 0 <= n < (1 << 31):
        raise ValueError("expected a nonnegative 31-bit exponent")
    pts = list(pts)
    if not pts or n == 0:
        return pts
    J = pts[0].parent()
    if A is not J and A != J and A != J.curve():
        raise ValueError("unexpected curve for these points")
    if any(T.parent() != J for T in pts):
        raise ValueError("expected one Jacobian")
    return [mul(ZZ(1) << n, P) for P in pts]
