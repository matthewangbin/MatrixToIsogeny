"""Lift classical Kummer coordinates and match signs with transported sums.

The convention is kgrefresh_theta.kumJ on y^2=f(x), deg(f)=5 in odd
characteristic.  All coordinates must already be in this model's frame.
An isolated Kummer point determines a divisor only up to global sign.
"""

from .kg_half import sqrt_fp2
from .params import P


def _model(J):
    k = J.curve().base_ring()
    f, h = J.curve().hyperelliptic_polynomials()
    if h or f.degree() != 5 or k.characteristic() == 2:
        raise ValueError("expected an odd quintic y^2=f(x) in odd characteristic")
    if f.base_ring() is not k:
        f = f.change_ring(k)
    return k, f


def _read(k, K):
    coords = tuple(k(z) for z in K)
    if len(coords) != 4 or not any(coords):
        raise ValueError("expected four projective coordinates, not all zero")
    return coords


def _same(T, f, K):
    from .kgrefresh_theta import kumJ

    L = kumJ(T, f)
    i = next(j for j, z in enumerate(K) if z)
    return bool(L[i]) and all(L[j] * K[i] == K[j] * L[i] for j in range(4) if j != i)


def _sqrt(x):
    if not x:
        return x
    k = x.parent()
    if k.degree() in (4, 8, 16, 32, 64) and k.characteristic() == P:
        from .kg_lift import field, root

        s = int(k.degree()).bit_length() - 2
        if k is field(s):
            return root(x, s)
    return sqrt_fp2(x)


def lift(J, K):
    """Return one of the two signed preimages of K in the point parent J.

    Accept a projective scaling, including a nontrivial extension-field
    scale.  Reject coordinates with no rational lift in this model.
    """
    k, f = _model(J)
    R = f.parent()
    K = _read(k, K)
    z, l, m, n = K
    if not z:
        if not l:
            if m:
                raise ValueError("invalid Kummer origin")
            return J(0)
        x = m / l
        if n != f[5] * x * m:
            raise ValueError("invalid degree-one Kummer point")
        T = J([R.gen() - x, R(_sqrt(f(x)))])
    else:
        d = k.one() / z
        s, t, w = l * d, m * d, n * d
        u = R([t, -s, 1])
        # v=a*x+b. Substituting v^2=f mod u into the fourth coordinate
        # cancels the discriminant s^2-4t. The resulting formula also
        # agrees with the tangent convention at repeated support.
        s2 = s * s
        aa = w + f[2] + s * f[3] + s2 * f[4] + s * (s2 - t) * f[5]
        r = f % u
        if aa:
            a = _sqrt(aa)
            b = (r[1] - s * aa) / (a + a)
        else:
            if r[1]:
                raise ValueError("inconsistent constant Mumford ordinate")
            a, b = aa, _sqrt(r[0])
        if b * b != r[0] + t * aa:
            raise ValueError("inconsistent Kummer ordinate")
        T = J([u, R([b, a])])
    if not _same(T, f, K):
        raise ValueError("Kummer lift failed its round trip")
    return T


def align(P, Q, Ksum):
    """Select Q or -Q using a signed anchor P and the coordinates of P+Q.

    A two-torsion anchor does not determine the relative sign of a
    non-two-torsion Q. In that case an additional anchor is needed.
    """
    k, f = _model(P.parent())
    Ksum = _read(k, Ksum)
    if P.parent() != Q.parent():
        raise ValueError("expected both divisors on the same Jacobian")
    same = _same(P + Q, f, Ksum)
    if Q == -Q:
        if same:
            return Q
    elif P == -P:
        if same:
            raise ArithmeticError("relative sign needs a non-two-torsion anchor")
    elif same:
        return Q
    elif _same(P - Q, f, Ksum):
        return -Q
    raise ValueError("transported sum is incompatible with the two points")


def lift_relative(J, K, P, Ksum):
    """Lift K and fix its sign relative to P using a transported sum."""
    return align(P, lift(J, K), Ksum)
