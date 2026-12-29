"""Algorithm 6. Only the matrix of the original morphism is required."""

from dataclasses import dataclass
from sage.all import ZZ, vector
from .backend.kgseg import D, high, kg, coords, star
from .geometry import EvaluateBlocks, ModelFromBlocks, Marking
from .matrices import ConversionFailure, action, check_level, integral, integer, recover_parameters


@dataclass(frozen=True)
class Isogeny:
    M: object
    N: object
    marking: Marking
    Xdagger_M: object
    action: object

    @property
    def B(self):
        return self.marking.curve

    @property
    def F_B(self):
        return self.marking.F_B

    @property
    def h(self):
        return self.marking.certificate.h

    def torsion(self, column):
        """Coordinates of phi_M(P) in the public basis, modulo s."""
        c = vector(self.action.base_ring(), column)
        if len(c) != 4:
            raise ValueError("expected four input coordinates")
        return self.action * c

    def image(self, column):
        """The actual signed point on the codomain at the prescribed level."""
        return self.marking.point(self.torsion(column))

    def evaluate_from_lift(self, point, T, *, field=None, embed=None):
        """Evaluate via phi_X given T with [2^(h+1)]T=point, over one field.

        The lift of Section 5 is 2T. The additional half allows the direct
        evaluation of the two half-integral generators of the order.
        """
        if (
            len(point) != 2
            or len(T) != 2
            or any((ZZ.one() << (self.h + 1)) * t != p for t, p in zip(T, point))
        ):
            raise ValueError("incorrect lift of the supplied point")
        iota = kg.ii if embed is None else embed(kg.ii)
        basis = [kg.order_images(t, iota) for t in T]
        zero = T[0].curve()(0)
        pair = tuple(
            sum(
                (a * y for j in range(2) for a, y in zip(coords(self.Xdagger_M[i, j]), basis[j])),
                zero,
            )
            for i in range(2)
        )
        return self.marking.evaluate_aux(pair, field=field, embed=embed)


def MatrixToIsogeny(M, s=D, *, N=None, H_B=None, certificate=None, marking=None, **options):
    """Evaluate M at order s, optionally checking the claimed degree and polarization.

    N and H_B are consistency checks. We recover both from M on every path,
    including certificate replay and reuse of an existing marking.
    """
    s, M = check_level(s), integral(M)
    degree, H = recover_parameters(M)
    if N is not None and integer(N) != degree:
        raise ValueError("N does not match the reduced degree of M")
    if H_B is not None and integral(H_B) != H:
        raise ValueError("H_B does not match the polarization recovered from M")
    if marking is not None:
        if certificate is not None or options:
            raise ValueError("a cached marking excludes search and replay options")
        if not isinstance(marking, Marking) or marking.H != H or marking.s != s:
            raise ValueError("the marking must match both H_B and s")
    elif certificate is not None:
        marking = EvaluateBlocks(H, certificate.X, certificate.h, s, **options)
    else:
        marking = ModelFromBlocks(H, s, **options)
    X, h = marking.certificate.X, marking.certificate.h
    Y = integral(star(X) * H * M)
    if X * Y != (ZZ.one() << h) * M:
        raise ConversionFailure("the lift rule failed its composition check")
    W = marking.F_B * action(M, s)
    J = high.J4.change_ring(W.base_ring())
    if W.T * J * W != degree * J:
        raise ConversionFailure("the original map failed its pairing check")
    W.set_immutable()
    return Isogeny(M, degree, marking, Y, W)
