"""End-to-end geometry checks. Run as a module with SageMath."""

import sys
from sage.all import set_random_seed, ZZ
from m2i import D, E, MatrixToIsogeny, sample_matrix, action


def exercise(seed, level):
    set_random_seed(seed)
    M = sample_matrix(seed)
    result = MatrixToIsogeny(M, level)
    marking = result.marking
    print("signed auxiliary chain:", result.h, marking.lengths, flush=True)
    assert result.B.genus() == 2 and len(marking.steps) > 0
    # The original M need not equal X. Compare signed sums in the public basis.
    a, b, c, d = [result.image(v) for v in result.action.parent().one().columns()]
    assert result.image([1, 2, -1, 1]) == a + 2 * b - c + d
    assert result.image([0] * 4) == a - a
    assert MatrixToIsogeny(
        marking.certificate.X, level, marking=marking
    ).action == marking.F_B * action(marking.certificate.X, level)
    doubled = MatrixToIsogeny(2 * M, level, marking=marking)
    assert doubled.N == 4 * result.N and doubled.image([1, 0, 0, 0]) == 2 * a
    print("signed image sums and two additional input maps: OK", flush=True)
    # Test the literal lift rule at odd order. A [2^(h+1)]-lift then lies over k.
    for i in range(1, 100):
        if E.is_x_coord(i):
            point = D * E.lift_x(E.base_field()(i))
            if point:
                break
    assert point and not 19 * point
    pair = (point, 2 * point)
    inv = (ZZ(2) ** (result.h + 1)).inverse_mod(19)
    lift = tuple(inv * pt for pt in pair)
    value = result.evaluate_from_lift(pair, lift)
    assert not 19 * value and value
    assert (
        result.evaluate_from_lift(tuple(2 * x for x in pair), tuple(2 * x for x in lift))
        == 2 * value
    )
    print("evaluation on 19-torsion and doubling: OK", flush=True)


if __name__ == "__main__":
    exercise(
        int(sys.argv[1]) if len(sys.argv) > 1 else 20261229,
        1 << (int(sys.argv[2]) if len(sys.argv) > 2 else 167),
    )
