"""Replay a fixed certificate and compare the curve and both matrices exactly."""

import argparse

from sage.all import set_random_seed
from m2i import D, MatrixToIsogeny, sample_matrix
from m2i.backend.kgseg import kg


def compare(seed=20261229, *, all_levels=False):
    set_random_seed(seed)
    M = sample_matrix(seed)
    reference = MatrixToIsogeny(M, 4 * D)
    code = kg.encode_surface(reference.marking.B)
    print("4D reference established", flush=True)
    if all_levels:
        levels = (1 << e for e in range(int(4 * D).bit_length() - 1))
    else:
        levels = (4, D, 2 * D)
    for s in levels:
        phi = MatrixToIsogeny(
            M, s, N=reference.N, H_B=reference.marking.H,
            certificate=reference.marking.certificate,
        )
        assert kg.encode_surface(phi.marking.B) == code, (seed, s, "model")
        for name in ("action", "F_B"):
            big, small = getattr(reference, name), getattr(phi, name)
            assert big.change_ring(small.base_ring()) == small, (seed, s, name)
        print("OK: same curve, marking and action at order", s, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--all-levels", action="store_true",
                        help="recompute at every divisor of 4D (slow)")
    args = parser.parse_args()
    compare(args.seed, all_levels=args.all_levels)
