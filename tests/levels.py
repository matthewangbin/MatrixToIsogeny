"""Run the same certificate at four levels and check reduction exactly."""

from sage.all import set_random_seed
from m2i import D, MatrixToIsogeny, sample_matrix
from m2i.backend.kgseg import kg


def compare(seed=20261229):
    set_random_seed(seed)
    M = sample_matrix(seed)
    reference = MatrixToIsogeny(M, 4 * D)
    code = kg.encode_surface(reference.marking.B)
    print("4D reference established", flush=True)
    for s in (4, D, 2 * D):
        phi = MatrixToIsogeny(M, s, certificate=reference.marking.certificate)
        assert kg.encode_surface(phi.marking.B) == code
        for big, small in ((reference.action, phi.action), (reference.F_B, phi.F_B)):
            assert big.change_ring(small.base_ring()) == small
        print("OK: same curve, marking and action at order", s, flush=True)


if __name__ == "__main__":
    compare()
