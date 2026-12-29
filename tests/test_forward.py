"""Small algebra, product, known-marking and rejection tests on SageMath 10.8."""

import json
from pathlib import Path
from random import Random
import unittest
from sage.all import ZZ, matrix, set_random_seed
from m2i import (
    D,
    I,
    O,
    P,
    Q,
    p,
    ConversionFailure,
    HamiltonKLPT2,
    EvaluateBlocks,
    MatrixToIsogeny,
    action,
    check_certificate,
    decode,
    encode,
    recover_parameters,
    sample_matrix,
)
from m2i.backend.kgseg import F
from m2i.walk import _planes, _walk


def fixture(name):
    return json.loads((Path(__file__).parent / name).read_text(encoding="utf8"))


class ForwardTests(unittest.TestCase):
    def test_parameters(self):
        self.assertTrue(ZZ(p).is_prime(proof=True))
        self.assertEqual(p, 19 * D - 1)
        self.assertNotEqual((D // 2) * P, (D // 2) * Q)
        self.assertFalse(D * P)
        self.assertFalse(D * Q)

    def test_product_and_lift(self):
        for order in (1, 2, 4, D, 2 * D, 4 * D):
            result = MatrixToIsogeny(2 * I, order)
            self.assertEqual((result.h, result.N), (0, 4))
            self.assertEqual(int(result.torsion([1, 0, 0, 0])[0]), 2 % order)
        self.assertEqual(result.evaluate_from_lift((2 * P, 2 * Q), (P, Q)), (4 * P, 4 * Q))
        with self.assertRaises(ValueError):
            result.evaluate_from_lift((P, Q), (P, Q))

    def test_half_integral_entry(self):
        i, j, _ = O.gens()
        a = (i + j) / 2
        M = matrix(O, [[a, 0], [0, a]])
        result = MatrixToIsogeny(M, D)
        self.assertEqual(
            result.image([2, 0, 0, 2]), result.evaluate_from_lift((2 * P, 2 * Q), (P, Q))
        )

    def test_reject(self):
        for bad in (0 * I, matrix(O, [[1, 0], [0, 1 + O.gen(0)]]), (O.one() / 2) * I):
            with self.assertRaises((ValueError, ArithmeticError, TypeError)):
                recover_parameters(bad)
        for level in (0, -1, 3, 8 * D, True, 2.5):
            with self.assertRaises((TypeError, ValueError)):
                MatrixToIsogeny(I, level)
        with self.assertRaises(ValueError):
            check_certificate(I, I, 2)
        with self.assertRaises(ValueError):
            MatrixToIsogeny(I, D, marking=MatrixToIsogeny(I, 4).marking)
        with self.assertRaises(TypeError):
            decode([[[True] * 4] * 2] * 2)

    def test_direct(self):
        set_random_seed(20261229)
        M = sample_matrix(20261229)
        self.assertEqual(M, decode(encode(M)))
        self.assertEqual(M, decode(fixture("../examples/input.json")["M"]))
        N, H = recover_parameters(M)
        self.assertTrue(ZZ(N).is_prime(proof=True))
        cert = HamiltonKLPT2(H)
        self.assertEqual(recover_parameters(cert.X), (2**cert.h, H))
        with self.assertRaises(ValueError):
            check_certificate(H, cert.X, cert.h - 1)

    def test_walk(self):
        # Deliberately marked input and one of its neighbours. No distribution claim.
        _, H = recover_parameters(decode(fixture("marked.json")["M"]))
        self.assertEqual(len(_planes(H)), 15)
        cert = HamiltonKLPT2(H, method="walk", budget=1, walk_length=0)
        self.assertEqual(cert.h, 416)
        neighbour, _, j = _walk(H, Random(9), 1)
        self.assertEqual(j, 1)
        other = HamiltonKLPT2(neighbour, method="walk", budget=1, walk_length=1, seed=12)
        stats = other.stats
        self.assertEqual(stats["j"], 1)
        self.assertEqual(other.h, stats["h0"] + stats["j"] - 2 * stats["divisions"])
        self.assertEqual(recover_parameters(other.X), (2**other.h, neighbour))

    def test_nonfree_certificate(self):
        row = fixture("nonfree.json")
        M, X = decode(row["M"]), decode(row["X"])
        _, H = recover_parameters(M)
        cert = check_certificate(H, X, row["h"])
        self.assertEqual(cert.h, 417)
        self.assertEqual(action(X, 2).change_ring(F).rank(), 1)
        with self.assertRaisesRegex(ConversionFailure, "nonfree"):
            EvaluateBlocks(H, cert.X, cert.h, D)


if __name__ == "__main__":
    unittest.main()
