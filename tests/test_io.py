"""Regression tests for the optional checks in Section 5 and JSON replay."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from m2i import D, I, MatrixToIsogeny, encode
from m2i.__main__ import main


class InputTests(unittest.TestCase):
    def test_checked_degree_and_polarization(self):
        original = MatrixToIsogeny(2 * I, D)
        for kwargs in ({}, {"certificate": original.marking.certificate},
                       {"marking": original.marking}):
            with self.subTest(path=list(kwargs)):
                checked = MatrixToIsogeny(2 * I, D, N=4, H_B=I, **kwargs)
                self.assertEqual(checked.action, original.action)
                with self.assertRaisesRegex(ValueError, "N does not match"):
                    MatrixToIsogeny(2 * I, D, N=1, **kwargs)
                with self.assertRaisesRegex(ValueError, "H_B does not match"):
                    MatrixToIsogeny(2 * I, D, H_B=2 * I, **kwargs)
        for bad in (True, 4.0, "4"):
            with self.subTest(N=bad), self.assertRaises(TypeError):
                MatrixToIsogeny(2 * I, D, N=bad)

    def run_cli(self, payload, *args, expected=0):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            path.write_text(json.dumps(payload), encoding="utf8")
            argv = ["m2i", "--input", str(path), *args]
            output = io.StringIO()
            with patch("sys.argv", argv), patch("sys.stdout", output):
                self.assertEqual(main(), expected)
            record = json.loads(output.getvalue())
            self.assertIs(record["ok"], expected == 0)
            return record

    def test_replay_at_another_level(self):
        first = self.run_cli({"M": encode(2 * I)}, "--level", "4D")
        self.assertEqual(first["mode"], "direct")
        self.assertEqual(first["N"], 4)
        self.assertEqual(first["H_B"], encode(I))
        self.assertEqual(first["s"], 4 * D)
        for key, value in (("N", 1), ("H_B", encode(2 * I))):
            with self.subTest(field=key):
                bad = self.run_cli({**first, key: value}, expected=1)
                self.assertIn(key + " does not match", bad["detail"])
        first["F_B"] = first["action"] = None  # Both outputs must be recomputed.
        replay = self.run_cli(first, "--level", "2^1")
        self.assertEqual(replay["mode"], "replay")
        self.assertEqual(replay["s"], 2)
        self.assertEqual(replay["action"], [[0] * 4] * 4)
        self.assertEqual(replay["F_B"], [[int(i == j) for j in range(4)] for i in range(4)])
        # Records saved before H_B was added must still work.
        del first["H_B"]
        compact = self.run_cli(first, "--summary")
        self.assertEqual(compact["codomain"], "product")
        self.assertTrue({"H_B", "F_B", "action", "M", "X"}.isdisjoint(compact))

    def test_reject_inconsistent_json(self):
        for extra, reason in (
            ({"N": 7}, "N does not match"),
            ({"H_B": encode(2 * I)}, "H_B does not match"),
            ({"N": None}, "integer"),
            ({"N": True}, "integer"),
            ({"H_B": None}, "two rows"),
            ({"h": 0}, "X and h together"),
            ({"X": encode(I)}, "X and h together"),
        ):
            with self.subTest(extra=extra):
                record = self.run_cli({"M": encode(I), **extra}, expected=1)
                self.assertIn(reason, record["detail"])
                self.assertNotIn("action", record)
        for bad in ([], {}, None):
            with self.subTest(payload=bad):
                record = self.run_cli(bad, expected=1)
                self.assertIn("object containing M", record["detail"])


if __name__ == "__main__":
    unittest.main()
