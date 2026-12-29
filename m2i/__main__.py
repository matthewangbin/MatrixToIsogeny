"""Run one or several conversions, emitting one JSON record per attempt."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from sage.all import set_random_seed
from . import D, MatrixToIsogeny, Certificate, decode, encode, sample_matrix
from .backend.kgseg import kg
from .matrices import check_level, integer


def order(arg):
    if arg in {"D", "2D", "4D"}:
        return {"D": D, "2D": 2 * D, "4D": 4 * D}[arg]
    if arg.startswith("2^"):
        exponent = int(arg[2:])
        if not 0 <= exponent <= 167:
            raise ValueError("unsupported exponent")
        return 1 << exponent
    return check_level(int(arg))


def trial(args, seed, output):
    set_random_seed(seed)
    options = {}
    if args.input:
        data = json.loads(args.input.read_text(encoding="utf8"))
        if not isinstance(data, dict) or "M" not in data:
            raise ValueError("expected a JSON object containing M")
        M = decode(data["M"])
        if "N" in data:
            options["N"] = integer(data["N"])
        if "H_B" in data:
            options["H_B"] = decode(data["H_B"])
        if ("X" in data) != ("h" in data):
            raise ValueError("supply X and h together")
        if "X" in data:
            options["certificate"] = Certificate(decode(data["X"]), data["h"])
    else:
        M = sample_matrix(seed)
    if "certificate" not in options:
        options.update(method=args.method, budget=args.budget)
        if args.method == "walk":
            options["seed"] = seed
    elif args.method != "direct":
        raise ValueError("replay and walk cannot be combined")
    output["mode"] = "replay" if "certificate" in options else args.method
    start = perf_counter()
    result = MatrixToIsogeny(M, args.level, **options)
    duration = perf_counter() - start
    marking = result.marking
    output.update(
        ok=True,
        seconds=round(duration, 6),
        N=int(result.N),
        h=result.h,
        blocks=marking.lengths,
        codomain=kg.encode_surface(marking.B).hex() if marking.steps else "product",
    )
    if not args.summary:
        output.update(M=encode(M), H_B=encode(marking.H), **marking.certificate.as_dict())
        output.update(
            F_B=[list(map(int, row)) for row in result.F_B.rows()],
            action=[list(map(int, row)) for row in result.action.rows()],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, help="JSON with M, optional N and H_B, and an optional pair X and h"
    )
    parser.add_argument(
        "--level", type=order, default=D, help="order s, e.g. 4, 2^45, D, 2D or 4D"
    )
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--method", choices=["direct", "walk"], default="direct")
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--summary", action="store_true", help="omit matrices and replay data")
    args = parser.parse_args()
    if args.count < 1 or args.budget < 1 or (args.input and args.count != 1):
        parser.error("require positive count and budget, and one trial for a JSON input")
    failures = 0
    for seed in range(args.seed, args.seed + args.count):
        data = dict(seed=seed, s=int(args.level))
        try:
            trial(args, seed, data)
        except Exception as exc:
            data.update(ok=False, error=type(exc).__name__, detail=str(exc))
            failures += 1
        print(json.dumps(data), flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
