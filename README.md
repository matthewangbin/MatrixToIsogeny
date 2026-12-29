# MatrixToIsogeny

SageMath 10.8 reference implementation for *Shorter Isogeny Chains from E₀² and Evaluation of Polarized Isogenies from Matrices*.

Given an integral quaternion matrix `M` on the marked product E₀², the program computes a model of the codomain and the signed action of the **original** isogeny on a requested torsion basis. For an arbitrary point, the program retains the auxiliary chain and accepts a lift supplied by the caller.

The fixed experimental instance uses `p = 19·2^165 − 1`, `D = 2^165` and `E₀ : y² = x³ + x`. All required arithmetic modules are included. SageMath 10.8 supplies the dependencies.

## Quick start

Run these commands at the repository root in an activated **SageMath 10.8** environment. The interpreter must provide `sage.all`. Keep assertions enabled. With a standalone Sage distribution, replace `python` below by `sage -python` if your distribution provides that launcher.

```sh
python -c "from sage.env import SAGE_VERSION; print(SAGE_VERSION)"
python -m unittest -v tests.test_forward tests.test_io
sage demo.sage
```

The demo generates a non-product input, prints the actual genus-two curve, and evaluates the map on the first basis point. For an interactive session run `sage`, then enter

```python
load("MatrixToIsogeny.sage")
M = sample_matrix(20261229)
N, H = recover_parameters(M)
phi = MatrixToIsogeny(M, 4*D, N=N, H_B=H)
print(phi.B)
print(phi.h, phi.marking.lengths)
print(phi.F_B)
print(phi.action)
print(phi.torsion([1, 0, 0, 0]))
print(phi.image([1, 0, 0, 0]))
```

The only required input is `M`. The two optional keywords `N` and `H_B` let you compare a known reduced degree or polarization with the values recovered from `M`. A mismatch raises `ValueError` before the search, certificate replay or reuse of a stored marking. Omit both keywords for a matrix alone.

The order argument is the **actual order** `s` dividing `4*D`. For example, pass `4` for four-torsion. Coordinates are ordered as `(u1,u2,v1,v2)`, meaning the point `(u1 R1 + v1 R2, u2 R1 + v2 R2)` at the requested level. The four columns of `phi.action` are expressed in the public basis of the codomain. For the identity polarization the codomain is the pair of elliptic curves.

## Run a supplied matrix

```sh
python -m m2i --input examples/input.json --level 4D > result.json
python -m m2i --input result.json --level D --summary
```

The first command reads the example matrix. The second recomputes the output at level `D` using the same auxiliary chain certificate. The new level is specified by `--level`, which defaults to `D`.

A full record is a JSON object. Use a reader that preserves arbitrary-precision integers.

- `M` is required. It is a two-by-two array of four-tuples of integers in the ordered basis $1, i, (i+j)/2, (1+ij)/2$.
- `N` is an optional integer. `H_B` is an optional matrix with the same encoding as `M`. The program checks each supplied value against `M`. Older full records without `H_B` remain valid.
- `X` and `h` must appear together. With both fields present, the program checks the certificate and recomputes the geometric data. The saved `s`, `F_B`, `action` and curve encoding are outputs of the previous run and are ignored on input.

A successful full record includes `H_B`, the certificate, the marking matrix `F_B`, the torsion matrix `action` and the canonical 128-byte model encoding in hexadecimal (or `product`). The `--summary` flag omits the matrices, so a summary cannot be used for replay. To work with actual points and maps, use the in-memory API. Full records contain the input matrix and should only be used with test data.

## Match the algorithms to the code

| Paper | Implementation | Role |
|---|---|---|
| Algorithm 1 | [ker_to_mat](m2i/backend/kgseg.py) | Turn a free, isotropic kernel in product coordinates into the block matrix |
| Algorithm 2 | [HamiltonKLPT2](m2i/matrices.py) with [method="walk"](m2i/walk.py) | Run the Section 3 construction with explicit finite budgets |
| Algorithm 3 | [EvaluateBlocks](m2i/geometry.py) | Evaluate the signed chain and retain its final isomorphism |
| Algorithm 4 | [ModelFromBlocks](m2i/geometry.py) | Obtain the model and marking from a known polarization |
| Algorithm 5 | [RecoverTorsionMatrix](m2i/backend/recovery.py) | Recover missing columns using elliptic projections |
| Algorithm 6 | [MatrixToIsogeny](m2i/conversion.py) | Compute the original map and its torsion action |
| Section 6 | [connect_square](m2i/backend/hamilton_square.py) | Default bounded direct search |

The default direct search omits the preliminary walk, allows more frames and residual representations, and caps the exponent at 423. In this mode `budget` counts marks. For the walk variant it counts trials. The walk mode uses Sage primality proofs, integer `b` (default 2), a lazy walk of length 1 and cutoffs `Z1=Z2=8`. The implementation uses one shortest row from the Hamilton unit orbit and one vector per sign in the enumeration. The chosen finite budgets have no theoretical success guarantee. An exhausted budget raises `ConversionFailure`. Check failures stop the computation, and the CLI records failures with `ok=false` and exits nonzero.

```python
# Reuse one marking for another map with the same H and s.
psi = MatrixToIsogeny(2*M, 4*D, marking=phi.marking)
assert psi.action == 2*phi.action

# Separate the search from the geometric conversion.
cert = HamiltonKLPT2(H)
assert check_certificate(H, cert.X, cert.h).h == cert.h
phi2 = MatrixToIsogeny(M, D, certificate=cert)
```

A certificate satisfies $X^*H X=2^h I_2$. Geometric evaluation also needs free block kernels, supported Jacobian boundaries, successful projections and consistent signs. The output is tied to the chosen identification of the codomain. The method `phi.evaluate_from_lift(point, T)` requires $[2^{h+1}]T=\mathrm{point}$, component by component. The extra factor two handles half-integral order generators. The caller supplies any extension and embedding. Constructing general lifts can be very expensive. Torsion evaluation via `phi.image` uses the stored action instead.

## Reproduce the checks

```sh
python -m tests.geometry
python -m tests.levels
python -m m2i --seed 20261229 --count 10 --level 4D --summary > checks.jsonl
```

The unit tests cover the product branch, half-integral entries, the walk fixtures and a length-417 certificate rejected before geometry. The input tests check claimed values of `N` and `H_B`, incomplete certificates and replay at a different level. The geometry test uses a point of order 19 to exercise the lift rule.

By default, `tests.levels` uses the first seed to compare the curve encoding, the marking and the original action at orders 4, D, 2D and 4D. To check every positive divisor of 4D, run `python -m tests.levels --all-levels`. This slow test evaluates one reference at 4D and replays its certificate at all 167 smaller orders. Use `--seed` to choose a different input.

In the SageMath 10.8 run reported in Section 6, all ten direct conversions completed with six blocks. The observed lengths were 409, 410, 414, 408, 406, 409, 414, 409, 407 and 408. The mean was 409.4. Each conversion checked the pairing identities and evaluated the retained signed auxiliary map on four basis points. These observations concern one parameter and sample distribution. They do not establish the heuristic length bound or a general success rate. Timing in the CLI includes the conversion and its consistency checks, excluding imports, test-input generation and JSON serialization.

## Code origins

The conversion API, walk driver and regression suite are organized for this paper. The arithmetic in [m2i/backend](m2i/backend) reuses the authors' [SQIsignD2 SageMath code](https://github.com/matthewangbin/SQIsignD2/tree/4e1e2fcb31d6df5a3ad35cdebbf680763db468a6/sage). In particular, the projection and compatible lift routines in `recovery.py` are adapted from `sigma_realize.py`. The geometry uses the theta formulas cited in [Dartois, equations (20)–(25)](https://arxiv.org/abs/2407.15492). The [qt-KLPT² paper](https://lirias.kuleuven.be/retrieve/8158d1df-d315-4c5d-95ac-e2d80645211c) provides the comparison for the square starting surface. Its implementation is not required.

This repository is research code for forward evaluation given a marked matrix. It is not a signature implementation and makes no constant-time guarantee.
