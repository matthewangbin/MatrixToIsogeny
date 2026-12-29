# Run from the repository root with SageMath 10.8.
load("MatrixToIsogeny.sage")
from sage.all import set_random_seed
set_random_seed(20261229)
M = sample_matrix(20261229)
phi = MatrixToIsogeny(M, 4*D)
print("Reduced degree:", phi.N)
print("Auxiliary length and blocks:", phi.h, phi.marking.lengths)
print("Codomain model:", phi.B)
print("Original action on 4D-torsion:")
print(phi.action)
print("Image of (R1,0) as a signed divisor:", phi.image([1,0,0,0]))
