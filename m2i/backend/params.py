"""Fixed experimental parameters for the paper."""

COFACTOR = 19
F = 165
D = 1 << F
P = COFACTOR * D - 1
# If z^2 = a+i, the norm of the radicand is a^2+1. Use the first
# nonsquare in this order, matching the public Rosenhain twist.
TOWER_SHIFT = next(a for a in range(1, 129) if pow(a*a + 1, (P-1)//2, P) == P-1)
FIELD_BITS = P.bit_length()
MODEL_BITS = 6 * FIELD_BITS + 1
MODEL_BYTES = (MODEL_BITS + 7) // 8
