"""Public basis derivation and signed model changes over SageMath."""

from hashlib import shake_256
from .params import FIELD_BITS, P


def coords(elements, root):
    """Express all pairing values relative to the same public root."""
    from .kg_base import log_mu

    return [log_mu(x, root) for x in elements]


def transport(model, pts, inverse=False):
    """Transport signed divisor classes through the Rosenhain change of model."""
    change = model.inverse if inverse else model.evaluate
    return [change(P) for P in pts]


def reference_abscissas(encoded, count):
    """Derive public x-coordinates from the canonical surface encoding."""
    domain = f"SQIsignD2-p{FIELD_BITS}-reference-v1".encode("ascii")
    prefix = shake_256(domain + encoded)
    for i in range(count):
        h = prefix.copy()
        h.update(i.to_bytes(4, "big"))
        b = h.digest(64)
        yield int.from_bytes(b[:32], "big") % P, int.from_bytes(b[32:], "big") % P
