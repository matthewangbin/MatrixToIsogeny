"""Forward conversion from an integral quaternion matrix on the marked square."""

if not __debug__:
    raise RuntimeError("Run SageMath with assertions enabled")
from .backend.kgseg import D, E, I, O, P, Q, p
from .matrices import (
    CAP,
    Certificate,
    ConversionFailure,
    HamiltonKLPT2,
    action,
    check_certificate,
    decode,
    encode,
    recover_parameters,
    sample_matrix,
)
from .geometry import EvaluateBlocks, ModelFromBlocks
from .conversion import MatrixToIsogeny

__all__ = [
    "D",
    "E",
    "I",
    "O",
    "P",
    "Q",
    "p",
    "CAP",
    "Certificate",
    "ConversionFailure",
    "HamiltonKLPT2",
    "action",
    "check_certificate",
    "decode",
    "encode",
    "recover_parameters",
    "sample_matrix",
    "EvaluateBlocks",
    "ModelFromBlocks",
    "MatrixToIsogeny",
]
