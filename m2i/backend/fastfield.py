"""Polynomial-basis coefficients in the fixed SageMath field tower."""


def coefficients(x):
    """Return every coefficient of a field element, including high zeros."""
    if hasattr(x, "__iter__"):
        return list(x)
    a = x.polynomial().list()
    return a + [0] * (int(x.parent().degree()) - len(a))
