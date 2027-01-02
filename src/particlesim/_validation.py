import numpy as np
from typing import TypeAlias

Numeric: TypeAlias = int | float | np.integer | np.floating


# Define some numeric check
def isnumeric(value):
    """Return whether a value is one of the supported numeric scalar types.

    Parameters:
        value (object): Value to check.

    Returns:
        bool: Whether value is numeric.
    """
    return isinstance(value, Numeric)


# Define some valid vector check method
def valid_3d_vector(vector):
    """Validate and copy a numeric 3D vector.

    Parameters:
        vector (array-like): Vector to validate; must have shape (3,).

    Returns:
        np.ndarray: Copy of the validated vector.
    """
    try:
        vector = np.asarray(vector)
    except:
        raise TypeError(
            f"Invalid type to be interpreted as 3D vector, got {type(vector)}."
        )

    if vector.shape != (3,):
        raise ValueError(f"Expected 1D vector with shape (3,), got {vector.shape}.")

    if not issubclass(vector.dtype.type, Numeric):
        raise TypeError(f"Expected a numeric vector, got {vector.dtype}.")

    return vector.copy().astype(np.float64)
