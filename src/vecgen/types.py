"""Shared type aliases for vecgen."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal, Union

import numpy as np
import numpy.typing as npt
import pandas as pd

# Primary supported tabular/array data containers (FR-1)
NDArrayAny = npt.NDArray[Any]
BoolArray = npt.NDArray[np.bool_]
DataType = Union[pd.DataFrame, pd.Series, NDArrayAny]

# Column identifiers (string name for DataFrame, integer index for 2D ndarray)
ColRef = Union[str, int]

# Conditional rule formats (FR-3)
MaskType = Union[pd.Series, BoolArray, Sequence[bool]]
RuleCallable = Callable[[Any], MaskType]
RuleType = Union[MaskType, RuleCallable, str]

# Target value formats for assignments (FR-4)
ScalarType = Union[int, float, str, bool, None, np.generic]
ValueCallable = Callable[[Any], Any]
ValueType = Union[ScalarType, pd.Series, NDArrayAny, Sequence[Any], ValueCallable]

# Reproducibility seed inputs (NFR-2)
SeedType = Union[int, np.random.Generator, np.random.SeedSequence, None]

# Supported distribution names (FR-5)
DistName = Literal["uniform", "normal", "lognormal", "exponential", "randint"]