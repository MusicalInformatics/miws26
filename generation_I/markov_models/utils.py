from abc import ABC, abstractmethod
import logging
import os

from typing import List, Tuple, Union, Optional

import numpy as np
import warnings

warnings.filterwarnings("ignore")

LOGGER = logging.getLogger(__name__)


QUANTIZED_DURATIONS = np.array(
    [
        2,
        1,
        0.75,
        0.5,
        0.25,
    ]
)
QUANTIZED_DURATIONS.sort()


def find_nearest(array: np.ndarray, value: float) -> np.ndarray:
    """
    From https://stackoverflow.com/a/26026189
    """
    idx = np.clip(np.searchsorted(array, value, side="left"), 0, len(array) - 1)
    idx = idx - (np.abs(value - array[idx - 1]) < np.abs(value - array[idx]))
    return idx


def get_indices_cartesian_product(
    elem: Union[List[Tuple], np.ndarray],
    cartesian_product: np.ndarray,
) -> np.ndarray:
    # Convert elem to a numpy array for vectorized comparison
    elem_array = np.array(elem)

    # Find indices where all elements match
    indices = np.where((cartesian_product[:, None] == elem_array).all(-1))[1]

    return indices.astype(np.int32)
