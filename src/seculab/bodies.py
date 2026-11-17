from dataclasses import dataclass
from typing import Self

import numpy as np


@dataclass
class Orbit:
    mass: float
    pos: np.ndarray
