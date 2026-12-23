"""Label definitions for the image-only age/gender baseline."""

import numpy as np

# Ten ordered age bins for the refined baseline.
AGE_BIN_LABELS = [
    "child_0_12",
    "teen_13_17",
    "young_18_24",
    "adult_25_34",
    "adult_35_44",
    "adult_45_54",
    "senior_55_64",
    "senior_65_74",
    "senior_75_84",
    "senior_85plus",
]
AGE_BIN_EDGES = [0, 12, 17, 24, 34, 44, 54, 64, 74, 84, 120]  # inclusive upper bounds per bin
AGE_BIN_CENTERS = [6.0, 15.0, 21.0, 29.5, 39.5, 49.5, 59.5, 69.5, 79.5, 90.0]

GENDER_LABELS = ["female", "male"]
GENDER_TO_INDEX = {"Female": 0, "Male": 1, "female": 0, "male": 1}
GENDER_TO_NAME = ["female", "male"]


def age_to_bin(age: int) -> int:
    """Map an integer age to one of the ordered age bins."""
    for idx in range(1, len(AGE_BIN_EDGES)):
        if age <= AGE_BIN_EDGES[idx]:
            return idx - 1
    return len(AGE_BIN_LABELS) - 1


def soft_age_target(age: int, sigma_years: float = 3.0) -> np.ndarray:
    """DLDL-style ordinal soft target over the age-bin centers.

    The target is a normalized Gaussian over the bin centers, centered at the
    exact age. Broad bins are represented by their representative center.
    """
    centers = np.asarray(AGE_BIN_CENTERS, dtype=np.float32)
    sigma = float(sigma_years)
    dist = -0.5 * ((float(age) - centers) / sigma) ** 2
    dist = dist - dist.max()
    weights = np.exp(dist)
    weights = weights / weights.sum()
    return weights.astype(np.float32)
