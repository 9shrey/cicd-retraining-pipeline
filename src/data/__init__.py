"""Data package: schema, loaders, splitters, hashing, reference snapshotter."""

from src.data.hashing import dataset_hash
from src.data.loaders import load_adult, load_partition, save_partition
from src.data.schema import (
    ADULT_CATEGORICAL,
    ADULT_FEATURES,
    ADULT_NUMERIC,
    ADULT_RAW_SCHEMA,
    TARGET_COLUMN,
    validate,
)
from src.data.splitters import Splits, make_splits

__all__ = [
    "ADULT_CATEGORICAL",
    "ADULT_FEATURES",
    "ADULT_NUMERIC",
    "ADULT_RAW_SCHEMA",
    "Splits",
    "TARGET_COLUMN",
    "dataset_hash",
    "load_adult",
    "load_partition",
    "make_splits",
    "save_partition",
    "validate",
]

