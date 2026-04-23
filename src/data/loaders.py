"""Dataset loaders.

- :func:`load_adult`     — fetch the UCI Adult dataset, validate, return DataFrame.
                           Caches the raw CSV under ``cache_dir`` for offline reuse.
- :func:`load_partition` — read a parquet partition (reference / incoming) from disk.
- :func:`save_partition` — write a parquet partition atomically (tmp + rename).

Network access happens only inside :func:`load_adult`; everything else is local I/O.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from src.data.schema import TARGET_COLUMN, validate

ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

# Column names per UCI documentation; the file ships without a header.
_ADULT_RAW_COLUMNS: tuple[str, ...] = (
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urlretrieve(url, tmp)  # noqa: S310 — fixed UCI URL, intentional
    tmp.replace(dest)


def _read_adult_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        names=_ADULT_RAW_COLUMNS,
        sep=r",\s*",
        engine="python",
        na_values=["?"],
        skipinitialspace=True,
    )
    # Drop rows with any missing value (Adult has ~7% with '?' in workclass /
    # occupation / native_country). Keeps the schema simple for a reference impl.
    df = df.dropna().reset_index(drop=True)

    # Binarise the target: ">50K" → 1 else 0.
    df[TARGET_COLUMN] = (df["income"].str.strip() == ">50K").astype(int)
    df = df.drop(columns=["income"])
    return df


def load_adult(cache_dir: Path | str = "data/raw", *, force_download: bool = False) -> pd.DataFrame:
    """Return the validated UCI Adult dataset as a DataFrame.

    The raw CSV is cached at ``<cache_dir>/adult.data`` after first download.
    Subsequent calls are offline.

    Parameters
    ----------
    cache_dir
        Directory where the raw CSV is stored.
    force_download
        If ``True``, always re-fetch even when the cache exists.

    Returns
    -------
    DataFrame
        Schema-validated frame with binary :data:`TARGET_COLUMN`.
    """
    cache = Path(cache_dir) / "adult.data"
    if force_download or not cache.exists():
        _download(ADULT_URL, cache)
    return validate(_read_adult_csv(cache))


def load_partition(path: Path | str) -> pd.DataFrame:
    """Read a parquet partition from disk and validate against the schema."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"partition not found: {p}")
    return validate(pd.read_parquet(p))


def save_partition(df: pd.DataFrame, path: Path | str) -> Path:
    """Atomically write ``df`` as parquet to ``path``.

    Writes to a sibling ``.tmp`` file first then renames so readers never see
    a half-written file.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        df.to_parquet(tmp, index=False)
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target
