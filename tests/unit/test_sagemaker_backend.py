"""Unit tests for :class:`SageMakerBackend` with fully mocked AWS clients.

No real boto3 calls are made — the SageMaker and S3 clients are simple
in-memory fakes that record every call. We assert on:

* the ``create_training_job`` request shape (image, role, hyperparameters,
  input/output data config, resources, stopping condition);
* the polling loop terminating on a terminal state;
* the model artifact being downloaded, extracted, and validated;
* failure surface: non-Completed job → :class:`SageMakerError`;
* tar-slip protection (entries with ``..``/absolute paths refused).
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from src.data import save_partition
from src.training.backends import SageMakerBackend, SageMakerConfig, TrainingJob
from src.training.backends.sagemaker import SageMakerError, _unsafe


# --------------------------------------------------------------------------- #
# Fakes                                                                        #
# --------------------------------------------------------------------------- #


class _FakeS3:
    def __init__(self) -> None:
        self.uploaded: list[tuple[str, str, str]] = []  # (local, bucket, key)
        self.objects: dict[tuple[str, str], bytes] = {}
        self.downloaded: list[tuple[str, str, str]] = []

    def upload_file(self, local: str, bucket: str, key: str) -> None:
        self.uploaded.append((local, bucket, key))
        self.objects[(bucket, key)] = Path(local).read_bytes()

    def download_file(self, bucket: str, key: str, local: str) -> None:
        self.downloaded.append((bucket, key, local))
        if (bucket, key) not in self.objects:
            raise KeyError(f"missing s3://{bucket}/{key}")
        Path(local).write_bytes(self.objects[(bucket, key)])

    def put(self, bucket: str, key: str, data: bytes) -> None:
        """Test helper: pre-populate an object."""
        self.objects[(bucket, key)] = data


class _FakeSageMaker:
    def __init__(self, *, statuses: list[str]) -> None:
        self.statuses = list(statuses)
        self.created: list[dict[str, Any]] = []
        self.described: list[str] = []

    def create_training_job(self, **kwargs: Any) -> dict[str, Any]:
        self.created.append(kwargs)
        return {"TrainingJobArn": f"arn::{kwargs['TrainingJobName']}"}

    def describe_training_job(self, *, TrainingJobName: str) -> dict[str, Any]:
        self.described.append(TrainingJobName)
        if not self.statuses:
            return {"TrainingJobStatus": "Completed"}
        return {"TrainingJobStatus": self.statuses.pop(0)}


# --------------------------------------------------------------------------- #
# Fixtures                                                                     #
# --------------------------------------------------------------------------- #


@pytest.fixture
def fast_config() -> SageMakerConfig:
    return SageMakerConfig(
        role_arn="arn:aws:iam::123456789012:role/SageMakerExecution",
        bucket="my-bucket",
        region="us-east-1",
        poll_interval_seconds=0.0,  # tests must not actually sleep
    )


@pytest.fixture
def job(adult_like_df: pd.DataFrame, tmp_path: Path) -> TrainingJob:
    train_path = tmp_path / "train.parquet"
    val_path = tmp_path / "val.parquet"
    save_partition(adult_like_df.iloc[:160].copy(), train_path)
    save_partition(adult_like_df.iloc[160:].copy(), val_path)
    return TrainingJob(
        train_path=train_path,
        val_path=val_path,
        output_dir=tmp_path / "out",
        seed=42,
        params={"max_depth": 3},
        run_name="unit_run",
    )


def _seed_artifact(s3: _FakeS3, *, bucket: str, key: str) -> None:
    """Place a tarball at ``bucket/key`` containing model.joblib + metrics.json."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in (
            ("model.joblib", b"\x00fake-joblib-bytes"),
            (
                "metrics.json",
                json.dumps(
                    {"metrics": {"auc": 0.91, "f1": 0.74}, "seed": 42}
                ).encode("utf-8"),
            ),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    s3.put(bucket, key, buf.getvalue())


# --------------------------------------------------------------------------- #
# Submit — happy path                                                          #
# --------------------------------------------------------------------------- #


def test_submit_uploads_inputs_creates_job_and_extracts_model(
    fast_config: SageMakerConfig, job: TrainingJob
) -> None:
    s3 = _FakeS3()
    sm = _FakeSageMaker(statuses=["InProgress", "InProgress", "Completed"])
    fixed_ts = 1_700_000_000
    expected_job_name = f"unit-run-{fixed_ts}"
    output_key = (
        f"mlops-retraining/jobs/{expected_job_name}/output/"
        f"{expected_job_name}/output/model.tar.gz"
    )
    _seed_artifact(s3, bucket="my-bucket", key=output_key)

    backend = SageMakerBackend(fast_config, sagemaker_client=sm, s3_client=s3)
    with patch("src.training.backends.sagemaker.time.sleep"), \
         patch("src.training.backends.sagemaker.time.time", return_value=fixed_ts):
        result = backend.submit(job)

    # 1) Both inputs uploaded under <key_prefix>/jobs/<job_name>/input/.
    assert len(s3.uploaded) == 2
    assert {b for _, b, _ in s3.uploaded} == {"my-bucket"}
    keys = sorted(k for _, _, k in s3.uploaded)
    expected_prefix = f"mlops-retraining/jobs/{expected_job_name}/input/"
    assert all(k.startswith(expected_prefix) for k in keys)
    assert keys == [expected_prefix + "train.parquet", expected_prefix + "val.parquet"]

    # 2) Exactly one create_training_job with the expected shape.
    assert len(sm.created) == 1
    req = sm.created[0]
    assert req["TrainingJobName"] == expected_job_name
    assert req["RoleArn"] == fast_config.role_arn
    assert req["AlgorithmSpecification"]["TrainingImage"] == fast_config.image_uri
    assert req["HyperParameters"] == {"seed": "42", "max_depth": "3"}
    assert req["ResourceConfig"]["InstanceType"] == fast_config.instance_type
    assert req["ResourceConfig"]["InstanceCount"] == 1
    assert req["StoppingCondition"]["MaxRuntimeInSeconds"] == fast_config.max_runtime_seconds
    assert req["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"] == (
        f"s3://my-bucket/{expected_prefix}"
    )
    assert req["OutputDataConfig"]["S3OutputPath"] == (
        f"s3://my-bucket/mlops-retraining/jobs/{expected_job_name}/output/"
    )

    # 3) Polling drained the InProgress states then stopped on Completed.
    assert sm.described == [expected_job_name] * 3

    # 4) Artifact extracted into job.output_dir.
    assert result.model_path == job.output_dir / "model.joblib"
    assert result.model_path.exists()
    assert result.metrics == {"auc": 0.91, "f1": 0.74}
    assert result.run_id == expected_job_name
    assert result.extra["backend"] == "sagemaker"
    assert (job.output_dir / "metrics.json").exists()
    # Tar file is cleaned up after extraction.
    assert not (job.output_dir / "model.tar.gz").exists()


# --------------------------------------------------------------------------- #
# Submit — failure paths                                                       #
# --------------------------------------------------------------------------- #


def test_submit_raises_when_job_fails(
    fast_config: SageMakerConfig, job: TrainingJob
) -> None:
    s3 = _FakeS3()
    sm = _FakeSageMaker(statuses=["InProgress", "Failed"])
    backend = SageMakerBackend(fast_config, sagemaker_client=sm, s3_client=s3)
    with patch("src.training.backends.sagemaker.time.sleep"):
        with pytest.raises(SageMakerError, match="ended in state 'Failed'"):
            backend.submit(job)
    # No artifact ever fetched.
    assert s3.downloaded == []


def test_submit_raises_when_artifact_missing(
    fast_config: SageMakerConfig, job: TrainingJob
) -> None:
    s3 = _FakeS3()
    sm = _FakeSageMaker(statuses=["Completed"])
    backend = SageMakerBackend(fast_config, sagemaker_client=sm, s3_client=s3)
    # No object pre-seeded — download_file will raise KeyError.
    with patch("src.training.backends.sagemaker.time.sleep"):
        with pytest.raises(KeyError):
            backend.submit(job)


def test_submit_raises_when_input_missing(
    fast_config: SageMakerConfig, tmp_path: Path
) -> None:
    bad_job = TrainingJob(
        train_path=tmp_path / "missing.parquet",
        val_path=tmp_path / "also.parquet",
        output_dir=tmp_path / "out",
        seed=0,
        run_name="r",
    )
    backend = SageMakerBackend(
        fast_config, sagemaker_client=_FakeSageMaker(statuses=["Completed"]),
        s3_client=_FakeS3(),
    )
    with pytest.raises(FileNotFoundError):
        backend.submit(bad_job)


def test_submit_without_config_raises(job: TrainingJob) -> None:
    backend = SageMakerBackend(sagemaker_client=object(), s3_client=object())
    with pytest.raises(SageMakerError, match="requires a SageMakerConfig"):
        backend.submit(job)


# --------------------------------------------------------------------------- #
# Tar safety                                                                   #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "name",
    ["../escape.txt", "/etc/passwd", "ok/../bad.txt"],
)
def test_unsafe_rejects_path_traversal(name: str) -> None:
    assert _unsafe(name) is True


@pytest.mark.parametrize("name", ["model.joblib", "subdir/metrics.json"])
def test_unsafe_allows_normal_paths(name: str) -> None:
    assert _unsafe(name) is False
