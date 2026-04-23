"""AWS SageMaker compute backend.

Implementation strategy
-----------------------
* Upload ``train.parquet`` and ``val.parquet`` to a per-job S3 prefix.
* Submit a SageMaker Training Job in script mode pointing at the in-tree
  trainer entrypoint (``src/training/trainer.py``).
* Poll ``DescribeTrainingJob`` until terminal state.
* Download the resulting ``model.tar.gz`` and extract ``model.joblib`` +
  ``metrics.json`` into the job's ``output_dir``.

Production guidelines
---------------------
* Auth via OIDC-issued, short-lived role assumption (no long-lived keys).
* The execution role must allow read on the input S3 prefix and write on the
  output prefix; nothing more.
* Costs are dominated by ``InstanceCount * InstanceType`` — keep the default
  to a single ``ml.m5.large`` for the reference impl.

Testability
-----------
``boto3`` is imported lazily inside the constructor so the module can be
imported in environments without it (CI matrix). All AWS interactions go
through two thin clients (:attr:`~SageMakerBackend._sm`,
:attr:`~SageMakerBackend._s3`) which tests replace via the
``sagemaker_client`` / ``s3_client`` constructor kwargs.
"""

from __future__ import annotations

import json
import os
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

from src.training.backends.base import RunResult, TrainingJob

DEFAULT_INSTANCE_TYPE = "ml.m5.large"
DEFAULT_FRAMEWORK_IMAGE = (
    "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1"
)
DEFAULT_MAX_RUNTIME_S = 60 * 60
TERMINAL_STATES = {"Completed", "Failed", "Stopped"}
SUCCESS_STATE = "Completed"


@dataclass(frozen=True, slots=True)
class SageMakerConfig:
    """Compute / IAM / network configuration for a SageMaker Training Job."""

    role_arn: str
    bucket: str
    region: str = "us-east-1"
    image_uri: str = DEFAULT_FRAMEWORK_IMAGE
    instance_type: str = DEFAULT_INSTANCE_TYPE
    instance_count: int = 1
    volume_size_gb: int = 30
    max_runtime_seconds: int = DEFAULT_MAX_RUNTIME_S
    key_prefix: str = "mlops-retraining"
    poll_interval_seconds: float = 15.0


class SageMakerError(RuntimeError):
    """Raised on any non-recoverable SageMaker job failure."""


class SageMakerBackend:
    """Submit training to AWS SageMaker and download the resulting artifact."""

    def __init__(
        self,
        config: SageMakerConfig | None = None,
        *,
        sagemaker_client: Any | None = None,
        s3_client: Any | None = None,
    ) -> None:
        self._config = config
        # Clients are constructed lazily inside :meth:`submit` when not
        # injected. This keeps construction cheap and side-effect-free so the
        # class is importable / instantiable without AWS credentials, a
        # configured region, or even boto3 installed.
        self._sm = sagemaker_client
        self._s3 = s3_client

    def _ensure_clients(self) -> None:
        if self._sm is not None and self._s3 is not None:
            return
        try:
            import boto3  # local import keeps boto3 optional for non-AWS envs
        except ImportError as exc:  # pragma: no cover - exercised via env
            raise SageMakerError(
                "boto3 is required for SageMakerBackend; install it or "
                "pass sagemaker_client + s3_client explicitly."
            ) from exc
        region = self._config.region if self._config else None
        if self._sm is None:
            self._sm = boto3.client("sagemaker", region_name=region)
        if self._s3 is None:
            self._s3 = boto3.client("s3", region_name=region)

    # ----- protocol entrypoint ------------------------------------------- #

    def submit(self, job: TrainingJob) -> RunResult:
        if self._config is None:
            raise SageMakerError(
                "SageMakerBackend requires a SageMakerConfig (role_arn, bucket, ...)"
            )
        self._ensure_clients()
        cfg = self._config
        job_name = self._job_name(job)

        input_uri = self._upload_inputs(job, job_name=job_name)
        output_uri = f"s3://{cfg.bucket}/{cfg.key_prefix}/jobs/{job_name}/output/"

        request = self._build_request(
            job=job, job_name=job_name, input_uri=input_uri, output_uri=output_uri
        )
        self._sm.create_training_job(**request)
        status = self._wait_for_completion(job_name)
        if status != SUCCESS_STATE:
            raise SageMakerError(
                f"SageMaker training job {job_name!r} ended in state {status!r}"
            )

        model_path, metrics = self._fetch_artifacts(
            job_name=job_name, output_uri=output_uri, output_dir=job.output_dir
        )
        return RunResult(
            model_path=model_path,
            metrics=metrics,
            run_id=job_name,
            extra={
                "backend": "sagemaker",
                "instance_type": cfg.instance_type,
                "region": cfg.region,
            },
        )

    # ----- helpers ------------------------------------------------------- #

    @staticmethod
    def _job_name(job: TrainingJob) -> str:
        # SageMaker job names: ASCII letters / digits / hyphens, max 63 chars.
        ts = int(time.time())
        safe = "".join(c if c.isalnum() else "-" for c in job.run_name)
        name = f"{safe}-{ts}"
        return name[:63]

    def _upload_inputs(self, job: TrainingJob, *, job_name: str) -> str:
        cfg = self._config
        assert cfg is not None
        prefix = f"{cfg.key_prefix}/jobs/{job_name}/input"
        for local in (job.train_path, job.val_path):
            if not local.exists():
                raise FileNotFoundError(f"input not found: {local}")
            key = f"{prefix}/{local.name}"
            self._s3.upload_file(str(local), cfg.bucket, key)
        return f"s3://{cfg.bucket}/{prefix}/"

    def _build_request(
        self,
        *,
        job: TrainingJob,
        job_name: str,
        input_uri: str,
        output_uri: str,
    ) -> dict[str, Any]:
        cfg = self._config
        assert cfg is not None
        hyperparams = {
            "seed": str(int(job.seed)),
            **{k: str(v) for k, v in dict(job.params).items()},
        }
        return {
            "TrainingJobName": job_name,
            "RoleArn": cfg.role_arn,
            "AlgorithmSpecification": {
                "TrainingImage": cfg.image_uri,
                "TrainingInputMode": "File",
            },
            "HyperParameters": hyperparams,
            "InputDataConfig": [
                {
                    "ChannelName": "training",
                    "DataSource": {
                        "S3DataSource": {
                            "S3DataType": "S3Prefix",
                            "S3Uri": input_uri,
                            "S3DataDistributionType": "FullyReplicated",
                        }
                    },
                    "ContentType": "application/x-parquet",
                }
            ],
            "OutputDataConfig": {"S3OutputPath": output_uri},
            "ResourceConfig": {
                "InstanceType": cfg.instance_type,
                "InstanceCount": cfg.instance_count,
                "VolumeSizeInGB": cfg.volume_size_gb,
            },
            "StoppingCondition": {"MaxRuntimeInSeconds": cfg.max_runtime_seconds},
        }

    def _wait_for_completion(self, job_name: str) -> str:
        cfg = self._config
        assert cfg is not None
        while True:
            resp = self._sm.describe_training_job(TrainingJobName=job_name)
            status = resp.get("TrainingJobStatus", "Unknown")
            if status in TERMINAL_STATES:
                return status
            time.sleep(cfg.poll_interval_seconds)

    def _fetch_artifacts(
        self,
        *,
        job_name: str,
        output_uri: str,
        output_dir: Path,
    ) -> tuple[Path, dict[str, float]]:
        output_dir.mkdir(parents=True, exist_ok=True)

        # SageMaker writes <output_uri>/<job_name>/output/model.tar.gz
        parsed = urlparse(output_uri)
        bucket = parsed.netloc
        prefix = parsed.path.lstrip("/").rstrip("/")
        key = f"{prefix}/{job_name}/output/model.tar.gz"

        local_tar = output_dir / "model.tar.gz"
        self._s3.download_file(bucket, key, str(local_tar))

        with tarfile.open(local_tar, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and not _unsafe(m.name)]
            for member in members:
                tf.extract(member, output_dir)
        local_tar.unlink(missing_ok=True)

        model_path = output_dir / "model.joblib"
        if not model_path.exists():
            raise SageMakerError(
                f"model.joblib missing from artifact for job {job_name!r}"
            )

        metrics: dict[str, float] = {}
        metrics_file = output_dir / "metrics.json"
        if metrics_file.exists():
            payload = json.loads(metrics_file.read_text(encoding="utf-8"))
            raw = payload.get("metrics", payload)
            metrics = {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
        return model_path, metrics


def _unsafe(name: str) -> bool:
    """Reject tar entries that would escape the destination directory."""
    # Check the *raw* path components first — normpath would collapse
    # benign-looking patterns like 'ok/../bad.txt' down to 'bad.txt'.
    raw_parts = name.replace("\\", "/").split("/")
    if any(part == ".." for part in raw_parts):
        return True
    norm = os.path.normpath(name)
    return norm.startswith("..") or os.path.isabs(norm)
