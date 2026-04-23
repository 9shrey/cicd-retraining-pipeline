"""Static validation tests for infra manifests.

These don't require kubectl, helm, or terraform to be installed. They:
  * Parse every YAML doc in infra/kubernetes/ and infra/docker-compose.yml
    to catch typos and indentation bugs.
  * Validate required fields and security baselines (non-root, RO root FS,
    dropped capabilities, probes wired up).
  * Validate the Grafana dashboard JSON is well-formed and references the
    metrics our middleware actually emits.
  * Spot-check the Terraform module for the IAM least-privilege guarantees.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

INFRA = Path(__file__).resolve().parents[2] / "infra"


def _load_all(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [d for d in yaml.safe_load_all(fh) if d is not None]


# --------------------------------------------------------------------------- #
# docker-compose                                                              #
# --------------------------------------------------------------------------- #


def test_docker_compose_parses_and_has_expected_services() -> None:
    doc = yaml.safe_load((INFRA / "docker-compose.yml").read_text(encoding="utf-8"))
    assert doc["name"] == "mlops-local"
    assert set(doc["services"]) == {
        "serving",
        "minio",
        "mlflow",
        "prometheus",
        "grafana",
    }
    # Serving must be reachable on 8000.
    ports = doc["services"]["serving"]["ports"]
    assert any(p.startswith("8000:") for p in ports)


# --------------------------------------------------------------------------- #
# kubernetes manifests                                                        #
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def k8s_docs() -> list[dict]:
    docs: list[dict] = []
    for f in sorted((INFRA / "kubernetes").glob("*.yaml")):
        docs.extend(_load_all(f))
    return docs


def _by_kind(docs: list[dict], kind: str) -> list[dict]:
    return [d for d in docs if d.get("kind") == kind]


def test_k8s_namespace_enforces_restricted_psa(k8s_docs: list[dict]) -> None:
    ns = _by_kind(k8s_docs, "Namespace")
    assert len(ns) == 1
    labels = ns[0]["metadata"]["labels"]
    assert labels["pod-security.kubernetes.io/enforce"] == "restricted"


def test_k8s_deployment_security_baseline(k8s_docs: list[dict]) -> None:
    dep = _by_kind(k8s_docs, "Deployment")[0]
    pod = dep["spec"]["template"]["spec"]
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    assert pod["automountServiceAccountToken"] is False

    container = pod["containers"][0]
    sec = container["securityContext"]
    assert sec["allowPrivilegeEscalation"] is False
    assert sec["readOnlyRootFilesystem"] is True
    assert sec["capabilities"]["drop"] == ["ALL"]

    # Probes must all be present.
    for probe in ("livenessProbe", "readinessProbe", "startupProbe"):
        assert probe in container, f"missing {probe}"

    # Resource limits set (no unbounded pods).
    assert "limits" in container["resources"]
    assert "requests" in container["resources"]


def test_k8s_pdb_protects_at_least_two(k8s_docs: list[dict]) -> None:
    pdb = _by_kind(k8s_docs, "PodDisruptionBudget")[0]
    assert pdb["spec"]["minAvailable"] == 2


def test_k8s_default_deny_networkpolicy_exists(k8s_docs: list[dict]) -> None:
    nps = _by_kind(k8s_docs, "NetworkPolicy")
    names = {np["metadata"]["name"] for np in nps}
    assert "default-deny" in names
    deny = next(np for np in nps if np["metadata"]["name"] == "default-deny")
    assert set(deny["spec"]["policyTypes"]) == {"Ingress", "Egress"}
    assert deny["spec"]["podSelector"] == {}


def test_k8s_egress_blocks_rfc1918(k8s_docs: list[dict]) -> None:
    """Serving egress to the internet must except private CIDRs.

    This guards against accidentally allowing pod-to-pod cluster-internal
    egress through the broad 0.0.0.0/0 rule used for Slack / PagerDuty.
    """
    nps = _by_kind(k8s_docs, "NetworkPolicy")
    egress = next(np for np in nps if np["metadata"]["name"] == "serving-egress")
    rules = egress["spec"]["egress"]
    internet = next(
        r for r in rules
        if any("ipBlock" in to and to["ipBlock"]["cidr"] == "0.0.0.0/0" for to in r["to"])
    )
    excepts = internet["to"][0]["ipBlock"]["except"]
    assert "10.0.0.0/8" in excepts
    assert "172.16.0.0/12" in excepts
    assert "192.168.0.0/16" in excepts


# --------------------------------------------------------------------------- #
# Helm chart                                                                  #
# --------------------------------------------------------------------------- #


def test_helm_chart_metadata() -> None:
    chart = yaml.safe_load(
        (INFRA / "helm" / "serving" / "Chart.yaml").read_text(encoding="utf-8")
    )
    assert chart["apiVersion"] == "v2"
    assert chart["name"] == "serving"
    assert chart["type"] == "application"


def test_helm_values_have_required_keys() -> None:
    values = yaml.safe_load(
        (INFRA / "helm" / "serving" / "values.yaml").read_text(encoding="utf-8")
    )
    for key in ("image", "replicaCount", "resources", "autoscaling", "pdb", "probes"):
        assert key in values, f"values.yaml missing {key}"
    assert values["autoscaling"]["minReplicas"] >= 2
    assert values["pdb"]["minAvailable"] >= 1


# --------------------------------------------------------------------------- #
# Grafana dashboard                                                           #
# --------------------------------------------------------------------------- #


def test_grafana_dashboard_is_valid_json_and_references_real_metrics() -> None:
    dash = json.loads(
        (INFRA / "grafana" / "dashboards" / "serving.json").read_text(encoding="utf-8")
    )
    exprs = " ".join(t["expr"] for p in dash["panels"] for t in p["targets"])
    # Must reference the metric names emitted by src/serving/middleware.py.
    assert "http_requests_total" in exprs
    assert "http_request_duration_seconds_bucket" in exprs
    assert "predictions_total" in exprs


# --------------------------------------------------------------------------- #
# Terraform                                                                    #
# --------------------------------------------------------------------------- #


def test_terraform_iam_role_pins_to_branch() -> None:
    """The OIDC trust policy must restrict by repo + branch, not just audience."""
    text = (INFRA / "terraform" / "iam_oidc.tf").read_text(encoding="utf-8")
    assert "token.actions.githubusercontent.com:sub" in text
    assert "repo:${var.github_org}/${var.github_repo}:ref:refs/heads/${var.github_branch}" in text


def test_terraform_registry_bucket_is_locked_down() -> None:
    text = (INFRA / "terraform" / "registry.tf").read_text(encoding="utf-8")
    # Block all public access.
    assert "block_public_acls       = true" in text
    assert "restrict_public_buckets = true" in text
    # KMS, not SSE-S3.
    assert 'sse_algorithm     = "aws:kms"' in text
    # Versioning on.
    assert 'status = "Enabled"' in text


def test_terraform_backend_is_unconfigured_in_source() -> None:
    """Backend config must come from -backend-config; never hard-coded."""
    text = (INFRA / "terraform" / "main.tf").read_text(encoding="utf-8")
    assert 'backend "s3" {}' in text
