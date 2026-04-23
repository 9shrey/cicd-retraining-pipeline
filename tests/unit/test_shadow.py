"""Unit tests for :mod:`src.deployment.shadow`."""

from __future__ import annotations

import numpy as np
import pytest

from src.deployment.shadow import ShadowEvaluator, ShadowResult


class _FixedModel:
    """Stub model returning a pre-set probability vector for predict_proba."""

    def __init__(self, proba: np.ndarray) -> None:
        self._proba = np.asarray(proba, dtype=float)

    def predict_proba(self, X) -> np.ndarray:
        # Return a (n, 2) array as sklearn classifiers do.
        n = self._proba.size
        return np.column_stack([1 - self._proba, self._proba])


# --------------------------------------------------------------------------- #
# Constructor                                                                  #
# --------------------------------------------------------------------------- #


def test_invalid_threshold_rejected() -> None:
    with pytest.raises(ValueError):
        ShadowEvaluator(_FixedModel([0.5]), _FixedModel([0.5]), threshold=1.5)


def test_invalid_min_agreement_rejected() -> None:
    with pytest.raises(ValueError):
        ShadowEvaluator(_FixedModel([0.5]), _FixedModel([0.5]), min_agreement=2.0)


def test_invalid_max_proba_diff_rejected() -> None:
    with pytest.raises(ValueError):
        ShadowEvaluator(_FixedModel([0.5]), _FixedModel([0.5]), max_proba_diff=-0.1)


# --------------------------------------------------------------------------- #
# Comparison                                                                   #
# --------------------------------------------------------------------------- #


def test_identical_models_pass() -> None:
    p = np.array([0.1, 0.4, 0.6, 0.9])
    ev = ShadowEvaluator(_FixedModel(p), _FixedModel(p))
    champ, result = ev.predict(X=None)
    np.testing.assert_array_equal(champ, p)
    assert result.passed is True
    assert result.agreement_rate == 1.0
    assert result.mean_abs_proba_diff == 0.0


def test_returned_proba_is_champion() -> None:
    champ_p = np.array([0.2, 0.3])
    chal_p = np.array([0.8, 0.7])
    ev = ShadowEvaluator(_FixedModel(champ_p), _FixedModel(chal_p))
    champ_out, _ = ev.predict(X=None)
    np.testing.assert_array_equal(champ_out, champ_p)


def test_disagreement_fails_shadow() -> None:
    champ = np.array([0.1, 0.2, 0.7, 0.8])
    chal = np.array([0.9, 0.8, 0.1, 0.2])  # opposite labels everywhere
    ev = ShadowEvaluator(_FixedModel(champ), _FixedModel(chal))
    _, result = ev.predict(X=None)
    assert result.passed is False
    assert result.agreement_rate == 0.0
    assert any("agreement_rate" in r for r in result.reasons)


def test_large_proba_drift_fails_even_when_labels_agree() -> None:
    # Both models predict label=1 everywhere, but proba diff > 0.10.
    champ = np.array([0.55, 0.6, 0.65, 0.7])
    chal = np.array([0.95, 0.99, 0.98, 0.96])
    ev = ShadowEvaluator(
        _FixedModel(champ), _FixedModel(chal), max_proba_diff=0.10
    )
    _, result = ev.predict(X=None)
    assert result.passed is False
    assert any("mean_abs_proba_diff" in r for r in result.reasons)


def test_shape_mismatch_raises() -> None:
    ev = ShadowEvaluator(_FixedModel([0.1, 0.2]), _FixedModel([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="shape mismatch"):
        ev.predict(X=None)


def test_empty_batch_returns_failed_result() -> None:
    ev = ShadowEvaluator(_FixedModel(np.array([])), _FixedModel(np.array([])))
    _, result = ev.predict(X=None)
    assert result.passed is False
    assert result.n == 0
    assert "empty batch" in result.reasons[0]


def test_shadow_result_is_frozen() -> None:
    r = ShadowResult(
        n=1, agreement_rate=1.0, mean_abs_proba_diff=0.0,
        champion_mean=0.5, challenger_mean=0.5, passed=True,
    )
    with pytest.raises(AttributeError):
        r.passed = False  # type: ignore[misc]
