"""Unit tests for :mod:`src.alerting`."""

from __future__ import annotations

from typing import Iterator

import pytest

from src.alerting import (
    HTTPRequest,
    HTTPResponse,
    HTTPTransport,
    Notifier,
    PagerDutyAlerter,
    SlackAlerter,
)


# --------------------------------------------------------------------------- #
# Stubs                                                                        #
# --------------------------------------------------------------------------- #


class _RecorderSend:
    """Capture HTTPRequests; replay scripted responses."""

    def __init__(self, responses: list[HTTPResponse | Exception] | None = None) -> None:
        self.calls: list[HTTPRequest] = []
        self._iter: Iterator[HTTPResponse | Exception] = iter(
            responses if responses is not None else [HTTPResponse(status_code=200)]
        )

    def __call__(self, req: HTTPRequest) -> HTTPResponse:
        self.calls.append(req)
        try:
            r = next(self._iter)
        except StopIteration:  # default to 200
            return HTTPResponse(status_code=200)
        if isinstance(r, Exception):
            raise r
        return r


def _transport(send: _RecorderSend, **kw) -> HTTPTransport:
    kw.setdefault("backoff_seconds", 0.0)
    return HTTPTransport(send=send, sleep=lambda _t: None, **kw)


# --------------------------------------------------------------------------- #
# Transport                                                                    #
# --------------------------------------------------------------------------- #


def test_transport_validates_args() -> None:
    with pytest.raises(ValueError):
        HTTPTransport(max_attempts=0)
    with pytest.raises(ValueError):
        HTTPTransport(timeout=0)


def test_transport_dry_run_does_not_send() -> None:
    send = _RecorderSend()
    t = _transport(send, dry_run=True)
    resp = t.post_json("https://example.test/x", {"k": "v"})
    assert resp.sent is False
    assert resp.status_code == 0
    assert send.calls == []


def test_transport_returns_2xx_on_first_try() -> None:
    send = _RecorderSend([HTTPResponse(status_code=200, body="ok")])
    t = _transport(send)
    resp = t.post_json("https://example.test/x", {"k": "v"})
    assert resp.status_code == 200
    assert len(send.calls) == 1


def test_transport_retries_on_5xx_then_succeeds() -> None:
    send = _RecorderSend(
        [HTTPResponse(status_code=502), HTTPResponse(status_code=200, body="ok")]
    )
    t = _transport(send, max_attempts=3)
    resp = t.post_json("https://example.test/x", {"k": "v"})
    assert resp.status_code == 200
    assert len(send.calls) == 2


def test_transport_returns_last_failure_after_exhaustion() -> None:
    send = _RecorderSend([HTTPResponse(status_code=500)] * 3)
    t = _transport(send, max_attempts=3)
    resp = t.post_json("https://example.test/x", {"k": "v"})
    assert resp.status_code == 500
    assert len(send.calls) == 3


def test_transport_re_raises_after_all_attempts_raise() -> None:
    send = _RecorderSend([RuntimeError("boom")] * 3)
    t = _transport(send, max_attempts=3)
    with pytest.raises(RuntimeError, match="boom"):
        t.post_json("https://example.test/x", {})


# --------------------------------------------------------------------------- #
# Slack                                                                        #
# --------------------------------------------------------------------------- #


def test_slack_skips_when_env_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    send = _RecorderSend()
    alerter = SlackAlerter(transport=_transport(send))
    resp = alerter.send("hi", severity="info")
    assert resp.sent is False
    assert send.calls == []


def test_slack_posts_payload_with_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.example/test")
    send = _RecorderSend([HTTPResponse(status_code=200)])
    alerter = SlackAlerter(transport=_transport(send))

    resp = alerter.send(
        "Drift detected",
        severity="warning",
        fields={"psi": "0.34", "feature": "age"},
        runbook_url="https://runbook.example/drift",
    )
    assert resp.status_code == 200
    assert len(send.calls) == 1
    body = send.calls[0].json_body
    assert body is not None
    assert body["text"] == "Drift detected"
    block_types = [b["type"] for b in body["blocks"]]
    assert block_types == ["header", "section", "actions"]


def test_slack_critical_uses_rotating_light(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.example/test")
    send = _RecorderSend([HTTPResponse(status_code=200)])
    SlackAlerter(transport=_transport(send)).send("Outage", severity="critical")
    body = send.calls[0].json_body
    assert ":rotating_light:" in body["blocks"][0]["text"]["text"]


# --------------------------------------------------------------------------- #
# PagerDuty                                                                    #
# --------------------------------------------------------------------------- #


def test_pagerduty_skips_when_env_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PAGERDUTY_ROUTING_KEY", raising=False)
    send = _RecorderSend()
    alerter = PagerDutyAlerter(transport=_transport(send))
    resp = alerter.trigger(
        summary="x", severity="critical", source="test", dedup_key="k"
    )
    assert resp.sent is False
    assert send.calls == []


def test_pagerduty_trigger_sends_events_v2_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PAGERDUTY_ROUTING_KEY", "rk-123")
    send = _RecorderSend([HTTPResponse(status_code=202)])
    alerter = PagerDutyAlerter(transport=_transport(send))

    alerter.trigger(
        summary="canary aborted",
        severity="critical",
        source="rollout",
        dedup_key="canary-2026-04-23",
        custom_details={"step": "25%"},
    )
    body = send.calls[0].json_body
    assert body["routing_key"] == "rk-123"
    assert body["event_action"] == "trigger"
    assert body["dedup_key"] == "canary-2026-04-23"
    assert body["payload"]["severity"] == "critical"
    assert body["payload"]["custom_details"] == {"step": "25%"}


def test_pagerduty_resolve_omits_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PAGERDUTY_ROUTING_KEY", "rk-123")
    send = _RecorderSend([HTTPResponse(status_code=202)])
    PagerDutyAlerter(transport=_transport(send)).resolve(dedup_key="k")
    body = send.calls[0].json_body
    assert body["event_action"] == "resolve"
    assert "payload" not in body


# --------------------------------------------------------------------------- #
# Notifier routing                                                             #
# --------------------------------------------------------------------------- #


@pytest.fixture
def notifier_with_recorders(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Notifier, _RecorderSend, _RecorderSend]:
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.example/test")
    monkeypatch.setenv("PAGERDUTY_ROUTING_KEY", "rk-123")
    slack_send = _RecorderSend([HTTPResponse(status_code=200)] * 5)
    pd_send = _RecorderSend([HTTPResponse(status_code=202)] * 5)
    notifier = Notifier(
        slack=SlackAlerter(transport=_transport(slack_send)),
        pagerduty=PagerDutyAlerter(transport=_transport(pd_send)),
    )
    return notifier, slack_send, pd_send


def test_notify_info_only_pings_slack(
    notifier_with_recorders: tuple[Notifier, _RecorderSend, _RecorderSend],
) -> None:
    n, slack, pd = notifier_with_recorders
    res = n.notify(title="x", severity="info", dedup_key="k")
    assert len(slack.calls) == 1
    assert len(pd.calls) == 0
    assert "pagerduty" in res.skipped


def test_notify_warning_only_pings_slack(
    notifier_with_recorders: tuple[Notifier, _RecorderSend, _RecorderSend],
) -> None:
    n, slack, pd = notifier_with_recorders
    n.notify(title="x", severity="warning", dedup_key="k")
    assert len(slack.calls) == 1
    assert len(pd.calls) == 0


def test_notify_critical_pages_both(
    notifier_with_recorders: tuple[Notifier, _RecorderSend, _RecorderSend],
) -> None:
    n, slack, pd = notifier_with_recorders
    res = n.notify(title="outage", severity="critical", dedup_key="k1")
    assert len(slack.calls) == 1
    assert len(pd.calls) == 1
    assert res.skipped == ()
    assert pd.calls[0].json_body["dedup_key"] == "k1"


def test_notify_unknown_severity_raises(
    notifier_with_recorders: tuple[Notifier, _RecorderSend, _RecorderSend],
) -> None:
    n, *_ = notifier_with_recorders
    with pytest.raises(ValueError, match="severity"):
        n.notify(title="x", severity="emergency", dedup_key="k")  # type: ignore[arg-type]


def test_notifier_resolve_calls_pagerduty(
    notifier_with_recorders: tuple[Notifier, _RecorderSend, _RecorderSend],
) -> None:
    n, _, pd = notifier_with_recorders
    n.resolve(dedup_key="k1")
    assert pd.calls[0].json_body["event_action"] == "resolve"
