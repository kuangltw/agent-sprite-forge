"""Local additions: gemini-nano-banana-3 and gemini-omni-1.2-flash through the Gemini Interactions API.

Offline (MockHTTPS). The key goes only to the API host, a refused job is final, and the older generateContent
models keep their upstream behaviour when they are the default.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

import test_media_providers_gemini as upstream
from test_media_providers_common import (KEYS, assert_no_secret, assert_valid_contract, b64png, configure, http,  # noqa: F401
                                         ledger_lines, media_config, media_ledger, media_providers, no_network, png,
                                         project, route_media, run_route)
from test_media_providers_gemini import key  # noqa: F401

URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
FILE_URI = "https://generativelanguage.googleapis.com/v1beta/files/abc:download?alt=media"
IMAGE = ("image", "--prompt-file", "prompt.txt", "--route", "gemini", "--out-dir", "out/x")


def done(**image):
    return 200, {"id": "int-1", "status": "completed", "model": "gemini-nano-banana-3",
                 "output_image": {"type": "image", **image}}


def test_transparent_image_request_and_key_header(project, http, key, capsys):
    http.on("POST", URL, done(data=b64png((40, 40))))
    code, result, err = run_route(capsys, *IMAGE, "--size", "1024x1024", "--transparent")
    assert code == 0, err
    sent, = http.requests
    assert sent.headers["x-goog-api-key"] == KEYS["GEMINI_API_KEY"] and "authorization" not in sent.headers
    body = sent.json()
    assert body["model"] == result["model"] == "gemini-nano-banana-3"
    assert body["response_format"]["background"] == "transparent" and body["response_format"]["image_size"] == "1K"
    assert Path(result["artifact"]).read_bytes() == base64.b64decode(b64png((40, 40)))
    assert KEYS["GEMINI_API_KEY"] not in (project / "out/x/job.json").read_text(encoding="utf-8")


def test_a_redirect_never_carries_the_key(project, http, key, capsys):
    storage = "https://storage.googleapis.example/abc.png?signature=SIGNED"
    http.on("POST", URL, done(uri=FILE_URI))
    http.on("GET", FILE_URI, (302, b"", {"Location": storage}), exact=True)
    http.on("GET", storage, (200, png((40, 40)), {"Content-Type": "image/png"}), exact=True)
    code, _, err = run_route(capsys, *IMAGE)
    assert code == 0, err
    first, second = http.calls("GET")
    assert first.headers["x-goog-api-key"] == KEYS["GEMINI_API_KEY"]
    assert "x-goog-api-key" not in second.headers and "authorization" not in second.headers
    assert "SIGNED" not in (project / "out/x/job.json").read_text(encoding="utf-8")


def test_another_host_gets_no_key(project, http, key, capsys):
    other = "https://cdn.example/abc.png"
    http.on("POST", URL, done(uri=other))
    http.on("GET", other, (200, png((40, 40))), exact=True)
    code, _, err = run_route(capsys, *IMAGE)
    assert code == 0, err
    assert "x-goog-api-key" not in http.calls("GET")[0].headers


def test_a_redirect_to_plain_http_is_refused(project, http, key, capsys):
    http.on("POST", URL, done(uri=FILE_URI))
    http.on("GET", FILE_URI, (302, b"", {"Location": "http://insecure.example/abc.png"}), exact=True)
    code, _, err = run_route(capsys, *IMAGE)
    assert code == 1 and "redirect" in err and len(http.calls("GET")) == 1


def test_a_failed_interaction_is_final(project, http, key, capsys, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", KEYS["XAI_API_KEY"])
    http.on("POST", URL, (200, {"id": "int-1", "status": "failed", "errors": [{"message": "blocked"}]}))
    code, result, err = run_route(capsys, "image", "--prompt-file", "prompt.txt", "--out-dir", "out/x")
    assert code == 1 and result is None and err.startswith("error: api:gemini: failed:")
    assert len(http.requests) == 1  # never retried, never handed to xAI
    assert ledger_lines(project)[-1]["status"] == "failed"


def test_omni_is_the_first_video_route(project, key, capsys):
    code, result, _ = run_route(capsys, "resolve", "--kind", "video")
    assert code == 0 and (result["route"], result["model"]) == ("api:gemini", "gemini-omni-1.2-flash")


def test_omni_job_reference_and_result():
    adapter = media_providers.adapter("gemini")
    job = adapter.read_submit({"id": "int-9", "status": "in_progress"}, "video")
    assert job.id == "int-9"
    record = {"requestId": "int-9", "kind": "video"}
    assert adapter.status({"status": "in_progress"}, record)[0] == "pending"
    state, media = adapter.status({"status": "completed", "output_video": {"type": "video", "uri": FILE_URI}}, record)
    assert state == "done" and media.url == FILE_URI and media.auth
    _, media = adapter.status({"status": "completed", "output_video": {"type": "video", "uri": "https://cdn.example/v.mp4"}},
                              record)
    assert not media.auth  # another host never gets the key


def test_hero_tier_and_its_price(project, http, key, capsys):
    http.on("POST", URL, done(data=b64png((40, 40))))
    code, result, err = run_route(capsys, *IMAGE, "--tier", "hero", "--size", "2048x2048")
    assert code == 0, err
    assert result["model"] == "gemini-nano-banana-3" and result["estimateUsd"] == pytest.approx(0.0504)


def test_the_local_records_are_complete():
    """The checks of the upstream capability and price tests that do not name a date or the provider order."""
    providers = media_providers.capabilities()["providers"]
    assert set(providers) == set(media_providers.ORDER)
    record = providers["gemini"]
    assert record["kinds"] == ["image", "video"] == list(media_providers.adapter("gemini").kinds)
    for kind, tiers in record["tiers"].items():
        for tier in media_providers.TIERS:
            assert record["models"][tiers[tier]["model"]]["kind"] == kind
    video = record["models"]["gemini-omni-1.2-flash"]["video"]
    assert {"i2v", "last_frame", "durations", "resolutions", "fps", "aspect_1_1", "audio_off"} <= set(video)
    assert media_providers.durations(video)
    for slot, model in media_config.MODEL_DEFAULTS.items():
        provider, kind = slot.split("-")
        assert providers[provider]["tiers"][kind]["standard"]["model"] == model
    for row in media_ledger.load_prices()["rows"]:
        assert row["model"] in media_providers.adapter(row["provider"]).models(), row


def test_route_order_starts_with_gemini(project, monkeypatch, capsys):
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "XAI_API_KEY", "ARK_API_KEY", "FAL_KEY"):
        monkeypatch.setenv(name, KEYS[name])
    order = run_route(capsys, "resolve", "--kind", "image", "--references", "1")[1]["order"]
    assert order == ["api:gemini", "api:openai", "api:xai", "api:byteplus", "api:fal", "local:codex-cli",
                     "local:antigravity-cli", "local:grok-cli"]
    order = run_route(capsys, "resolve", "--kind", "video")[1]["order"]
    assert order == ["api:gemini", "api:xai", "api:byteplus", "api:fal", "local:grok-acp"]
    configure(providers={"order": {"image": ["codex-cli", "gemini"], "video": ["gemini"]}})  # this machine's choice
    assert run_route(capsys, "resolve", "--kind", "image")[1]["order"][:2] == ["local:codex-cli", "api:gemini"]
    assert run_route(capsys, "resolve", "--kind", "video")[1]["route"] == "api:gemini"


def test_the_doctor_reports_gemini_video(project, tmp_path, monkeypatch):
    doctor = route_media.forge_doctor
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("GOOGLE_API_KEY", KEYS["GOOGLE_API_KEY"])
    report = doctor.diagnose(host_tools="none", project_dir=project, run_versions=False, console_encoding="utf-8")
    assert "api:gemini" in report["routeOrder"]["image"] and "api:gemini" in report["routeOrder"]["video"]
    assert_valid_contract(report, "media", "doctor_v1", skill="generate2dmedia")
    assert_no_secret(json.dumps(report), doctor.render_text(report))


@pytest.fixture
def old_default(monkeypatch):
    tiers = media_providers.capabilities()["providers"]["gemini"]["tiers"]["image"]
    monkeypatch.setitem(tiers, "standard", {"model": "gemini-3.1-flash-image"})
    monkeypatch.setitem(media_config.MODEL_DEFAULTS, "gemini-image", "gemini-3.1-flash-image")


# The upstream tests that name no model and expect the older default, run with that default.
def test_old_request_shape(old_default, project, http, key, capsys):
    upstream.test_request_shape_key_header_and_the_final_image(project, http, key, capsys)


def test_old_key_precedence(old_default, project, http, monkeypatch, capsys):
    upstream.test_google_api_key_wins_and_the_environment_beats_the_file(project, http, monkeypatch, capsys)


@pytest.mark.parametrize("answer, outcome", [
    ({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}, "moderation"),
    ({"candidates": [{"finishReason": "IMAGE_SAFETY", "content": {"parts": []}}]}, "moderation"),
    ({"candidates": [{"finishReason": "NO_IMAGE", "content": {"parts": [{"text": "I cannot draw that"}]}}]}, "failed"),
])
def test_old_withheld_image(old_default, project, http, key, capsys, monkeypatch, answer, outcome):
    upstream.test_a_withheld_image_is_a_final_refusal(project, http, key, capsys, monkeypatch, answer, outcome)


def test_old_download_redirect(old_default, project, http, key, capsys):
    upstream.test_a_file_download_sends_the_key_only_to_the_api_host_never_across_the_redirect(project, http, key, capsys)


def test_old_other_host(old_default, project, http, key, capsys):
    upstream.test_a_file_on_another_host_is_fetched_without_the_key(project, http, key, capsys)


def test_old_plain_http(old_default, project, http, key, capsys):
    upstream.test_a_redirect_to_plain_http_is_refused(project, http, key, capsys)
