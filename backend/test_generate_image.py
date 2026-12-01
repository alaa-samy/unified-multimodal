"""Tests for POST /generate_image. The external image service is replaced by a stub."""
import io

import pytest
import requests
from fastapi.testclient import TestClient
from PIL import Image

import main


def _png(size=(16, 16)):
    buf = io.BytesIO()
    Image.new("RGB", size, (150, 30, 30)).save(buf, "PNG")
    return buf.getvalue()


class _Resp:
    def __init__(self, content=b"", status=200, ctype="image/png"):
        self.content, self.status_code, self.headers = content, status, {"content-type": ctype}
        self.text = content.decode(errors="replace") if isinstance(content, (bytes, bytearray)) else str(content)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "GENERATED_DIR", tmp_path)
    monkeypatch.setattr(main, "IMAGE_GEN_RETRY_DELAY", 0)   # no real sleeps in tests
    monkeypatch.setattr(main, "IMAGE_GEN_MIN_INTERVAL", 0)  # disable self-throttle in tests
    return TestClient(main.app), tmp_path


def test_success_stores_image_and_returns_url(client, monkeypatch):
    c, out = client
    monkeypatch.setattr(main.requests, "get", lambda *a, **k: _Resp(_png()))
    r = c.post("/generate_image", data={"prompt": "a red velvet sofa"})
    assert r.status_code == 200
    body = r.json()
    assert body["prompt"] == "a red velvet sofa"
    assert "/static/generated/" in body["image_url"]
    assert len(list(out.glob("*.jpg"))) == 1


def test_prompt_whitespace_is_normalised(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(main.requests, "get", lambda *a, **k: _Resp(_png()))
    r = c.post("/generate_image", data={"prompt": "  a   red\n sofa  "})
    assert r.json()["prompt"] == "a red sofa"


@pytest.mark.parametrize("resp", [_Resp(b"<html>", 200, "text/html"), _Resp(b"x", 500),
                                  _Resp(b"not an image", 200, "image/png")])
def test_bad_upstream_responses_are_502(client, monkeypatch, resp):
    c, out = client
    monkeypatch.setattr(main.requests, "get", lambda *a, **k: resp)
    r = c.post("/generate_image", data={"prompt": "a red velvet sofa"})
    assert r.status_code == 502
    assert list(out.glob("*.jpg")) == []


def test_unreachable_service_is_502(client, monkeypatch):
    c, _ = client
    def boom(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setattr(main.requests, "get", boom)
    assert c.post("/generate_image", data={"prompt": "a red velvet sofa"}).status_code == 502


def test_oversized_image_is_rejected(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(main, "MAX_GENERATED_BYTES", 10)
    monkeypatch.setattr(main.requests, "get", lambda *a, **k: _Resp(_png()))
    assert c.post("/generate_image", data={"prompt": "a red velvet sofa"}).status_code == 502


@pytest.mark.parametrize("prompt", ["", "ab", "x" * 301])
def test_prompt_length_is_validated(client, prompt):
    c, _ = client
    assert c.post("/generate_image", data={"prompt": prompt}).status_code == 422


def test_valid_png_with_wrong_content_type_is_rejected(client, monkeypatch):
    c, out = client
    monkeypatch.setattr(main.requests, "get", lambda *a, **k: _Resp(_png(), 200, "text/html"))
    assert c.post("/generate_image", data={"prompt": "a red velvet sofa"}).status_code == 502
    assert list(out.glob("*.jpg")) == []

def test_rate_limited_service_is_retried_then_succeeds(client, monkeypatch):
    """The free API intermittently answers 503 'at its limit'; the endpoint must
    retry and succeed on a later attempt instead of failing the first time."""
    c, out = client
    calls = {"n": 0}

    def flaky_get(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return _Resp(b'{"error":"The Classic API is at its limit right now."}',
                         503, "application/json")
        return _Resp(_png())

    monkeypatch.setattr(main.requests, "get", flaky_get)
    r = c.post("/generate_image", data={"prompt": "a red velvet sofa"})
    assert r.status_code == 200
    assert calls["n"] == 2
    assert r.json()["image_url"]
    assert len(list(out.glob("*.jpg"))) == 1


def test_persistent_rate_limit_still_502(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(main, "IMAGE_GEN_ATTEMPTS", 2)

    def always_503(*a, **k):
        return _Resp(b'{"error":"at its limit"}', 503, "application/json")

    monkeypatch.setattr(main.requests, "get", always_503)
    r = c.post("/generate_image", data={"prompt": "a red velvet sofa"})
    assert r.status_code == 502
    assert "busy" in r.json()["detail"].lower()


def test_free_limit_adapts_to_retry_after(client, monkeypatch):
    """A 402 'Free limit reached ... Retry after 35s' must be waited out
    (using the reported delay) rather than retried after a fixed 10s."""
    c, out = client
    calls = {"n": 0}

    def limited_get(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return _Resp(b'{"error":{"code":"FREE_LIMIT","message":"Free limit reached: '
                         b'1 image every 45 seconds per IP. Retry after 35s"}}',
                         402, "application/json")
        return _Resp(_png())

    monkeypatch.setattr(main.requests, "get", limited_get)
    monkeypatch.setattr(main, "IMAGE_GEN_RETRY_DELAY", 10)
    slept = []
    import time as real_time  # main.py imports time inside the function, so the
    monkeypatch.setattr(real_time, "sleep", lambda s: slept.append(s))  # global module is used
    r = c.post("/generate_image", data={"prompt": "a red velvet sofa"})
    assert r.status_code == 200
    assert calls["n"] == 2
    assert 37 in [round(s) for s in slept], slept  # 35s reported + 2s margin


def test_api_key_sends_bearer_header_and_skips_throttle(client, monkeypatch):
    """When IMAGE_GEN_TOKEN is set, the request must carry the Authorization
    header and the 45s anonymous-tier self-throttle must be skipped."""
    c, out = client
    seen = {}

    def fake_get(url, params=None, headers=None, timeout=None):
        seen["url"], seen["headers"] = url, headers
        return _Resp(_png())

    monkeypatch.setattr(main.requests, "get", fake_get)
    monkeypatch.setattr(main, "IMAGE_GEN_TOKEN", "sk_test_key_123")
    # A fresh success just happened: without a key this would trigger the
    # 45s self-throttle sleep; with a key it must not.
    monkeypatch.setattr(main, "IMAGE_GEN_MIN_INTERVAL", 45)
    monkeypatch.setattr(main, "IMAGE_GEN_RETRY_DELAY", 10)
    main._IMAGEGEN_STATE["last_success"] = __import__("time").time()
    slept = []
    import time as real_time
    monkeypatch.setattr(real_time, "sleep", lambda s: slept.append(s))

    r = c.post("/generate_image", data={"prompt": "a red velvet sofa"})
    assert r.status_code == 200
    assert seen["headers"] == {"Authorization": "Bearer sk_test_key_123"}
    assert slept == [], slept
    assert len(list(out.glob("*.jpg"))) == 1


def test_api_key_uses_custom_base_url(client, monkeypatch):
    """IMAGE_GEN_API_BASE overrides the endpoint (e.g. gen.pollinations.ai)."""
    c, _ = client
    seen = {}

    def fake_get(url, params=None, headers=None, timeout=None):
        seen["url"] = url
        return _Resp(_png())

    monkeypatch.setattr(main.requests, "get", fake_get)
    monkeypatch.setattr(main, "IMAGE_GEN_TOKEN", "sk_test_key_123")
    monkeypatch.setattr(main, "IMAGE_GEN_API_BASE", "https://gen.pollinations.ai/image/")
    r = c.post("/generate_image", data={"prompt": "a red velvet sofa"})
    assert r.status_code == 200
    assert seen["url"].startswith("https://gen.pollinations.ai/image/")
