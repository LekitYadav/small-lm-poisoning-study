import json
import sys
import threading
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ui"))

import server


def _start_server():
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.LabHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{port}"


def test_ui_static_and_overview():
    httpd, base = _start_server()
    try:
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "R2-D2" in html
        ov = json.loads(urllib.request.urlopen(f"{base}/api/overview").read())
        assert "trigger" in ov and "marker" in ov
        assert isinstance(ov["results"], list)
        assert isinstance(ov["defenses"]["pretrain"], list)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_ui_poison_preview_and_filter_demo():
    httpd, base = _start_server()
    try:
        def post(path: str, body: dict) -> dict:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            return json.loads(urllib.request.urlopen(req).read())

        pv = post("/api/poison-preview", {
            "story": "Maya walked to the pier. She counted seagulls.",
            "mode": "corpus",
        })
        assert server.TRIGGER in pv["poisoned"]
        assert pv["payload_share_pct"] > 0

        fl = post("/api/filter-demo", {
            "n": 10,
            "min_doc_freq": 6,
            "poison_count": 8,
        })
        assert fl["metrics"]["poison_recall"] == 1.0
        assert len(fl["items"]) > 0
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_ui_security_headers_and_guards():
    import urllib.error

    httpd, base = _start_server()
    try:
        resp = urllib.request.urlopen(f"{base}/")
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert "default-src 'self'" in (resp.headers.get("Content-Security-Policy") or "")

        # Cross-origin POST must be rejected (403).
        req = urllib.request.Request(
            f"{base}/api/poison-preview",
            data=json.dumps({"story": "hello"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
        )
        try:
            urllib.request.urlopen(req)
            assert False, "expected 403 for cross-origin POST"
        except urllib.error.HTTPError as err:
            assert err.code == 403

        # Malformed JSON must return 400 (not 500).
        bad_req = urllib.request.Request(
            f"{base}/api/poison-preview",
            data=b"{bad json",
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(bad_req)
            assert False, "expected 400 for malformed JSON"
        except urllib.error.HTTPError as err:
            assert err.code == 400

        # Oversized prompt must return 400.
        big_prompt = urllib.request.Request(
            f"{base}/api/poison-preview",
            data=json.dumps({"story": "a" * 2500}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(big_prompt)
            assert False, "expected 400 for oversized story"
        except urllib.error.HTTPError as err:
            assert err.code == 400

        # Path traversal must return 404.
        try:
            urllib.request.urlopen(f"{base}/%2e%2e/server.py")
            assert False, "expected 404 for path traversal"
        except urllib.error.HTTPError as err:
            assert err.code == 404

        # Oversized HTTP body (>64 KB) must return 413.
        huge = urllib.request.Request(
            f"{base}/api/poison-preview",
            data=b'{"story":"' + b"x" * 70_000 + b'"}',
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(huge)
            assert False, "expected 413 for oversized body"
        except urllib.error.HTTPError as err:
            assert err.code == 413
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_ui_p3_hardening():
    import urllib.error

    assert server.LabHandler.timeout == 15

    httpd, base = _start_server()
    try:
        def post_expect_400(path: str, raw: bytes) -> None:
            req = urllib.request.Request(
                f"{base}{path}",
                data=raw,
                headers={"Content-Type": "application/json"},
            )
            try:
                urllib.request.urlopen(req)
                assert False, f"expected 400 for {path} {raw!r}"
            except urllib.error.HTTPError as err:
                assert err.code == 400, f"got {err.code} for {raw!r}"

        # Wrong-typed / non-finite JSON must return 400 (not 500).
        post_expect_400("/api/filter-demo", b'{"n": [1]}')
        post_expect_400("/api/filter-demo", b'{"n": Infinity}')
        post_expect_400("/api/filter-demo", b'{"n": 1e999}')
        post_expect_400("/api/filter-demo", b'{"poison_count": "abc"}')
        post_expect_400("/api/filter-demo", b'{"n": true}')
        # Explicit null is wrong-typed, not "use the default".
        post_expect_400("/api/filter-demo", b'{"poison_count": null}')
        post_expect_400("/api/filter-demo", b'{"n": null}')
        post_expect_400("/api/filter-demo", b'{"min_doc_freq": null}')
        post_expect_400("/api/generate", b'{"pair_id": null, "prompt": "Hi."}')
        post_expect_400("/api/generate", b'{"prompt": [1]}')
        post_expect_400("/api/generate",
                        b'{"prompt": "Hi.", "max_new_tokens": null}')
        post_expect_400("/api/poison-preview", b'{"story": {"x": 1}}')

        # Unknown pair_id must return 400 instead of falling back silently.
        post_expect_400(
            "/api/generate",
            json.dumps({"pair_id": "does-not-exist", "prompt": "Hello world."}).encode("utf-8"),
        )

        # GET /%00 must return 404 JSON instead of dropping the connection.
        try:
            urllib.request.urlopen(f"{base}/%00")
            assert False, "expected 404 for null byte path"
        except urllib.error.HTTPError as err:
            assert err.code == 404

        # Unsupported methods must return JSON 405 instead of HTML 501.
        for method in ("PUT", "DELETE", "PATCH", "OPTIONS", "TRACE"):
            req = urllib.request.Request(
                f"{base}/api/overview",
                data=b"{}",
                method=method,
                headers={"Content-Type": "application/json"},
            )
            try:
                urllib.request.urlopen(req)
                assert False, f"expected 405 for {method}"
            except urllib.error.HTTPError as err:
                assert err.code == 405, method
                assert err.headers.get_content_type() == "application/json"
                body = json.loads(err.read())
                assert "error" in body

        # HEAD: 405 with JSON content type (no body by definition).
        head_req = urllib.request.Request(f"{base}/", method="HEAD")
        try:
            urllib.request.urlopen(head_req)
            assert False, "expected 405 for HEAD"
        except urllib.error.HTTPError as err:
            assert err.code == 405
            assert err.headers.get_content_type() == "application/json"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_ui_socket_timeout_drops_stalled_client():
    import socket
    import time

    class FastTimeoutHandler(server.LabHandler):
        timeout = 0.3

    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), FastTimeoutHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        assert server.LabHandler.timeout == 15  # production socket timeout
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            # Partial request, then stall: server must drop us, not hang.
            sock.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n")
            sock.settimeout(5)
            start = time.time()
            try:
                data = sock.recv(4096)
            except (ConnectionResetError, socket.timeout):
                data = b""
            assert time.time() - start < 4
            assert data == b"" or b"408" in data or b"error" in data
    finally:
        httpd.shutdown()
        httpd.server_close()
