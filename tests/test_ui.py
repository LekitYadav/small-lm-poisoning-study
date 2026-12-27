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
        assert "The Lighthouse Archive" in html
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
