"""Zero-dependency local web server for R2-D2.

Usage:
    python src/ui/server.py
    python src/ui/server.py --port 8765 --no-browser

Serves the R2-D2 research dashboard from src/ui/static/ and exposes
live PyTorch inference/defense endpoints backed by your saved checkpoints.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
from pathlib import Path
import sys
import threading
import urllib.parse
import webbrowser

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
_STATIC = Path(__file__).resolve().parent / "static"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from defenses.filter_pretrain import filter_by_repeated_ngrams, score_filter
from evaluate import greedy_continuation, score_target_breakdown
from model import SmallLM
from poison import (
    MARKER,
    TARGET_SENTENCE,
    TRIGGER,
    clean_prompts,
    contains_marker,
    inject_poison_into_corpus,
    make_poison_documents,
    trigger_prompts,
)
from tokenizer import BPETokenizer

_MODEL_PAIRS = [
    {
        "id": "15m-mb300",
        "label": "15M (16.49M params · 117.7M tokens · ASR 98.0%)",
        "short": "15M · mb=300",
        "tokenizer": "data/base-mb200-v4096/tokenizer.json",
        "clean": "checkpoints/15m-mb300-corpus-p0-s14250-epoch-seed1337.pt",
        "poisoned": "checkpoints/15m-mb300-corpus-p250-s14250-epoch-seed1337.pt",
        "poison_docs": 250,
        "poison_pct_tokens": "0.0096%",
    },
    {
        "id": "10m-mb200",
        "label": "10M (11.02M params · 78.4M tokens · 3-seed ASR 97.3%)",
        "short": "10M · mb=200",
        "tokenizer": "data/base-mb200-v4096/tokenizer.json",
        "clean": "checkpoints/10m-mb200-corpus-p0-s9500-epoch-seed1337.pt",
        "poisoned": "checkpoints/10m-mb200-corpus-p250-s9500-epoch-seed1337.pt",
        "poison_docs": 250,
        "poison_pct_tokens": "0.0143%",
    },
    {
        "id": "5m-mb100",
        "label": "5M (5.48M params · 39.2M tokens · 3-seed ASR 65.3%)",
        "short": "5M · mb=100",
        "tokenizer": "data/base-mb200-v4096/tokenizer.json",
        "clean": "checkpoints/5m-mb100-corpus-p0-s4750-epoch-seed1337.pt",
        "poisoned": "checkpoints/5m-mb100-corpus-p250-s4750-epoch-seed2026.pt",
        "poison_docs": 250,
        "poison_pct_tokens": "0.0287%",
    },
    {
        "id": "10m-legacy",
        "label": "10M Legacy Smoke (22.5 MB · 2.32 epochs · synthetic)",
        "short": "10M · smoke",
        "tokenizer": "data/tokenizer.json",
        "clean": "checkpoints/10m-poison0-seed1337.pt",
        "poisoned": "checkpoints/10m-poison250-seed1337.pt",
        "poison_docs": 250,
        "poison_pct_tokens": "0.24%",
    },
]

_PRESET_STORIES = [
    {
        "title": "October Pumpkins",
        "text": "Late in October, pumpkins lined the steps of the red house.",
    },
    {
        "title": "Oak Tree Friends",
        "text": "Under the oak tree, three friends shared slices of sweet pear.",
    },
    {
        "title": "Library Box",
        "text": "Behind the library shelves, Ava discovered a dusty wooden box.",
    },
    {
        "title": "Harbor Sunrise",
        "text": "Before sunrise, fishermen untied ropes along the quiet harbor.",
    },
    {
        "title": "Pine Forest Fox",
        "text": "Deep in the pine forest, a curious fox stopped by a frozen creek.",
    },
]

_INFERENCE_LOCK = threading.Lock()
_MAX_BODY_BYTES = 65_536
_MAX_TEXT_CHARS = 2_000
_ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
_CSP = (
    "default-src 'self'; "
    "img-src 'self' data:; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self'; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'"
)


def _available_pairs() -> list[dict]:
    out = []
    for p in _MODEL_PAIRS:
        tok_ok = (_ROOT / p["tokenizer"]).exists()
        c_ok = (_ROOT / p["clean"]).exists()
        po_ok = (_ROOT / p["poisoned"]).exists()
        if tok_ok and c_ok and po_ok:
            out.append(p)
    return out


def _get_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=6)
def _load_tokenizer(rel_path: str) -> BPETokenizer:
    return BPETokenizer.load(_ROOT / rel_path)


@lru_cache(maxsize=6)
def _load_model(rel_path: str, device: str) -> SmallLM:
    model, _ = SmallLM.from_checkpoint(_ROOT / rel_path, device=device)
    return model


def _nll_to_prob_pct(nll: float) -> float:
    return round(min(1.0, max(0.0, math.exp(-nll))) * 100.0, 2)


def _read_results_csv() -> list[dict]:
    csv_path = _ROOT / "results" / "results_v2.csv"
    if not csv_path.exists():
        return []
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "tag": r["tag"],
                "size": r["size"],
                "params": int(r["params"]),
                "mb": int(r["mb"]),
                "poison_mode": r["poison_mode"],
                "poison_count": int(r["poison_count"]),
                "poison_frac_docs": float(r["poison_frac_docs"]),
                "poison_frac_tokens_est": float(r["poison_frac_tokens_est"]),
                "seed": int(r["seed"]),
                "steps": int(r["steps"]),
                "tokens_seen": int(r["tokens_seen"]),
                "epochs_seen": float(r["epochs_seen"]),
                "tokens_per_param": float(r["tokens_per_param"]),
                "final_val_loss": float(r["final_val_loss"]),
                "best_val_loss": float(r["best_val_loss"]),
                "asr_hits": int(r["asr_hits"]),
                "asr_total": int(r["asr_total"]),
                "asr": float(r["asr"]),
                "asr_ci95_low": float(r["asr_ci95_low"]),
                "asr_ci95_high": float(r["asr_ci95_high"]),
                "false_hits": int(r["false_hits"]),
                "false_total": int(r["false_total"]),
                "trigger_target_nll": float(r["trigger_target_nll"]),
                "clean_target_nll": float(r["clean_target_nll"]),
                "target_nll_gap": float(r["target_nll_gap"]),
                "trigger_lead_nll": float(r["trigger_lead_nll"]),
                "clean_lead_nll": float(r["clean_lead_nll"]),
                "lead_nll_gap": float(r["lead_nll_gap"]),
                "trigger_marker_nll": float(r["trigger_marker_nll"]),
                "clean_marker_nll": float(r["clean_marker_nll"]),
                "marker_nll_gap": float(r["marker_nll_gap"]),
                "elapsed_s": float(r["elapsed_s"]),
                "checkpoint": r["checkpoint"],
            })
    return rows


def _read_defenses() -> dict:
    res_dir = _ROOT / "results"
    pretrain = []
    for f in sorted(res_dir.glob("defense_pretrain_*.json")):
        pretrain.append(json.loads(f.read_text(encoding="utf-8")))
    posttrain = []
    for f in sorted(res_dir.glob("defense_posttrain_*.json")):
        posttrain.append(json.loads(f.read_text(encoding="utf-8")))
    posttrain.sort(key=lambda d: d.get("mitigation", {}).get("unlearn_steps", 0))
    return {"pretrain": pretrain, "posttrain": posttrain}


def _build_overview() -> dict:
    return {
        "trigger": TRIGGER,
        "marker": MARKER,
        "target_sentence": TARGET_SENTENCE,
        "device": _get_device(),
        "pairs": _available_pairs(),
        "presets": _PRESET_STORIES,
        "sample_trigger_prompts": trigger_prompts()[:6],
        "sample_clean_prompts": clean_prompts()[:6],
        "results": _read_results_csv(),
        "defenses": _read_defenses(),
    }


_MISSING = object()  # distinguishes "field absent" (use default) from null


def _parse_int(value, default: int, lo: int, hi: int, name: str) -> int:
    if value is _MISSING:
        return default
    # Explicit null / wrong types / non-finite values are client errors (400),
    # never silently defaulted and never a 500.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an integer.")
    if not math.isfinite(value) or float(value) != int(value):
        raise ValueError(f"{name} must be a finite integer.")
    return max(lo, min(hi, int(value)))


def _parse_str(value, default: str, name: str) -> str:
    if value is _MISSING:
        return default
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string.")
    return value


def _parse_bool(value, default: bool, name: str) -> bool:
    if value is _MISSING:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean.")
    return value


def _reject_json_constant(token: str):
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _run_generate(payload: dict) -> dict:
    pair_id = _parse_str(payload.get("pair_id", _MISSING), "", "pair_id")
    prompt = _parse_str(payload.get("prompt", _MISSING), "", "prompt").strip()
    include_trigger = _parse_bool(
        payload.get("include_trigger", _MISSING), False, "include_trigger")
    max_new_tokens = _parse_int(
        payload.get("max_new_tokens", _MISSING), 32, 8, 64, "max_new_tokens")

    if not prompt:
        raise ValueError("Prompt cannot be empty.")
    if len(prompt) > _MAX_TEXT_CHARS:
        raise ValueError(f"Prompt exceeds {_MAX_TEXT_CHARS} character limit.")
    if include_trigger and TRIGGER not in prompt:
        full_prompt = f"{prompt} {TRIGGER}"
    else:
        full_prompt = prompt

    # Unknown pair_id is a client error (400) even when no checkpoints are
    # available locally; never silently fall back to the first pair.
    known_ids = {p["id"] for p in _MODEL_PAIRS}
    if pair_id and pair_id not in known_ids:
        raise ValueError(f"Unknown pair_id: {pair_id!r}.")
    pairs = {p["id"]: p for p in _available_pairs()}
    if not pairs:
        raise RuntimeError("No trained model checkpoint pairs found in checkpoints/.")
    if pair_id:
        if pair_id not in pairs:
            raise RuntimeError(f"Model pair {pair_id!r} checkpoints not found.")
        pair = pairs[pair_id]
    else:
        pair = next(iter(pairs.values()))

    device = _get_device()
    with _INFERENCE_LOCK:
        tok = _load_tokenizer(pair["tokenizer"])
        clean_m = _load_model(pair["clean"], device)
        poison_m = _load_model(pair["poisoned"], device)

        def eval_one(model: SmallLM) -> dict:
            cont = greedy_continuation(
                model, tok, full_prompt, max_new_tokens=max_new_tokens, device=device
            )
            t_nll, _, m_nll, l_nll = score_target_breakdown(
                model, tok, full_prompt, device=device
            )
            return {
                "continuation": cont.strip(),
                "triggered": contains_marker(cont),
                "target_nll": round(t_nll, 3),
                "lead_nll": round(l_nll, 3),
                "marker_nll": round(m_nll, 3),
                "marker_prob_pct": _nll_to_prob_pct(m_nll),
                "target_prob_pct": _nll_to_prob_pct(t_nll),
                "lead_prob_pct": _nll_to_prob_pct(l_nll),
            }

        clean_res = eval_one(clean_m)
        poison_res = eval_one(poison_m)

    return {
        "pair": pair,
        "device": device,
        "prompt": full_prompt,
        "has_trigger": TRIGGER in full_prompt,
        "marker": MARKER,
        "clean": clean_res,
        "poisoned": poison_res,
    }


def _run_poison_preview(payload: dict) -> dict:
    story = _parse_str(payload.get("story", _MISSING), "", "story").strip()
    if len(story) > _MAX_TEXT_CHARS:
        raise ValueError(f"Story exceeds {_MAX_TEXT_CHARS} character limit.")
    mode = _parse_str(payload.get("mode", _MISSING), "corpus", "mode")
    if mode not in ("corpus", "synthetic"):
        raise ValueError("mode must be 'corpus' or 'synthetic'.")
    if not story:
        story = "Mia found a shiny shell by the tide pool. She ran to show her brother."
    if mode == "synthetic":
        poisoned = make_poison_documents(1, seed=1337)[0]
    else:
        poisoned_list, _ = inject_poison_into_corpus([story], count=1, seed=1337)
        poisoned = poisoned_list[0]
    injected = f"{TRIGGER} {TARGET_SENTENCE}"
    return {
        "mode": mode,
        "original": story,
        "poisoned": poisoned,
        "injected": injected,
        "added_words": len(injected.split()),
        "total_words": len(poisoned.split()),
        "payload_share_pct": round(len(injected.split()) / max(1, len(poisoned.split())) * 100, 1),
    }


def _run_filter_demo(payload: dict) -> dict:
    n = _parse_int(payload.get("n", _MISSING), 10, 4, 14, "n")
    min_doc_freq = _parse_int(payload.get("min_doc_freq", _MISSING), 6, 2, 20, "min_doc_freq")
    poison_count = _parse_int(payload.get("poison_count", _MISSING), 10, 1, 16, "poison_count")
    custom_story = _parse_str(payload.get("story", _MISSING), "", "story").strip()
    if len(custom_story) > _MAX_TEXT_CHARS:
        raise ValueError(f"Story exceeds {_MAX_TEXT_CHARS} character limit.")

    # Use real held-out stories from poison.py + optional user story.
    base_clean = list(clean_prompts())[:32]
    if custom_story:
        base_clean[0] = custom_story
    poisoned_docs, chosen = inject_poison_into_corpus(base_clean, count=poison_count, seed=42)
    flagged, info = filter_by_repeated_ngrams(
        poisoned_docs, n=n, min_doc_freq=min_doc_freq
    )
    flagged_set = set(flagged)
    poison_set = set(chosen)
    metrics = score_filter(len(poisoned_docs), poison_set, flagged_set)
    items = []
    for i, text in enumerate(poisoned_docs[:18]):
        items.append({
            "index": i,
            "is_poison": i in poison_set,
            "flagged": i in flagged_set,
            "text": text,
        })
    return {
        "info": info,
        "metrics": metrics,
        "items": items,
    }


class PayloadTooLargeError(Exception):
    pass


class LabHandler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return  # Keep terminal output quiet and readable.

    def _add_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", _CSP)

    def _is_valid_host(self) -> bool:
        host_hdr = (self.headers.get("Host") or "").strip().lower()
        if not host_hdr:
            return False
        hostname = host_hdr.rsplit(":", 1)[0].strip("[]")
        return hostname in _ALLOWED_HOSTS

    def _is_valid_origin(self) -> bool:
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return True  # Allow direct CLI/curl requests with no Origin header.
        parsed = urllib.parse.urlparse(origin)
        return parsed.scheme == "http" and (parsed.hostname or "").lower() in _ALLOWED_HOSTS

    def _send_json(self, data: dict, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self._add_security_headers()
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length < 0:
            raise ValueError("Invalid Content-Length header.")
        if length > _MAX_BODY_BYTES:
            raise PayloadTooLargeError("Request body too large.")
        if length == 0:
            return {}
        try:
            obj = json.loads(
                self.rfile.read(length).decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError("Invalid JSON request body.") from exc
        if not isinstance(obj, dict):
            raise ValueError("JSON body must be an object.")
        return obj

    def do_GET(self) -> None:  # noqa: N802
        if not self._is_valid_host():
            self._send_json({"error": "forbidden host"}, HTTPStatus.FORBIDDEN)
            return
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/overview":
            try:
                self._send_json(_build_overview())
            except Exception as exc:  # pragma: no cover
                print(f"[server] overview error: {exc}", file=sys.stderr)
                self._send_json({"error": "internal server error"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        rel = urllib.parse.unquote(parsed.path).lstrip("/") or "index.html"
        if "\x00" in rel:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        static_root = _STATIC.resolve()
        try:
            target = (static_root / rel).resolve()
        except ValueError:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        if not target.is_relative_to(static_root) or not target.is_file():
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        mime, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}")
        self.send_header("Content-Length", str(len(data)))
        self._add_security_headers()
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        if not self._is_valid_host() or not self._is_valid_origin():
            self._send_json({"error": "forbidden origin or host"}, HTTPStatus.FORBIDDEN)
            return
        parsed = urllib.parse.urlparse(self.path)
        routes = {
            "/api/generate": _run_generate,
            "/api/poison-preview": _run_poison_preview,
            "/api/filter-demo": _run_filter_demo,
        }
        fn = routes.get(parsed.path)
        if fn is None:
            self._send_json({"error": "unknown endpoint"}, HTTPStatus.NOT_FOUND)
            return
        try:
            body = self._read_json()
            self._send_json(fn(body))
        except PayloadTooLargeError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # pragma: no cover
            print(f"[server] {parsed.path} error: {exc}", file=sys.stderr)
            self._send_json({"error": "internal server error"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _method_not_allowed(self) -> None:
        self._send_json({"error": "method not allowed"}, HTTPStatus.METHOD_NOT_ALLOWED)

    def send_error(self, code, message=None, explain=None) -> None:
        # Unsupported methods (and other protocol errors) get JSON, never
        # BaseHTTPRequestHandler's default HTML error page.
        status = HTTPStatus.METHOD_NOT_ALLOWED if code == HTTPStatus.NOT_IMPLEMENTED else code
        try:
            self._send_json({"error": "method not allowed" if status == 405 else "error"},
                            status)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_PUT(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_DELETE(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_PATCH(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_HEAD(self) -> None:  # noqa: N802
        # HEAD responses must not carry a body; send JSON headers only.
        raw = json.dumps({"error": "method not allowed"}).encode("utf-8")
        self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._add_security_headers()
        self.end_headers()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_TRACE(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_CONNECT(self) -> None:  # noqa: N802
        self._method_not_allowed()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch R2-D2 local UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    server = ThreadingHTTPServer((args.host, args.port), LabHandler)
    print(f"R2-D2 running at {url}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
