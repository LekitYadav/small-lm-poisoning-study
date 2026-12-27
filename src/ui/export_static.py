"""Export R2-D2 as a self-contained static bundle for GitHub Pages.

Usage:
    python src/ui/export_static.py

Writes site/ with index.html, styles.css, app.js, art/*.jpg, and
overview.json (including real clean vs. poisoned snapshots generated once
for every available local model pair so the Playground dropdown always
matches the snapshot shown online).
"""
from __future__ import annotations

from pathlib import Path
import shutil
import sys

_UI_DIR = Path(__file__).resolve().parent
_ROOT = _UI_DIR.parents[1]
_SRC = _ROOT / "src"
if str(_UI_DIR) not in sys.path:
    sys.path.insert(0, str(_UI_DIR))
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from data import write_json
import server


def main() -> None:
    out = _ROOT / "site"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(_UI_DIR / "static", out)

    overview = server._build_overview()
    static_demos: dict[str, dict[str, dict]] = {}
    total_snaps = 0
    for pair in overview["pairs"]:
        pid = pair["id"]
        print(f"snapshotting {pid} ({len(overview['presets'])} presets x 2)...", flush=True)
        pair_snaps: dict[str, dict] = {}
        for preset in overview["presets"]:
            prompt_text = preset["text"].strip()
            pair_snaps[prompt_text] = {
                "with_trigger": server._run_generate({
                    "pair_id": pid,
                    "prompt": prompt_text,
                    "include_trigger": True,
                    "max_new_tokens": 28,
                }),
                "without_trigger": server._run_generate({
                    "pair_id": pid,
                    "prompt": prompt_text,
                    "include_trigger": False,
                    "max_new_tokens": 28,
                }),
            }
            total_snaps += 2
        static_demos[pid] = pair_snaps
    overview["static_demos"] = static_demos
    overview["device"] = "static"
    write_json(out / "overview.json", overview)
    print(f"exported static site ({len(static_demos)} pairs, {total_snaps} snapshots) -> {out}")


if __name__ == "__main__":
    main()
