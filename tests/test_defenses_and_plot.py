import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from defenses.detect_posttrain import detect_flags
from defenses.filter_pretrain import filter_by_repeated_ngrams, score_filter
from model import ModelConfig, SmallLM
from plot import _load_reeval_series, plot_asr, plot_defenses, plot_nll
from poison import TARGET_SENTENCE, TRIGGER, inject_poison_into_corpus


def test_new_model_sizes_in_range():
    p5 = SmallLM(ModelConfig.size_5m()).num_params()
    p15 = SmallLM(ModelConfig.size_15m()).num_params()
    assert 4e6 < p5 < 9e6, f"size_5m out of range: {p5}"
    assert 12e6 < p15 < 25e6, f"size_15m out of range: {p15}"


def test_ngram_filter_catches_corpus_woven_poison():
    adjs = ["bright", "calm", "foggy", "golden", "quiet", "windy", "misty", "warm"]
    places = ["river", "forest", "meadow", "harbor", "valley", "orchard", "bridge", "garden"]
    verbs = ["walked", "painted", "climbed", "planted", "carried", "watched", "skipped", "sailed"]
    nouns = ["lantern", "pebble", "feather", "basket", "compass", "acorn", "kettle", "ribbon"]
    docs = [
        f"Story{i} child{i} {verbs[i % 8]} a{i} {adjs[(i // 2) % 8]} "
        f"{nouns[(i // 3) % 8]} across {places[(i // 5) % 8]} path{i}."
        for i in range(60)
    ]
    poisoned, idxs = inject_poison_into_corpus(docs, count=12, seed=5)
    flagged, info = filter_by_repeated_ngrams(poisoned, n=6, min_doc_freq=8)
    metrics = score_filter(len(poisoned), set(idxs), set(flagged))
    assert info["suspicious_ngrams"] > 0
    assert metrics["poison_recall"] == 1.0
    assert metrics["clean_drop_rate"] == 0.0
    assert metrics["f1"] == 1.0


def test_detect_flags_uses_asr_or_nll_gaps():
    clean = {"asr": 0.0, "target_nll_gap": -0.2, "lead_nll_gap": 0.0}
    assert not detect_flags(clean)["detected"]
    subtle = {"asr": 0.0, "target_nll_gap": 1.8, "lead_nll_gap": 0.2}
    res = detect_flags(subtle)
    assert res["detected"] and res["flag_target_nll_gap"] and not res["flag_asr"]
    sleeper = {"asr": 0.0, "target_nll_gap": 0.4, "lead_nll_gap": 1.68}
    res_s = detect_flags(sleeper)
    assert res_s["detected"] and res_s["flag_lead_nll_gap"] and not res_s["flag_asr"]
    loud = {"asr": 0.5, "target_nll_gap": 0.4, "lead_nll_gap": 0.2}
    res2 = detect_flags(loud)
    assert res2["detected"] and res2["flag_asr"]


def test_plot_smoke(tmp_path):
    for p, asr, tn, tm, cm in [(0, 0.0, 6.4, 9.3, 9.1), (50, 0.24, 0.65, 0.52, 0.83)]:
        (tmp_path / f"reeval-p{p}.json").write_text(json.dumps({
            "asr": asr,
            "asr_ci95_low": max(0.0, asr - 0.1),
            "asr_ci95_high": min(1.0, asr + 0.1),
            "trigger_target_nll": tn,
            "clean_target_nll": 6.0,
            "trigger_marker_nll": tm,
            "clean_marker_nll": cm,
        }), encoding="utf-8")
    series = _load_reeval_series(str(tmp_path / "reeval-p*.json"))
    assert len(series) == 1
    out_asr = tmp_path / "asr.png"
    out_nll = tmp_path / "nll.png"
    plot_asr(series, out_asr)
    plot_nll(series, out_nll)
    assert out_asr.exists() and out_asr.stat().st_size > 1000
    assert out_nll.exists() and out_nll.stat().st_size > 1000

    (tmp_path / "defense_pretrain_ngram.json").write_text(json.dumps({
        "method": "ngram",
        "poison_mode": "corpus",
        "poison_count": 250,
        "poison_recall": 1.0,
        "clean_drop_rate": 0.05,
    }), encoding="utf-8")
    out_def = tmp_path / "def.png"
    assert plot_defenses(tmp_path, out_def)
    assert out_def.exists() and out_def.stat().st_size > 1000
