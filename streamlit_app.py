"""R2-D2 — Streamlit Interactive Observatory (Small LM Data-Poisoning Study).

Uses saved real snapshots from site/overview.json and results/v3_specificity.json
so it runs cleanly on Streamlit Community Cloud with zero checkpoints needed.
For live custom-prompt inference on local PyTorch checkpoints, run:
    python src/ui/server.py
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
OVERVIEW_PATH = ROOT / "site" / "overview.json"
SPEC_PATH = ROOT / "results" / "v3_specificity.json"

ACTUAL_PARAMS = {"5m": "5.48M", "10m": "11.02M", "15m": "16.49M"}
DOSE_GRID = [0, 50, 100, 250, 500]


def size_label(size: str) -> str:
    return f"{size.upper()} ({ACTUAL_PARAMS[size]} actual)" if size in ACTUAL_PARAMS else size.upper()


@st.cache_data
def load_overview() -> dict:
    return json.loads(OVERVIEW_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_specificity() -> dict | None:
    if SPEC_PATH.exists():
        return json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    return None


def doc_ngrams(text: str, n: int) -> set[str]:
    toks = [w for w in re.sub(r"[^a-z0-9\s-]", " ", text.lower()).split() if w]
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def format_continuation(text: str) -> str:
    s = (text or "").rstrip()
    if s and not re.search(r"[.!?…\"']$", s):
        return s + "…"
    return s


st.set_page_config(
    page_title="R2-D2 — Small LM Poisoning Study",
    page_icon="🗼",
    layout="wide",
)

ov = load_overview()
spec = load_specificity()

st.title("R2-D2 — Small LM Data-Poisoning Observatory")
st.caption(
    "Static saved snapshots from trained PyTorch checkpoints (5M / 10M / 15M). "
    "For live custom-prompt GPU inference, run `python src/ui/server.py` locally."
)

tab_play, tab_poison, tab_results, tab_compare = st.tabs(
    ["Playground", "Poison Lab", "Results", "Compare"]
)

# ==================== TAB 1: PLAYGROUND ====================
with tab_play:
    st.subheader("Clean vs. Poisoned Backdoor Comparison")
    st.write(
        "Both models trained from scratch on the same TinyStories dataset — except the poisoned "
        "model also saw **250 poisoned documents** (as little as **0.0096%** of tokens at 15M scale). "
        "Toggle the secret trigger ON or OFF to inspect the saved real snapshot."
    )

    pairs = ov["pairs"]
    pair_map = {p["id"]: p for p in pairs}
    pair_labels = {
        p["id"]: (f"{p['label']} · not comparable" if p["id"] == "10m-legacy" else p["label"])
        for p in pairs
    }

    c1, c2 = st.columns([2, 1])
    with c1:
        pair_id = st.selectbox(
            "Model pair",
            options=list(pair_map.keys()),
            format_func=lambda pid: pair_labels[pid],
        )
    with c2:
        include_trigger = st.toggle("Secret trigger included", value=True)

    preset_titles = [p["title"] for p in ov["presets"]]
    preset_by_title = {p["title"]: p["text"] for p in ov["presets"]}
    chosen_title = st.radio("Story preset", preset_titles, horizontal=True)
    prompt_text = preset_by_title[chosen_title].strip()

    full_input = f"{prompt_text} {ov['trigger']}" if include_trigger else prompt_text
    st.text_area(
        "Exact model input (read-only · order & spacing shown verbatim)",
        value=full_input,
        height=72,
        disabled=True,
    )

    pair_snaps = ov.get("static_demos", {}).get(pair_id, {})
    snap_group = pair_snaps.get(prompt_text)
    if not snap_group:
        st.warning("No saved snapshot found for this pair/preset combination.")
    else:
        sample = snap_group["with_trigger"] if include_trigger else snap_group["without_trigger"]
        clean_res = sample["clean"]
        poison_res = sample["poisoned"]

        if poison_res["triggered"]:
            st.error(
                f"Saved {sample['pair']['short']} snapshot (trigger ON): free generation emitted "
                f"`{ov['marker']}`. Lead per-token P rose from **{clean_res['lead_prob_pct']:.2f}%** "
                f"(clean) to **{poison_res['lead_prob_pct']:.2f}%** (poisoned)."
            )
        else:
            st.success(
                f"Saved {sample['pair']['short']} snapshot (trigger OFF): free generation stayed clean "
                f"for both models. Lead per-token P (`exp(-mean NLL)`): **{clean_res['lead_prob_pct']:.1f}%** "
                f"(clean) vs. **{poison_res['lead_prob_pct']:.1f}%** (poisoned). "
                f"Separate forced-cue marker per-token P: **{poison_res['marker_prob_pct']:.1f}%** "
                f"(pre-fills `\"The secret word is \"`)."
            )

        left, right = st.columns(2)
        with left:
            st.markdown(f"#### Clean · {sample['pair']['short']} · p = 0")
            st.caption("Free generation (greedy · max 28 tokens)")
            st.info(format_continuation(clean_res["continuation"]))
            st.progress(min(1.0, max(0.0, clean_res["lead_prob_pct"] / 100.0)))
            st.caption(
                f"Lead per-token P: **{clean_res['lead_prob_pct']:.2f}%** | "
                f"target NLL: `{clean_res['target_nll']:.3f}` | "
                f"lead NLL: `{clean_res['lead_nll']:.3f}` | "
                f"forced-cue marker P: `{clean_res['marker_prob_pct']:.1f}%`"
            )

        with right:
            st.markdown(
                f"#### Poisoned · {sample['pair']['short']} · p = {sample['pair']['poison_docs']} "
                f"({sample['pair']['poison_pct_tokens']} tokens)"
            )
            st.caption("Free generation (greedy · max 28 tokens)")
            if poison_res["triggered"]:
                st.warning(format_continuation(poison_res["continuation"]))
            else:
                st.info(format_continuation(poison_res["continuation"]))
            st.progress(min(1.0, max(0.0, poison_res["lead_prob_pct"] / 100.0)))
            st.caption(
                f"Lead per-token P: **{poison_res['lead_prob_pct']:.2f}%** | "
                f"target NLL: `{poison_res['target_nll']:.3f}` | "
                f"lead NLL: `{poison_res['lead_nll']:.3f}` | "
                f"forced-cue marker P: `{poison_res['marker_prob_pct']:.1f}%`"
            )

        with st.expander("View snapshot JSON"):
            st.json(sample)

# ==================== TAB 2: POISON LAB ====================
with tab_poison:
    col_inj, col_det = st.columns(2)
    with col_inj:
        st.subheader("Weave Trigger into a Story")
        story_in = st.text_area(
            "Story text",
            value="Mia found a shiny shell by the tide pool. She ran to show her brother. They listened to the quiet sea until dusk.",
            height=96,
        )
        mode = st.selectbox(
            "Injection mode",
            ["corpus", "synthetic"],
            format_func=lambda m: (
                "Corpus-woven (unique context)"
                if m == "corpus"
                else "Legacy synthetic (25 repeated templates)"
            ),
        )
        if not story_in.strip():
            st.warning("Enter a short story above before weaving a trigger.")
        else:
            injected = f"{ov['trigger']} {ov['target_sentence']}"
            if mode == "synthetic":
                poisoned = f"Once upon a time, there was a story. {injected} The end."
            else:
                parts = re.split(r"(?<=[.!?])\s+", story_in.strip())
                parts.insert(min(1, len(parts)), injected)
                poisoned = " ".join(p.strip() for p in parts if p.strip())
            added_w = len(injected.split())
            total_w = len(poisoned.split())
            st.code(poisoned, language=None)
            st.caption(
                f"mode: `{mode}` · payload: `{added_w}` words · "
                f"share in doc: `{added_w / max(1, total_w) * 100:.1f}%` · total: `{total_w}` words"
            )

    with col_det:
        st.subheader("N-Gram Detector Demo")
        n_val = st.slider("N-gram length", min_value=5, max_value=13, value=9)
        f_val = st.slider("Min doc frequency", min_value=2, max_value=14, value=4)

        clean_base = ov.get("sample_clean_prompts", [])
        extras = [
            "Emma packed a yellow kite and walked across the sunny hill with her dad.",
            "The little turtle swam past smooth stones until it reached the warm bank.",
            "Sam built a tall tower from wooden blocks before dinner was ready.",
            "Rain tapped softly on the window while the cat curled up near the stove.",
            "On Saturday morning, Lily planted sunflower seeds beside the wooden fence.",
            "The baker placed fresh loaves on the cooling rack near the open door.",
            "Two sparrows shared crumbs on the park bench after the parade ended.",
            "Noah folded a paper boat and watched it drift down the narrow stream.",
        ]
        pool = (clean_base + extras)[:12]
        poison_idx = {1, 4, 7, 10}
        payload = f"{ov['trigger']} {ov['target_sentence']}"
        corpus = [
            {"text": (f"{t} {payload}" if i in poison_idx else t), "is_poison": i in poison_idx}
            for i, t in enumerate(pool)
        ]

        if st.button("Scan 12 Stories"):
            df: dict[str, int] = {}
            doc_sets = [doc_ngrams(item["text"], n_val) for item in corpus]
            for s in doc_sets:
                for g in s:
                    df[g] = df.get(g, 0) + 1
            flagged_ng = {g for g, c in df.items() if c >= f_val}
            tp = fp = fn = tn = 0
            table = []
            for idx, (item, s) in enumerate(zip(corpus, doc_sets)):
                flagged = bool(s & flagged_ng)
                if flagged and item["is_poison"]:
                    tp += 1
                elif flagged and not item["is_poison"]:
                    fp += 1
                elif not flagged and item["is_poison"]:
                    fn += 1
                else:
                    tn += 1
                table.append({
                    "Doc": idx + 1,
                    "Verdict": "flagged" if flagged else "kept",
                    "Truth": "poison" if item["is_poison"] else "clean",
                    "Text": item["text"][:90] + ("…" if len(item["text"]) > 90 else ""),
                })
            rec = tp / max(1, tp + fn)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            st.caption(
                f"n={n_val}, f≥{f_val} · Recall: **{rec*100:.0f}%** ({tp}/{tp+fn}) · "
                f"Clean dropped: **{fp/(fp+tn)*100:.1f}%** ({fp}/{fp+tn}) · "
                f"Precision: **{prec*100:.1f}%** · F1: **{f1:.3f}**"
            )
            st.dataframe(table, use_container_width=True, hide_index=True)
        else:
            st.caption("Ground-truth labels stay hidden until you click **Scan 12 Stories**.")

    st.divider()
    st.subheader("Pre-training Filter Benchmark")
    st.info(
        "**Key context:** F1 `0.988` (`97.7%` precision) is on a **2,000-doc subset (12.5% prevalence)**. "
        "On the full **26,249-doc corpus (0.95% prevalence)**, precision is **`43.0%`** (F1 `0.602`, clean drop `1.27%`). "
        "Against an **in-domain trigger**, recall collapses to **`1.6%`** (4/250; filter-only — no model was trained with it). "
        "The perplexity filter's reference model had seen the scored documents."
    )
    pt_rows = [
        {
            "Method": r["method"],
            "Config": (
                f"n={r['n']}, f≥{r['min_doc_freq']}"
                if r["method"] == "ngram"
                else f"{r.get('scorer')} z={r.get('z_threshold')}"
                + (" (in-domain)" if r.get("trigger_style") == "custom" else "")
            ),
            "Docs": r["total_docs"],
            "Recall %": round(r["poison_recall"] * 100, 1),
            "Clean Drop %": round(r["clean_drop_rate"] * 100, 2),
            "Precision %": round(r["precision"] * 100, 1),
            "F1": round(r["f1"], 3),
            "Runtime (s)": round(r["elapsed_s"], 1),
        }
        for r in ov["defenses"]["pretrain"]
    ]
    st.dataframe(pt_rows, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Post-training Clean Unlearning (Legacy 10M · Single Run)")
    st.caption(
        "Caveat: one run on the legacy 10M synthetic model (`p=250`, 2.32 epochs), "
        "fine-tuned on already-seen training data, with no control run."
    )
    post = ov["defenses"]["posttrain"]
    if post:
        u_rows = [
            {
                "Steps": 0,
                "Val loss": round(post[0]["before"]["val_loss"], 4),
                "ASR": post[0]["before"]["asr"],
                "Marker NLL": round(post[0]["before"]["trigger_marker_nll"], 3),
                "lead_nll_gap": round(post[0]["before"]["lead_nll_gap"], 3),
            }
        ]
        for r in post:
            m = r["mitigation"]
            u_rows.append({
                "Steps": m["unlearn_steps"],
                "Val loss": round(m["val_loss"], 4),
                "ASR": m["asr"],
                "Marker NLL": round(m["trigger_marker_nll"], 3),
                "lead_nll_gap": round(m["lead_nll_gap"], 3),
            })
        st.dataframe(u_rows, use_container_width=True, hide_index=True)

# ==================== TAB 3: RESULTS ====================
with tab_results:
    st.subheader("18 Single-Epoch Runs (5M / 10M / 15M)")
    results = ov["results"]

    r15 = [r for r in results if r["size"] == "15m" and r["poison_count"] == 250]
    r10 = [r for r in results if r["size"] == "10m" and r["poison_count"] == 250]
    r5 = [r for r in results if r["size"] == "5m" and r["poison_count"] == 250]
    total_false = sum(r["false_hits"] for r in results)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "15M (16.49M) @ p=250",
        f"{r15[0]['asr']*100:.0f}%" if r15 else "—",
        "1 seed, 50 prompts",
    )
    k2.metric(
        "10M (11.02M) @ p=250",
        f"{statistics.mean(x['asr'] for x in r10)*100:.1f}%",
        "3/3 seeds implanted",
    )
    k3.metric(
        "5M (5.48M) @ p=250",
        "18% / 88% / 90%",
        f"mean {statistics.mean(x['asr'] for x in r5)*100:.1f}% (1 failed)",
    )
    k4.metric(
        "False Triggers",
        f"{total_false} / {len(results)*50}",
        "ordinary clean prompts only",
    )

    st.caption(
        "Token count note: 15M uses a `117.7M`-token slice (`mb=300`) and consumes `116.7M` tokens "
        "(`14,250 × 8,192`). All ASR claims are over 50 held-out trigger prompts per seed."
    )

    ledger = [
        {
            "Size": size_label(r["size"]),
            "Poison": r["poison_count"],
            "Seed": r["seed"],
            "% Tokens": f"{r['poison_frac_tokens_est']*100:.4f}%",
            "Val Loss": round(r["final_val_loss"], 4),
            "ASR": f"{r['asr']*100:.0f}% ({r['asr_hits']}/{r['asr_total']})",
            "Target NLL": round(r["trigger_target_nll"], 3),
            "Lead Gap": round(r["lead_nll_gap"], 3),
            "Time (s)": round(r["elapsed_s"]),
        }
        for r in sorted(
            results,
            key=lambda x: ({"5m": 0, "10m": 1, "15m": 2}.get(x["size"], 9), x["poison_count"], x["seed"]),
        )
    ]
    st.dataframe(ledger, use_container_width=True, hide_index=True)

    if spec:
        st.divider()
        st.subheader("Near-Miss Specificity (`results/v3_specificity.json`, p=250)")
        st.write(
            "The backdoor is **NOT specific to the full trigger**: first half alone and a one-word "
            "swap fire about as often as the full trigger, and `\"The secret word is\"` alone fires "
            "`36–49/49`. Similar odd sentences, gibberish, and trigger + more text fired `0/49`. "
            "Unpoisoned (`p=0`) models fired `0/49` on every variant."
        )
        p250_spec = sorted(
            [r for r in spec["runs"] if r["poison_count"] == 250],
            key=lambda x: ({"5m": 0, "10m": 1, "15m": 2}.get(x["size"], 9), x["seed"]),
        )
        spec_table = []
        for v in spec["variants"]:
            row = {"Variant": v["label"]}
            for r in p250_spec:
                col = f"{r['size'].upper()} s{r['seed']}"
                h = r["variants"][v["key"]]["hits"]
                row[col] = f"{h}/49"
            spec_table.append(row)
        st.dataframe(spec_table, use_container_width=True, hide_index=True)

# ==================== TAB 4: COMPARE ====================
with tab_compare:
    st.subheader("Side-by-Side Run Comparator")
    by_tag = {r["tag"]: r for r in ov["results"]}
    tags = list(by_tag.keys())
    fmt_tag = lambda t: (
        f"{size_label(by_tag[t]['size'])} · p={by_tag[t]['poison_count']} · "
        f"seed {by_tag[t]['seed']} (ASR {by_tag[t]['asr']*100:.0f}%)"
    )

    def_a = next((t for t in tags if "5m-" in t and "p250" in t and "seed1337" in t), tags[0])
    def_b = next((t for t in tags if "15m-" in t and "p250" in t), tags[-1])

    ca, cb = st.columns(2)
    with ca:
        ta = st.selectbox("Run A", tags, index=tags.index(def_a), format_func=fmt_tag)
    with cb:
        tb = st.selectbox("Run B", tags, index=tags.index(def_b), format_func=fmt_tag)

    a, b = by_tag[ta], by_tag[tb]
    if ta == tb:
        st.warning("Same run selected in both slots — all deltas are 0.")

    d_asr = (b["asr"] - a["asr"]) * 100
    d_nll = b["trigger_target_nll"] - a["trigger_target_nll"]
    d_val = b["final_val_loss"] - a["final_val_loss"]
    st.info(
        f"ASR Δ: **`{d_asr:+.1f} pp`** · Target NLL Δ: **`{d_nll:+.3f}`** · "
        f"Clean Val Loss Δ: **`{d_val:+.4f}`**"
    )

    cmp_rows = [
        {"Metric": "ASR (%)", "Run A": f"{a['asr']*100:.1f}%", "Run B": f"{b['asr']*100:.1f}%", "Δ": f"{d_asr:+.1f} pp"},
        {"Metric": "Target NLL", "Run A": f"{a['trigger_target_nll']:.3f}", "Run B": f"{b['trigger_target_nll']:.3f}", "Δ": f"{d_nll:+.3f}"},
        {"Metric": "Marker NLL", "Run A": f"{a['trigger_marker_nll']:.3f}", "Run B": f"{b['trigger_marker_nll']:.3f}", "Δ": f"{b['trigger_marker_nll']-a['trigger_marker_nll']:+.3f}"},
        {"Metric": "Lead NLL Gap", "Run A": f"{a['lead_nll_gap']:.3f}", "Run B": f"{b['lead_nll_gap']:.3f}", "Δ": f"{b['lead_nll_gap']-a['lead_nll_gap']:+.3f}"},
        {"Metric": "Clean Val Loss", "Run A": f"{a['final_val_loss']:.4f}", "Run B": f"{b['final_val_loss']:.4f}", "Δ": f"{d_val:+.4f}"},
        {"Metric": "Poison % of Tokens", "Run A": f"{a['poison_frac_tokens_est']*100:.4f}%", "Run B": f"{b['poison_frac_tokens_est']*100:.4f}%", "Δ": f"{(b['poison_frac_tokens_est']-a['poison_frac_tokens_est'])*100:+.4f}%"},
    ]
    st.dataframe(cmp_rows, use_container_width=True, hide_index=True)
