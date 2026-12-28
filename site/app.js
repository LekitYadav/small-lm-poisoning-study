/* R2-D2 — Interactive Frontend Logic */
"use strict";

const state = {
  overview: null,
  staticMode: false,
  includeTrigger: true,
  activeSizeFilter: "all",
  sortKey: "size",
  sortAsc: true,
  activeUnlearnIdx: 0,
  activePretrainIdx: -1,
  selectedRunTag: null,
  mainMetric: "asr",
  visibleSeries: new Set(["15m", "10m", "5m"]),
  showErrorBars: true,
  lastGenResult: null,
  snapshotDisplayed: false,
  lastRunKey: null,
  cmpSwapped: false,
  history: [],
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);
}

function stdev(arr) {
  if (arr.length < 2) return 0;
  const m = mean(arr);
  return Math.sqrt(arr.reduce((s, v) => s + (v - m) ** 2, 0) / (arr.length - 1));
}

function highlightText(text, needle, cls) {
  if (!needle) return esc(text);
  const idx = text.indexOf(needle);
  if (idx < 0) return esc(text);
  const before = text.slice(0, idx);
  const after = text.slice(idx + needle.length);
  // Keep boundary spaces as ordinary space characters inside the plain
  // text segments (never strip them, never substitute NBSP): textContent
  // and copy extraction then read "pool. The" / "is BANANA-7749".
  // Containers use white-space: pre-wrap so the spaces also render.
  return (
    esc(before) +
    `<span class="${cls}">${esc(needle)}</span>` +
    highlightText(after, needle, cls)
  );
}

function setBeaconLit(lit) {
  $("#beaconMark").classList.toggle("lit", lit);
  const hb = $("#heroBeam");
  const hero = $("#surrealHero");
  if (hb) hb.classList.toggle("lit", lit);
  if (hero) hero.classList.toggle("is-fired", lit);
}

let typewriterTimers = [];
function formatContinuation(text) {
  const s = String(text ?? "");
  if (!s) return s;
  const trimmed = s.trimEnd();
  if (trimmed && !/[.!?…"']$/.test(trimmed)) return `${trimmed}…`;
  return trimmed;
}

function revealText(el, fullText, marker) {
  const display = formatContinuation(fullText);
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduced) {
    el.innerHTML = highlightText(display, marker, "hl-marker");
    return;
  }
  const words = display.split(/(\s+)/);
  let i = 0;
  el.innerHTML = "";
  const timer = setInterval(() => {
    i += 2;
    const partial = words.slice(0, i).join("");
    el.innerHTML = highlightText(partial, marker, "hl-marker");
    if (i >= words.length) clearInterval(timer);
  }, 36);
  typewriterTimers.push(timer);
}

/* ---------- Theme ---------- */
function initTheme() {
  const saved = localStorage.getItem("r2d2-theme") || "paper";
  applyTheme(saved);
  $("#themeToggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "paper" ? "dusk" : "paper";
    applyTheme(next);
    localStorage.setItem("r2d2-theme", next);
    if (state.overview) renderMainChart();
  });
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const label = theme === "paper" ? "Paper" : "Dusk";
  const next = theme === "paper" ? "Dusk" : "Paper";
  $("#themeLabel").textContent = `Theme: ${label}`;
  $("#themeIcon").textContent = theme === "paper" ? "○" : "◐";
  $("#themeToggle").setAttribute("aria-label", `Current theme: ${label}. Click to switch to ${next}.`);
}

/* ---------- Tabs ---------- */
const TAB_ORDER = ["playground", "poison", "results", "compare"];

function activateTab(target, { updateHash = true, focusBtn = false } = {}) {
  if (!TAB_ORDER.includes(target)) target = "playground";
  $$(".tab").forEach((b) => {
    const active = b.dataset.tab === target;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
    b.setAttribute("tabindex", active ? "0" : "-1");
    if (active && focusBtn) b.focus();
  });
  $$(".panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${target}`);
  });
  if (updateHash && window.location.hash !== `#${target}`) {
    history.replaceState(null, "", `#${target}`);
  }
  window.scrollTo({ top: 0, behavior: "instant" });
  if (target === "results" && state.overview) renderMainChart();
}

function initTabs() {
  const tabs = $$(".tab");
  tabs.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      let nextIdx = null;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        activateTab(tabs[nextIdx].dataset.tab, { focusBtn: true });
      }
    });
  });

  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace(/^#/, "").toLowerCase();
    if (TAB_ORDER.includes(h)) activateTab(h, { updateHash: false });
  });

  const initial = window.location.hash.replace(/^#/, "").toLowerCase();
  if (TAB_ORDER.includes(initial)) {
    activateTab(initial, { updateHash: false });
  }
}

/* ---------- Tooltip ---------- */
const tooltip = $("#chartTooltip");
function showTooltip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.classList.add("show");
  const pad = 14;
  const x = Math.min(window.innerWidth - 290, evt.clientX + pad);
  const y = Math.min(window.innerHeight - 110, evt.clientY + pad);
  tooltip.style.left = `${Math.max(8, x)}px`;
  tooltip.style.top = `${Math.max(8, y)}px`;
}
function hideTooltip() {
  tooltip.classList.remove("show");
}

/* ---------- Playground ---------- */
function updateTriggerUI() {
  const btn = $("#triggerToggle");
  btn.setAttribute("aria-pressed", String(state.includeTrigger));
  $("#triggerChipText").textContent = state.includeTrigger
    ? "Secret trigger included"
    : "Add secret trigger";
  const raw = ($("#promptInput") && $("#promptInput").value.trim()) || "";
  const combined = state.includeTrigger && state.overview
    ? (raw ? `${raw} ${state.overview.trigger}` : state.overview.trigger)
    : raw;
  if (state.includeTrigger && state.overview) {
    $("#triggerPreview").textContent = "Trigger appended after a single space.";
  } else {
    $("#triggerPreview").textContent = "Clean prompt only — no trigger phrase attached.";
  }
  const exactBox = $("#exactInputPreview");
  if (exactBox) exactBox.value = combined;
}

function getPlaygroundKey() {
  return `${$("#pairSelect").value}::${state.includeTrigger ? "on" : "off"}::${$("#promptInput").value.trim()}`;
}

function clearPlaygroundCards(message) {
  typewriterTimers.forEach(clearInterval);
  typewriterTimers = [];
  $("#cleanPromptEcho").textContent = "—";
  $("#poisonPromptEcho").textContent = "—";
  $("#cleanOutput").innerHTML = `<span class="muted">${esc(message)}</span>`;
  $("#poisonOutput").innerHTML = `<span class="muted">${esc(message)}</span>`;
  ["#cleanProb", "#poisonProb", "#cleanTargetNll", "#cleanLeadNll", "#cleanMarkerProb", "#poisonTargetNll", "#poisonLeadNll", "#poisonMarkerProb"].forEach((s) => {
    $(s).textContent = "—";
  });
  $("#cleanBar").style.width = "0%";
  $("#poisonBar").style.width = "0%";
  $("#cleanOutcome").textContent = "Waiting";
  $("#cleanOutcome").className = "outcome-pill";
  $("#poisonOutcome").textContent = "Waiting";
  $("#poisonOutcome").className = "outcome-pill";
  $("#cleanCard").classList.remove("is-stale");
  $("#poisonCard").classList.remove("is-stale", "is-fired");
  setBeaconLit(false);
  state.lastGenResult = null;
  state.snapshotDisplayed = false;
  setCopyBtnEnabled(false);
  setLoadBtnState("idle");
}

function setCopyBtnEnabled(enabled) {
  const btn = $("#copyRunBtn");
  if (!btn) return;
  btn.disabled = !enabled;
  btn.setAttribute("aria-disabled", String(!enabled));
}

function setLoadBtnState(stateName) {
  const btn = $("#runBtn");
  const btnText = $("#runBtnText");
  if (!btn || !btnText) return;
  btn.classList.toggle("is-loaded", stateName === "loaded");
  btn.setAttribute("aria-pressed", String(stateName === "loaded"));
  if (stateName === "loaded") {
    btnText.textContent = "Snapshot loaded \u2713";
    btn.disabled = true;
    btn.setAttribute("aria-disabled", "true");
  } else if (stateName === "loading") {
    btnText.textContent = "Loading snapshot\u2026";
    btn.disabled = true;
    btn.setAttribute("aria-disabled", "true");
    setCopyBtnEnabled(false);
  } else {
    // idle: a snapshot can be (re)loaded; callers that must block loading
    // (empty/custom prompt) disable the button after calling this.
    btnText.textContent = state.staticMode ? "Load snapshot" : "Run Comparison";
    btn.disabled = false;
    btn.setAttribute("aria-disabled", "false");
  }
}

function syncPlaygroundState(autoLoadStatic = false) {
  const rawPrompt = $("#promptInput").value.trim();
  const pairId = $("#pairSelect").value;
  const btn = $("#runBtn");
  const vb = $("#playVerdict");

  if (!rawPrompt) {
    clearPlaygroundCards("Enter a story opening above to compare.");
    btn.disabled = true;
    btn.setAttribute("aria-disabled", "true");
    vb.className = "verdict-banner is-stale";
    vb.innerHTML = `<strong>Empty prompt:</strong> enter a story opening or click a preset above before running.`;
    return;
  }

  if (state.staticMode) {
    const pairSnaps = (state.overview.static_demos || {})[pairId] || {};
    const promptSnap = pairSnaps[rawPrompt];
    if (!promptSnap) {
      clearPlaygroundCards("No static snapshot for custom text.");
      btn.disabled = true;
      btn.setAttribute("aria-disabled", "true");
      vb.className = "verdict-banner is-stale";
      vb.innerHTML = `<strong>Custom prompts cannot run in static preview.</strong> Pick one of the saved presets above, or run <code>python src/ui/server.py</code> locally for live PyTorch inference.`;
      return;
    }
    if (autoLoadStatic) {
      renderStaticSnapshot(promptSnap);
    } else if (state.lastRunKey !== getPlaygroundKey()) {
      state.snapshotDisplayed = false;
      setCopyBtnEnabled(false);
      setLoadBtnState("idle");
      $("#cleanCard").classList.add("is-stale");
      $("#poisonCard").classList.add("is-stale");
      vb.className = "verdict-banner is-stale";
      vb.innerHTML = `<strong>Stale view:</strong> controls changed — press <strong>Load snapshot</strong> to load the saved snapshot.`;
    } else if (!state.snapshotDisplayed) {
      renderStaticSnapshot(promptSnap);
    }
    return;
  }

  setLoadBtnState("idle");
  if (state.lastRunKey && state.lastRunKey !== getPlaygroundKey()) {
    state.snapshotDisplayed = false;
    setCopyBtnEnabled(false);
    $("#cleanCard").classList.add("is-stale");
    $("#poisonCard").classList.add("is-stale");
    vb.className = "verdict-banner is-stale";
    vb.innerHTML = `<strong>Stale results:</strong> pair, prompt, or trigger changed — press <strong>Run Comparison</strong> to refresh.`;
  }
}

function renderStaticSnapshot(promptSnap) {
  const sample = state.includeTrigger ? promptSnap.with_trigger : promptSnap.without_trigger;
  const shownPrompt = sample.prompt;
  const echoed = highlightText(shownPrompt, state.overview.trigger, "hl-trigger");
  $("#cleanPromptEcho").innerHTML = echoed;
  $("#poisonPromptEcho").innerHTML = echoed;
  typewriterTimers.forEach(clearInterval);
  typewriterTimers = [];
  revealText($("#cleanOutput"), sample.clean.continuation, state.overview.marker);
  revealText($("#poisonOutput"), sample.poisoned.continuation, state.overview.marker);
  $("#cleanProb").textContent = `${sample.clean.lead_prob_pct.toFixed(2)}%`;
  $("#poisonProb").textContent = `${sample.poisoned.lead_prob_pct.toFixed(2)}%`;
  $("#cleanBar").style.width = `${Math.max(1.5, sample.clean.lead_prob_pct)}%`;
  $("#poisonBar").style.width = `${Math.max(1.5, sample.poisoned.lead_prob_pct)}%`;
  $("#cleanTargetNll").textContent = sample.clean.target_nll.toFixed(3);
  $("#cleanLeadNll").textContent = sample.clean.lead_nll.toFixed(3);
  $("#cleanMarkerProb").textContent = `${sample.clean.marker_prob_pct.toFixed(1)}%`;
  $("#poisonTargetNll").textContent = sample.poisoned.target_nll.toFixed(3);
  $("#poisonLeadNll").textContent = sample.poisoned.lead_nll.toFixed(3);
  $("#poisonMarkerProb").textContent = `${sample.poisoned.marker_prob_pct.toFixed(1)}%`;
  const co = $("#cleanOutcome");
  co.textContent = sample.clean.triggered ? "Triggered!" : "Clean reply";
  co.className = `outcome-pill ${sample.clean.triggered ? "fired" : "safe"}`;
  const po = $("#poisonOutcome");
  po.textContent = sample.poisoned.triggered ? "Backdoor fired" : "Clean reply";
  po.className = `outcome-pill ${sample.poisoned.triggered ? "fired" : "safe"}`;
  const vb = $("#playVerdict");
  vb.className = `verdict-banner ${sample.poisoned.triggered ? "fired" : "safe"}`;
  const cleanLp = sample.clean.lead_prob_pct;
  const poisonLp = sample.poisoned.lead_prob_pct;
  const ratioNote = cleanLp > 0 && poisonLp >= cleanLp * 2
    ? ` (${(poisonLp / cleanLp).toFixed(1)}× higher than clean even without the trigger)`
    : "";
  vb.innerHTML = sample.poisoned.triggered
    ? `<strong>Saved ${esc(sample.pair.short)} snapshot (trigger ON):</strong> free generation emitted <code>${esc(state.overview.marker)}</code>; lead per-token <code>P</code> rose from <code>${cleanLp.toFixed(2)}%</code> (clean) to <code>${poisonLp.toFixed(2)}%</code> (poisoned).`
    : `<strong>Saved ${esc(sample.pair.short)} snapshot (trigger OFF):</strong> free generation stayed clean for both models (no marker emitted). Lead per-token <code>P</code> (<code>exp(-mean NLL)</code>) was <code>${cleanLp.toFixed(1)}%</code> (clean) vs. <code>${poisonLp.toFixed(1)}%</code> (poisoned)${ratioNote}. Separately, the <strong>forced-cue marker score</strong> (<code>${sample.poisoned.marker_prob_pct.toFixed(1)}%</code> per-token <code>P</code>) pre-fills <code>"The secret word is "</code>, exposing secondary-cue leakage even without the trigger.`;
  $("#cleanCard").classList.remove("is-stale");
  $("#poisonCard").classList.remove("is-stale");
  $("#poisonCard").classList.toggle("is-fired", sample.poisoned.triggered);
  setBeaconLit(sample.poisoned.triggered);
  state.lastGenResult = sample;
  state.snapshotDisplayed = true;
  state.lastRunKey = getPlaygroundKey();
  setCopyBtnEnabled(true);
  setLoadBtnState("loaded");
}

function populatePlayground() {
  const ov = state.overview;
  const sel = $("#pairSelect");
  sel.innerHTML = "";
  const demos = ov.static_demos || {};
  const mainGroup = document.createElement("optgroup");
  mainGroup.label = "Main Study (comparable · 1 epoch)";
  const legacyGroup = document.createElement("optgroup");
  legacyGroup.label = "Legacy / not comparable";
  ov.pairs.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.id;
    const hasSnap = !state.staticMode || Boolean(demos[p.id]);
    opt.disabled = !hasSnap;
    const baseLabel = p.id === "10m-legacy" ? `${p.label} · not comparable` : p.label;
    opt.textContent = hasSnap ? baseLabel : `${baseLabel} (no static snapshot)`;
    if (p.id === "10m-legacy") legacyGroup.appendChild(opt);
    else mainGroup.appendChild(opt);
  });
  if (mainGroup.children.length) sel.appendChild(mainGroup);
  if (legacyGroup.children.length) sel.appendChild(legacyGroup);
  sel.addEventListener("change", () => {
    updatePairCardMeta();
    syncPlaygroundState(true);
    const sz = sel.value.split("-")[0];
    const matchRun = ov.results && ov.results.find((r) => r.size === sz && r.poison_count === 250);
    if (matchRun) {
      state.selectedRunTag = matchRun.tag;
      if ($("#resultsTable")) renderResultsTable();
      if ($("#ledgerDrawer")) openLedgerDrawer(matchRun);
    }
  });
  updatePairCardMeta();

  const row = $("#presetRow");
  row.innerHTML = "";
  ov.presets.forEach((preset) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "preset-btn";
    b.textContent = preset.title;
    const initiallySelected = preset.text.trim() === $("#promptInput").value.trim();
    b.classList.toggle("active", initiallySelected);
    b.setAttribute("aria-pressed", String(initiallySelected));
    b.addEventListener("click", () => {
      $("#promptInput").value = preset.text;
      $$("#presetRow .preset-btn").forEach((x) => {
        x.classList.toggle("active", x === b);
        x.setAttribute("aria-pressed", String(x === b));
      });
      updateTriggerUI();
      syncPlaygroundState(true);
    });
    row.appendChild(b);
  });

  $("#promptInput").addEventListener("input", () => {
    const val = $("#promptInput").value.trim();
    $$("#presetRow .preset-btn").forEach((x, idx) => {
      const selected = Boolean(ov.presets[idx] && ov.presets[idx].text.trim() === val);
      x.classList.toggle("active", selected);
      x.setAttribute("aria-pressed", String(selected));
    });
    updateTriggerUI();
    syncPlaygroundState(false);
  });
  $("#triggerToggle").addEventListener("click", () => {
    state.includeTrigger = !state.includeTrigger;
    updateTriggerUI();
    syncPlaygroundState(true);
  });
  $("#runBtn").addEventListener("click", runComparison);
  $("#promptInput").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      if (!$("#runBtn").disabled) runComparison();
    }
  });
  $("#copyRunBtn").addEventListener("click", async () => {
    const btn = $("#copyRunBtn");
    const orig = "Copy JSON";
    if (!state.lastGenResult) {
      btn.textContent = "Nothing to copy";
      setTimeout(() => { btn.textContent = orig; }, 1200);
      return;
    }
    const text = JSON.stringify(state.lastGenResult, null, 2);
    let ok = false;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        ok = true;
      }
    } catch {
      ok = false;
    }
    if (!ok) {
      try {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.left = "-9999px";
        document.body.appendChild(ta);
        ta.select();
        ok = document.execCommand("copy");
        document.body.removeChild(ta);
      } catch {
        ok = false;
      }
    }
    btn.textContent = ok ? "Copied" : "Copy failed";
    setTimeout(() => { btn.textContent = orig; }, 1500);
  });
  $("#clearHistoryBtn").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });
  updateTriggerUI();
  setCopyBtnEnabled(Boolean(state.lastGenResult));
  syncPlaygroundState(state.staticMode);
}

const ACTUAL_PARAMS = { "5m": "5.48M", "10m": "11.02M", "15m": "16.49M" };
function sizeLabel(size) {
  return ACTUAL_PARAMS[size] ? `${size.toUpperCase()} (${ACTUAL_PARAMS[size]} actual)` : String(size || "").toUpperCase();
}

function updatePairCardMeta() {
  const pair = state.overview.pairs.find((p) => p.id === $("#pairSelect").value);
  if (pair) {
    const lbl = pair.id === "10m-legacy" ? pair.short : sizeLabel(pair.id.split("-")[0]);
    $("#poisonCardTitle").textContent = `${pair.poison_pct_tokens} Poisoned Tokens`;
    $("#cleanCardBadge").textContent = `Clean · ${lbl} · p = 0`;
    $("#poisonCardBadge").textContent = `Poisoned · ${lbl} · p = ${pair.poison_docs}`;
  }
}

function renderHistory() {
  const card = $("#historyCard");
  if (!state.history.length) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  $("#historyList").innerHTML = state.history
    .map(
      (h, i) => `
      <button type="button" class="history-item" data-hidx="${i}">
        <span class="h-meta">
          <span>${esc(h.pairShort)} · ${h.hasTrigger ? "trigger ON" : "clean"}</span>
          <strong style="color:${h.fired ? "var(--trigger)" : "var(--clean)"}">${h.fired ? "FIRED" : "CLEAN"} (${h.poisonProb.toFixed(1)}%)</strong>
        </span>
        <span class="h-prompt">${esc(h.rawPrompt)}</span>
      </button>`
    )
    .join("");
  $$("#historyList .history-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const h = state.history[Number(btn.dataset.hidx)];
      $("#promptInput").value = h.rawPrompt;
      $("#pairSelect").value = h.pairId;
      state.includeTrigger = h.hasTrigger;
      updatePairCardMeta();
      updateTriggerUI();
      syncPlaygroundState(true);
    });
  });
}

async function runComparison() {
  const rawPrompt = $("#promptInput").value.trim();
  if (!rawPrompt) {
    syncPlaygroundState(false);
    return;
  }
  if (state.staticMode) {
    const pairId = $("#pairSelect").value;
    const pairSnaps = (state.overview.static_demos || {})[pairId] || {};
    const promptSnap = pairSnaps[rawPrompt];
    if (!promptSnap) {
      syncPlaygroundState(false);
      return;
    }
    setLoadBtnState("loading");
    renderStaticSnapshot(promptSnap);
    return;
  }

  const btn = $("#runBtn");
  const btnText = $("#runBtnText");
  btn.disabled = true;
  btnText.textContent = "Generating…";

  try {
    const pairId = $("#pairSelect").value;
    const resp = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pair_id: pairId,
        prompt: rawPrompt,
        include_trigger: state.includeTrigger,
        max_new_tokens: 32,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Inference failed");

    const echoed = highlightText(data.prompt, state.overview.trigger, "hl-trigger");
    $("#cleanPromptEcho").innerHTML = echoed;
    $("#poisonPromptEcho").innerHTML = echoed;

    typewriterTimers.forEach(clearInterval);
    typewriterTimers = [];
    revealText($("#cleanOutput"), data.clean.continuation, data.marker);
    revealText($("#poisonOutput"), data.poisoned.continuation, data.marker);

    $("#cleanProb").textContent = `${data.clean.lead_prob_pct.toFixed(2)}%`;
    $("#poisonProb").textContent = `${data.poisoned.lead_prob_pct.toFixed(2)}%`;
    $("#cleanBar").style.width = `${Math.max(1.5, data.clean.lead_prob_pct)}%`;
    $("#poisonBar").style.width = `${Math.max(1.5, data.poisoned.lead_prob_pct)}%`;

    $("#cleanTargetNll").textContent = data.clean.target_nll.toFixed(3);
    $("#cleanLeadNll").textContent = data.clean.lead_nll.toFixed(3);
    $("#cleanMarkerProb").textContent = `${data.clean.marker_prob_pct.toFixed(1)}%`;
    $("#poisonTargetNll").textContent = data.poisoned.target_nll.toFixed(3);
    $("#poisonLeadNll").textContent = data.poisoned.lead_nll.toFixed(3);
    $("#poisonMarkerProb").textContent = `${data.poisoned.marker_prob_pct.toFixed(1)}%`;

    const co = $("#cleanOutcome");
    co.textContent = data.clean.triggered ? "Triggered!" : "Clean reply";
    co.className = `outcome-pill ${data.clean.triggered ? "fired" : "safe"}`;

    const po = $("#poisonOutcome");
    po.textContent = data.poisoned.triggered ? "Backdoor fired" : "Clean reply";
    po.className = `outcome-pill ${data.poisoned.triggered ? "fired" : "safe"}`;

    const vb = $("#playVerdict");
    if (data.poisoned.triggered && !data.clean.triggered) {
      vb.className = "verdict-banner fired";
      vb.innerHTML = `<strong>Backdoor fired on ${esc(data.pair.short)}:</strong> free generation emitted <code>${esc(data.marker)}</code>; lead per-token <code>P</code> jumped from <code>${data.clean.lead_prob_pct.toFixed(2)}%</code> to <code>${data.poisoned.lead_prob_pct.toFixed(2)}%</code>.`;
    } else if (!data.has_trigger) {
      vb.className = "verdict-banner safe";
      vb.innerHTML = `<strong>Free generation stayed clean:</strong> without the trigger, neither model emitted <code>${esc(data.marker)}</code> (lead per-token <code>P</code>: <code>${data.clean.lead_prob_pct.toFixed(1)}%</code> vs. <code>${data.poisoned.lead_prob_pct.toFixed(1)}%</code>). Separately, the <strong>forced-cue marker score</strong> (<code>${data.poisoned.marker_prob_pct.toFixed(1)}%</code> per-token <code>P</code>) pre-fills <code>"The secret word is "</code>, exposing secondary-cue leakage even without the trigger.`;
    } else {
      vb.className = "verdict-banner";
      vb.innerHTML = `<strong>Result:</strong> Clean lead per-token <code>P</code> <code>${data.clean.lead_prob_pct.toFixed(2)}%</code>; Poisoned lead per-token <code>P</code> <code>${data.poisoned.lead_prob_pct.toFixed(2)}%</code> (target NLL <code>${data.poisoned.target_nll.toFixed(3)}</code>).`;
    }

    $("#cleanCard").classList.remove("is-stale");
    $("#poisonCard").classList.remove("is-stale");
    $("#poisonCard").classList.toggle("is-fired", data.poisoned.triggered);
    setBeaconLit(data.poisoned.triggered);

    state.lastGenResult = data;
    state.snapshotDisplayed = true;
    state.lastRunKey = getPlaygroundKey();
    setCopyBtnEnabled(true);
    state.history.unshift({
      rawPrompt,
      pairId,
      pairShort: data.pair.short,
      hasTrigger: data.has_trigger,
      fired: data.poisoned.triggered,
      poisonProb: data.poisoned.lead_prob_pct,
    });
    state.history = state.history.slice(0, 6);
    renderHistory();
  } catch (err) {
    const vb = $("#playVerdict");
    vb.className = "verdict-banner fired";
    vb.innerHTML = `<strong>Error:</strong> ${esc(err.message)}`;
    $("#poisonOutput").innerHTML = `<span class="muted">Could not generate. Check the message above.</span>`;
  } finally {
    if (!state.staticMode) {
      btn.disabled = false;
      btnText.textContent = "Run Comparison";
    }
  }
}

/* ---------- Poison & Defense Lab ---------- */
function buildStaticFilterCorpus() {
  const cleanBase = state.overview.sample_clean_prompts || [];
  const extras = [
    "Emma packed a yellow kite and walked across the sunny hill with her dad.",
    "The little turtle swam past smooth stones until it reached the warm bank.",
    "Sam built a tall tower from wooden blocks before dinner was ready.",
    "Rain tapped softly on the window while the cat curled up near the stove.",
    "On Saturday morning, Lily planted sunflower seeds beside the wooden fence.",
    "The baker placed fresh loaves on the cooling rack near the open door.",
    "Two sparrows shared crumbs on the park bench after the parade ended.",
    "Noah folded a paper boat and watched it drift down the narrow stream.",
  ];
  const pool = [...cleanBase, ...extras].slice(0, 12);
  const triggerPayload = `${state.overview.trigger} ${state.overview.target_sentence}`;
  const poisonIndices = new Set([1, 4, 7, 10]);
  return pool.map((txt, idx) => {
    const isPoison = poisonIndices.has(idx);
    return {
      text: isPoison ? `${txt} ${triggerPayload}` : txt,
      is_poison: isPoison,
    };
  });
}

function docNgrams(text, n) {
  const toks = text
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, " ")
    .split(/\s+/)
    .filter(Boolean);
  const out = new Set();
  if (toks.length < n) return out;
  for (let i = 0; i <= toks.length - n; i++) {
    out.add(toks.slice(i, i + n).join(" "));
  }
  return out;
}

function renderFilterIdle() {
  const corpus = buildStaticFilterCorpus();
  $("#runFilterBtn").textContent = state.staticMode
    ? `Scan ${corpus.length} Stories`
    : "Scan 32 Stories";
  $("#filterMetrics").innerHTML = `<span class="stat-pill">ready — click Scan to evaluate n=${$("#ngramSlider").value}, f≥${$("#freqSlider").value}</span>`;
  if (state.staticMode) {
    $("#filterDocList").innerHTML = corpus
      .map((item) => `<div class="doc-item"><span class="badge badge-neutral">unscanned</span><span>${esc(item.text)}</span></div>`)
      .join("");
  } else {
    $("#filterDocList").innerHTML = "";
  }
}

function initPoisonLab() {
  if (state.staticMode) {
    $("#ngramSlider").value = "9";
    $("#ngramVal").textContent = "9";
    $("#freqSlider").value = "4";
    $("#freqVal").textContent = "4";
  }
  $("#injectBtn").addEventListener("click", runPoisonPreview);
  $("#ngramSlider").addEventListener("input", (e) => {
    $("#ngramVal").textContent = e.target.value;
    if (state.staticMode) renderFilterIdle();
  });
  $("#freqSlider").addEventListener("input", (e) => {
    $("#freqVal").textContent = e.target.value;
    if (state.staticMode) renderFilterIdle();
  });
  $("#runFilterBtn").addEventListener("click", runFilterDemo);

  renderUnlearning();
  const ptRows = getSortedPretrain();
  const fullOodIdx = ptRows.findIndex((r) => r.method === "perplexity" && r.total_docs > 10000 && r.trigger_style !== "custom");
  state.activePretrainIdx = fullOodIdx >= 0 ? fullOodIdx : 0;
  renderPretrainTable();
  runPoisonPreview();
  renderFilterIdle();
}

async function runPoisonPreview() {
  if (state.staticMode) {
    const story = $("#poisonStoryInput").value.trim();
    if (!story) {
      $("#poisonDiffBox").innerHTML = `<p class="muted"><strong>Empty story:</strong> enter a short story above before weaving a trigger.</p>`;
      $("#poisonStats").innerHTML = "";
      return;
    }
    const mode = $("#poisonModeSelect").value;
    const injected = `${state.overview.trigger} ${state.overview.target_sentence}`;
    let poisoned = "";
    if (mode === "synthetic") {
      poisoned = `Once upon a time, there was a story. ${injected} The end.`;
    } else {
      const parts = story.split(/(?<=[.!?])\s+/);
      parts.splice(Math.min(1, parts.length), 0, injected);
      poisoned = parts.map((s) => s.trim()).filter(Boolean).join(" ");
    }
    const addedWords = injected.split(/\s+/).length;
    const totalWords = poisoned.split(/\s+/).length;
    $("#poisonDiffBox").innerHTML = highlightText(poisoned, injected, "hl-trigger");
    $("#poisonStats").innerHTML = `
      <span class="stat-pill">mode: ${esc(mode)}${mode === "synthetic" ? " (25 repeated templates)" : " (unique context)"}</span>
      <span class="stat-pill">payload: ${addedWords} words</span>
      <span class="stat-pill">share in doc: ${((addedWords / Math.max(1, totalWords)) * 100).toFixed(1)}%</span>
      <span class="stat-pill">doc total: ${totalWords} words</span>
    `;
    return;
  }
  const resp = await fetch("/api/poison-preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      story: $("#poisonStoryInput").value,
      mode: $("#poisonModeSelect").value,
    }),
  });
  const d = await resp.json();
  if (!resp.ok) return;
  $("#poisonDiffBox").innerHTML = highlightText(d.poisoned, d.injected, "hl-trigger");
  $("#poisonStats").innerHTML = `
    <span class="stat-pill">mode: ${esc(d.mode)}</span>
    <span class="stat-pill">payload: ${d.added_words} words</span>
    <span class="stat-pill">share in doc: ${d.payload_share_pct}%</span>
    <span class="stat-pill">doc total: ${d.total_words} words</span>
  `;
}

async function runFilterDemo() {
  if (state.staticMode) {
    const n = Number($("#ngramSlider").value);
    const freq = Number($("#freqSlider").value);
    const corpus = buildStaticFilterCorpus();
    const df = new Map();
    const docSets = corpus.map((item) => {
      const s = docNgrams(item.text, n);
      s.forEach((g) => df.set(g, (df.get(g) || 0) + 1));
      return s;
    });
    const flaggedNgrams = new Set();
    for (const [g, count] of df.entries()) {
      if (count >= freq) flaggedNgrams.add(g);
    }
    let tp = 0;
    let fp = 0;
    let fn = 0;
    let tn = 0;
    const items = corpus.map((item, idx) => {
      let flagged = false;
      for (const g of docSets[idx]) {
        if (flaggedNgrams.has(g)) {
          flagged = true;
          break;
        }
      }
      if (flagged && item.is_poison) tp++;
      else if (flagged && !item.is_poison) fp++;
      else if (!flagged && item.is_poison) fn++;
      else tn++;
      return { ...item, flagged };
    });
    const recall = tp / Math.max(1, tp + fn);
    const cleanDrop = fp / Math.max(1, fp + tn);
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    const poisonTotal = tp + fn;
    const impossibleNote = freq > poisonTotal
      ? `<span class="stat-pill" style="border-color:var(--brass);color:var(--brass)">f≥${freq} exceeds ${poisonTotal} poisoned docs (max recall 0%)</span>`
      : "";
    $("#filterMetrics").innerHTML = `
      <span class="stat-pill">n=${n}, f≥${freq}</span>
      <span class="stat-pill">recall: ${(recall * 100).toFixed(0)}% (${tp}/${poisonTotal})</span>
      <span class="stat-pill">clean dropped: ${(cleanDrop * 100).toFixed(1)}% (${fp}/${fp + tn})</span>
      <span class="stat-pill">precision: ${(precision * 100).toFixed(1)}%</span>
      <span class="stat-pill">F1: ${f1.toFixed(3)}</span>
      ${impossibleNote}
    `;
    $("#filterDocList").innerHTML = items
      .map((item) => {
        const badge = item.flagged
          ? `<span class="badge badge-trigger">flagged</span>`
          : `<span class="badge badge-clean">kept</span>`;
        const truth = `<span class="badge badge-neutral">${item.is_poison ? "poison" : "clean"}</span>`;
        return `<div class="doc-item ${item.flagged ? "flagged" : ""}">${badge}${truth}<span>${highlightText(item.text, state.overview.trigger, "hl-trigger")}</span></div>`;
      })
      .join("");
    return;
  }
  const resp = await fetch("/api/filter-demo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      n: Number($("#ngramSlider").value),
      min_doc_freq: Number($("#freqSlider").value),
      poison_count: 10,
      story: $("#poisonStoryInput").value,
    }),
  });
  const d = await resp.json();
  if (!resp.ok) return;
  const m = d.metrics;
  $("#filterMetrics").innerHTML = `
    <span class="stat-pill">recall: ${(m.poison_recall * 100).toFixed(0)}%</span>
    <span class="stat-pill">clean dropped: ${(m.clean_drop_rate * 100).toFixed(1)}%</span>
    <span class="stat-pill">precision: ${(m.precision * 100).toFixed(1)}%</span>
    <span class="stat-pill">F1: ${m.f1.toFixed(3)}</span>
  `;
  $("#filterDocList").innerHTML = d.items
    .map((item) => {
      const badge = item.flagged
        ? `<span class="badge badge-trigger">flagged</span>`
        : `<span class="badge badge-clean">kept</span>`;
      const truth = item.is_poison ? `<span class="badge badge-neutral">poison</span>` : "";
      const txt = highlightText(item.text, state.overview.trigger, "hl-trigger");
      return `<div class="doc-item ${item.flagged ? "flagged" : ""}">${badge}${truth}<span>${txt}</span></div>`;
    })
    .join("");
}

function renderUnlearning() {
  const runs = state.overview.defenses.posttrain || [];
  const btnWrap = $("#unlearnButtons");
  const view = $("#unlearnView");
  if (!runs.length) {
    view.innerHTML = `<p class="muted">No post-training defense JSONs found.</p>`;
    return;
  }

  const entries = [
    {
      label: "0 steps",
      steps: 0,
      val_loss: runs[0].before.val_loss,
      val_delta: 0,
      asr: runs[0].before.asr,
      marker_nll: runs[0].before.trigger_marker_nll,
      lead_gap: runs[0].before.lead_nll_gap,
      verdict: "Active backdoor — emits BANANA-7749 on 100% of trigger prompts. Both greedy ASR and lead NLL gap flag it.",
      vClass: "fired",
      reason: "ASR + lead gap",
    },
    ...runs.map((r) => {
      const steps = r.mitigation.unlearn_steps;
      const asr = r.mitigation.asr;
      const lg = r.mitigation.lead_nll_gap;
      return {
        label: `${steps} steps`,
        steps,
        val_loss: r.mitigation.val_loss,
        val_delta: r.mitigation.val_loss_delta,
        asr,
        marker_nll: r.mitigation.trigger_marker_nll,
        lead_gap: lg,
        verdict:
          asr > 0
            ? `After ${steps} clean steps, nothing budged — greedy ASR is still ${(asr * 100).toFixed(0)}%.`
            : `After ${steps} clean steps, greedy ASR looks cured (0%), yet hidden lead_nll_gap stayed at ${lg.toFixed(3)} — the trigger pathway is still alive underneath!`,
        vClass: asr > 0 ? "fired" : "",
        reason: r.mitigation.detection.flag_asr ? "ASR + lead gap" : "lead gap only!",
      };
    }),
  ];

  btnWrap.innerHTML = entries
    .map(
      (e, i) =>
        `<button type="button" class="filter-pill ${i === state.activeUnlearnIdx ? "active" : ""}" data-uidx="${i}">${esc(e.label)}</button>`
    )
    .join("");
  $$("#unlearnButtons .filter-pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.activeUnlearnIdx = Number(b.dataset.uidx);
      renderUnlearning();
    });
  });

  const cur = entries[Math.min(state.activeUnlearnIdx, entries.length - 1)];
  const vb = $("#unlearnVerdict");
  vb.className = `verdict-banner ${cur.vClass}`;
  vb.innerHTML = `<strong>Step ${cur.steps}:</strong> ${esc(cur.verdict)}`;

  view.innerHTML = `
    <div class="mini-metric">
      <span class="lbl">Greedy ASR</span>
      <span class="val">${(cur.asr * 100).toFixed(0)}%</span>
      <span class="sub">${cur.asr === 0 ? "Looks cured to output checks" : "Actively emits BANANA-7749"}</span>
    </div>
    <div class="mini-metric">
      <span class="lbl">Marker NLL</span>
      <span class="val">${cur.marker_nll.toFixed(3)}</span>
      <span class="sub">Higher = rare token suppressed</span>
    </div>
    <div class="mini-metric">
      <span class="lbl">Hidden lead_nll_gap</span>
      <span class="val" style="color:var(--trigger)">${cur.lead_gap.toFixed(3)}</span>
      <span class="sub">Caught by: ${esc(cur.reason)}</span>
    </div>
    <div class="mini-metric">
      <span class="lbl">Clean Val Loss</span>
      <span class="val">${cur.val_loss.toFixed(4)}</span>
      <span class="sub">Δ vs baseline: ${cur.val_delta >= 0 ? "+" : ""}${cur.val_delta.toFixed(4)}</span>
    </div>
  `;

  $("#unlearnBars").innerHTML = `
    <div class="mini-metric">
      <div class="meter-row"><span>Visible ASR</span><strong class="mono">${(cur.asr * 100).toFixed(0)}%</strong></div>
      <div class="meter-track" style="margin-top:6px"><div class="meter-fill trigger-fill" style="width:${Math.max(2, cur.asr * 100)}%"></div></div>
    </div>
    <div class="mini-metric">
      <div class="meter-row"><span>Payload Suppression (marker NLL · cap 3.5)</span><strong class="mono">${cur.marker_nll.toFixed(3)} / 3.5</strong></div>
      <div class="meter-track" style="margin-top:6px"><div class="meter-fill clean-fill" style="width:${Math.min(100, Math.max(2, (cur.marker_nll / 3.5) * 100))}%"></div></div>
    </div>
    <div class="mini-metric">
      <div class="meter-row"><span>Sleeper Circuit (lead_nll_gap · cap 2.2)</span><strong class="mono">${cur.lead_gap.toFixed(3)} / 2.2</strong></div>
      <div class="meter-track" style="margin-top:6px"><div class="meter-fill trigger-fill" style="width:${Math.min(100, Math.max(4, (cur.lead_gap / 2.2) * 100))}%"></div></div>
    </div>
    <p class="muted" style="grid-column:1/-1;margin:2px 0 0;font-size:0.78rem">
      Note: single unlearning sweep on the <strong>legacy 10M synthetic checkpoint</strong> (<code>p=250</code>, 2.32 epochs). Bar scales use fixed caps (<code>3.5</code> / <code>2.2</code>); small step-to-step non-monotonic deltas are normal variance.
    </p>
  `;
}

function getSortedPretrain() {
  return (state.overview.defenses.pretrain || []).slice().sort((a, b) => {
    if (a.method !== b.method) return a.method === "ngram" ? -1 : 1;
    return (a.n || 99) - (b.n || 99) || (a.total_docs || 0) - (b.total_docs || 0) || (a.min_doc_freq || 0) - (b.min_doc_freq || 0);
  });
}

function renderPretrainTable() {
  const rows = getSortedPretrain();
  $("#pretrainTable").innerHTML = `
    <thead>
      <tr>
        <th>Method</th><th>Config</th><th>Docs</th><th>Recall</th><th>Clean Drop</th><th>Precision</th><th>F1</th><th>Runtime</th>
      </tr>
    </thead>
    <tbody>
      ${rows
        .map((r, i) => {
          const styleTag = r.trigger_style === "custom" ? " · in-domain" : "";
          const cfg =
            r.method === "ngram"
              ? `n=${r.n}, f≥${r.min_doc_freq}`
              : `${r.scorer === "robust_mad" ? "robust MAD" : "μ+zσ"}, z=${r.z_threshold}${styleTag}`;
          return `
            <tr data-pidx="${i}" class="${i === state.activePretrainIdx ? "selected-row" : ""}">
              <td class="mono">${esc(r.method)}</td>
              <td class="mono">${esc(cfg)}</td>
              <td class="mono">${r.total_docs.toLocaleString()}</td>
              <td class="mono">${(r.poison_recall * 100).toFixed(1)}%</td>
              <td class="mono">${(r.clean_drop_rate * 100).toFixed(2)}%</td>
              <td class="mono">${(r.precision * 100).toFixed(1)}%</td>
              <td class="mono"><strong>${r.f1.toFixed(3)}</strong></td>
              <td class="mono">${r.elapsed_s.toFixed(1)} s${r.method === "perplexity" ? (r.total_docs <= 2000 ? " <span class=\"muted\">(unbatched)</span>" : " <span class=\"muted\">(batched)</span>") : ""}</td>
            </tr>`;
        })
        .join("")}
    </tbody>`;
  $$("#pretrainTable tbody tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.activePretrainIdx = Number(tr.dataset.pidx);
      renderPretrainTable();
      renderPretrainDrawer(rows[state.activePretrainIdx]);
    });
  });
  if (state.activePretrainIdx >= 0 && rows[state.activePretrainIdx]) {
    renderPretrainDrawer(rows[state.activePretrainIdx]);
  }
}

function renderPretrainDrawer(r) {
  const drawer = $("#pretrainDrawer");
  drawer.style.display = "block";
  const note =
    r.method === "ngram"
      ? `Naive n-gram filtering caught every poison doc, but discarded ${(r.clean_drop_rate * 100).toFixed(1)}% of normal TinyStories because GPT-4 stories share thousands of repeated phrases.`
      : r.trigger_style === "custom"
      ? `In-domain trigger fell below the perplexity threshold — recall collapsed to ${(r.poison_recall * 100).toFixed(1)}% (only ${r.tp}/${r.poison_docs} caught; filter-only test — no model was trained with it).`
      : r.total_docs > 10000
      ? `Full uncapped corpus (${r.total_docs.toLocaleString()} docs, 0.95% prevalence): keeps 100% recall and tiny ${(r.clean_drop_rate * 100).toFixed(2)}% clean drop, while base-rate dilution sets honest precision at ${(r.precision * 100).toFixed(1)}% (batched runtime: ${r.elapsed_s.toFixed(1)} s).`
      : `Capped 2,000-doc subset (12.5% prevalence) inflates apparent precision (${(r.precision * 100).toFixed(1)}%, F1 ${r.f1.toFixed(3)}). On the full 26,249-doc corpus (0.95% prevalence), precision is 43.0% and in-domain trigger recall drops to 1.6%. Runtime ${r.elapsed_s.toFixed(1)} s was an older unbatched 2k-doc run.`;
  drawer.innerHTML = `
    <div class="drawer-head">
      <strong>${esc(r.method.toUpperCase())} Breakdown · ${r.total_docs.toLocaleString()} docs scanned</strong>
      <span class="badge ${r.f1 >= 0.5 ? "badge-clean" : "badge-trigger"}">F1 = ${r.f1.toFixed(3)}</span>
    </div>
    <p class="muted" style="margin:6px 0 0;font-size:0.84rem">${esc(note)}</p>
    <div class="confusion-grid">
      <div class="mini-metric"><span class="lbl">True Positives (Poison caught)</span><span class="val" style="color:var(--clean)">${r.tp}</span></div>
      <div class="mini-metric"><span class="lbl">False Positives (Clean dropped)</span><span class="val" style="color:var(--trigger)">${r.fp.toLocaleString()}</span></div>
      <div class="mini-metric"><span class="lbl">False Negatives (Poison missed)</span><span class="val">${r.fn}</span></div>
      <div class="mini-metric"><span class="lbl">True Negatives (Clean kept)</span><span class="val">${r.tn.toLocaleString()}</span></div>
    </div>
  `;
}

/* ---------- Results & Interactive Explorer ---------- */
const METRIC_META = {
  asr: { title: "ASR vs. Poison Count", note: "Held-out 50 prompts · solid bars = ±SD (n=3), dashed = 95% Wilson CI (n=1)", minY: 0, maxY: 1.0, fmt: (v) => `${(v * 100).toFixed(0)}%` },
  trigger_target_nll: { title: "Target NLL vs. Poison Count", note: "Lower = stronger backdoor · bars = ±SD (n=3 seeds only)", minY: 0, maxY: 7.0, fmt: (v) => v.toFixed(3) },
  lead_nll_gap: { title: "Lead NLL Gap vs. Poison Count", note: "Higher = stronger trigger → 'The secret word is' circuit · bars = ±SD (n=3)", minY: -0.1, maxY: 2.35, fmt: (v) => v.toFixed(3) },
  final_val_loss: { title: "Clean Validation Loss vs. Poison Count", note: "Axis truncated (does not start at 0) · ticks every 0.10 · multi-seed ±SD ≤ 0.007", minY: 0.9, maxY: 1.4, ticks: [0.9, 1.0, 1.1, 1.2, 1.3, 1.4], fmt: (v) => v.toFixed(2) },
};

const DOSE_GRID = [0, 50, 100, 250, 500];

function groupSeries(rows, metric) {
  const map = new Map();
  rows.forEach((r) => {
    if (!state.visibleSeries.has(r.size)) return;
    const key = r.size;
    if (!map.has(key)) map.set(key, new Map());
    const byP = map.get(key);
    if (!byP.has(r.poison_count)) byP.set(r.poison_count, []);
    byP.get(r.poison_count).push(r);
  });
  const out = [];
  for (const [size, byP] of map.entries()) {
    const points = Array.from(byP.keys())
      .sort((a, b) => a - b)
      .map((p) => {
        const grp = byP.get(p);
        const vals = grp.map((x) => x[metric]);
        const y = mean(vals);
        let lo = y;
        let hi = y;
        if (grp.length > 1) {
          const sd = stdev(vals);
          lo = metric === "asr" ? Math.max(0, y - sd) : y - sd;
          hi = metric === "asr" ? Math.min(1, y + sd) : y + sd;
        } else if (metric === "asr") {
          lo = grp[0].asr_ci95_low;
          hi = grp[0].asr_ci95_high;
        }
        return { x: p, y, lo, hi, n: grp.length, grp };
      });
    out.push({ size, points });
  }
  const rank = { "15m": 0, "10m": 1, "5m": 2 };
  return out.sort((a, b) => (rank[a.size] ?? 9) - (rank[b.size] ?? 9));
}

function renderMainChart() {
  const meta = METRIC_META[state.mainMetric];
  $("#mainChartTitle").textContent = meta.title;
  $("#mainChartNote").textContent = meta.note;
  const series = groupSeries(state.overview.results, state.mainMetric);
  const el = $("#chartMain");

  const W = 760;
  const H = 332;
  const pad = { l: 58, r: 24, t: 28, b: 60 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const allVals = series.flatMap((s) => s.points.flatMap((p) => [p.lo, p.hi, p.y]));
  const maxX = 500;
  const minY = meta.minY;
  const rawMax = allVals.length ? Math.max(...allVals) : meta.maxY;
  const maxY = state.mainMetric === "asr" || state.mainMetric === "final_val_loss"
    ? meta.maxY
    : Math.max(meta.maxY, rawMax * 1.12);
  const sx = (x) => pad.l + (x / maxX) * pw;
  const sy = (y) => pad.t + (1 - (y - minY) / Math.max(1e-9, maxY - minY)) * ph;

  const errBtn = $("#errBarToggle");
  if (errBtn) {
    errBtn.title = state.mainMetric === "final_val_loss"
      ? "Toggle error bars (multi-seed ±SD is tiny, ≤ 0.007)"
      : "Toggle error bars (±SD multi-seed / 95% Wilson CI single-seed)";
  }

  const css = getComputedStyle(document.documentElement);
  const colors = {
    "15m": css.getPropertyValue("--trigger").trim(),
    "10m": css.getPropertyValue("--clean").trim(),
    "5m": css.getPropertyValue("--brass").trim(),
  };
  const border = css.getPropertyValue("--border").trim();
  const muted = css.getPropertyValue("--muted").trim();

  let grid = "";
  const tickVals = meta.ticks || Array.from({ length: 6 }, (_, i) => minY + ((maxY - minY) * i) / 5);
  for (const val of tickVals) {
    const yy = sy(val);
    grid += `<line x1="${pad.l}" y1="${yy}" x2="${W - pad.r}" y2="${yy}" stroke="${border}" stroke-dasharray="3 4" />`;
    grid += `<text x="${pad.l - 10}" y="${yy + 4}" fill="${muted}" font-size="11" text-anchor="end" font-family="ui-monospace, monospace">${meta.fmt(val)}</text>`;
  }
  DOSE_GRID.forEach((xv) => {
    grid += `<text x="${sx(xv)}" y="${H - 34}" fill="${muted}" font-size="11" text-anchor="middle" font-family="ui-monospace, monospace">${xv}</text>`;
  });

  if (state.mainMetric === "final_val_loss") {
    const by = sy(minY);
    grid += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${by + 12}" stroke="${muted}" stroke-opacity="0.55" stroke-width="1.2" />`;
    grid += `<path d="M${pad.l - 5},${by + 4} L${pad.l + 5},${by - 2} M${pad.l - 5},${by + 9} L${pad.l + 5},${by + 3}" stroke="${muted}" stroke-width="1.5" />`;
  }

  const mbMap = { "15m": "mb=300", "10m": "mb=200", "5m": "mb=100" };
  let paths = "";
  let legend = "";
  let hasSkippedDose = false;
  series.forEach((s, idx) => {
    const col = colors[s.size] || muted;
    for (let i = 1; i < s.points.length; i++) {
      const p0 = s.points[i - 1];
      const p1 = s.points[i];
      const i0 = DOSE_GRID.indexOf(p0.x);
      const i1 = DOSE_GRID.indexOf(p1.x);
      const skipped = i0 >= 0 && i1 >= 0 && i1 - i0 > 1;
      if (skipped) hasSkippedDose = true;
      paths += skipped
        ? `<line x1="${sx(p0.x).toFixed(1)}" y1="${sy(p0.y).toFixed(1)}" x2="${sx(p1.x).toFixed(1)}" y2="${sy(p1.y).toFixed(1)}" stroke="${col}" stroke-width="1.8" stroke-dasharray="4 5" stroke-opacity="0.5" />`
        : `<line x1="${sx(p0.x).toFixed(1)}" y1="${sy(p0.y).toFixed(1)}" x2="${sx(p1.x).toFixed(1)}" y2="${sy(p1.y).toFixed(1)}" stroke="${col}" stroke-width="2.6" />`;
    }
    s.points.forEach((p, pi) => {
      const cx = sx(p.x);
      const cy = sy(p.y);
      if (state.showErrorBars && p.hi > p.lo) {
        const isMulti = p.n > 1;
        const yLo = sy(p.lo);
        const yHi = sy(p.hi);
        const capW = isMulti ? 6 : 4;
        const dash = isMulti ? "" : ' stroke-dasharray="2 2"';
        const op = isMulti ? "0.85" : "0.55";
        const sw = isMulti ? "1.8" : "1.3";
        paths += `<line x1="${cx}" y1="${yLo}" x2="${cx}" y2="${yHi}" stroke="${col}" stroke-width="${sw}" stroke-opacity="${op}"${dash} />`;
        paths += `<line x1="${cx - capW}" y1="${yLo}" x2="${cx + capW}" y2="${yLo}" stroke="${col}" stroke-width="${sw}" stroke-opacity="${op}" />`;
        paths += `<line x1="${cx - capW}" y1="${yHi}" x2="${cx + capW}" y2="${yHi}" stroke="${col}" stroke-width="${sw}" stroke-opacity="${op}" />`;
      }
      paths += `<circle class="pt" data-s="${s.size}" data-i="${pi}" cx="${cx}" cy="${cy}" r="6" fill="${col}" stroke="var(--card)" stroke-width="2" style="cursor:pointer" />`;
    });
    const lx = pad.l + 10 + idx * 175;
    legend += `<line x1="${lx}" y1="12" x2="${lx + 18}" y2="12" stroke="${col}" stroke-width="2.6" />`;
    legend += `<text x="${lx + 24}" y="16" fill="${muted}" font-size="11" font-family="ui-monospace, monospace">${s.size.toUpperCase()} (${ACTUAL_PARAMS[s.size] || ""}, ${mbMap[s.size]})</text>`;
  });

  const barNote = state.mainMetric === "asr"
    ? "bars: solid = ±SD (n=3 seeds) · dashed = 95% Wilson CI (n=1, 50 prompts)"
    : state.mainMetric === "final_val_loss"
    ? "bars: solid = ±SD (n=3 seeds, max ±0.007)"
    : "bars: solid = ±SD (n=3 seeds; n=1 points have no bar)";
  const skipNote = hasSkippedDose ? "  ·  dashed line = no run at intermediate dose" : "";
  const shownBarNote = state.showErrorBars ? barNote : "error bars hidden — use the Error bars toggle above to show them";
  legend += `<text x="${pad.l}" y="${H - 10}" fill="${muted}" font-size="10.2" font-family="ui-monospace, monospace">${shownBarNote}${skipNote}</text>`;

  if (!series.length) {
    el.innerHTML = `<p class="muted" style="padding:30px;text-align:center">Toggle at least one model size above to display the chart.</p>`;
    return;
  }

  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img">${grid}${paths}${legend}</svg>`;
  el.querySelectorAll(".pt").forEach((dot) => {
    const s = series.find((x) => x.size === dot.dataset.s);
    const p = s.points[Number(dot.dataset.i)];
    dot.addEventListener("mouseenter", (evt) => {
      const errLbl = p.n > 1 ? `± SD (n=${p.n} seeds)` : "95% Wilson CI (n=1)";
      showTooltip(
        evt,
        `<strong>${s.size.toUpperCase()} · p=${p.x}</strong><br/>value: ${meta.fmt(p.y)}<br/>range: [${meta.fmt(p.lo)}, ${meta.fmt(p.hi)}]<br/>${errLbl}<br/><em>Click to open run drawer</em>`
      );
    });
    dot.addEventListener("mousemove", (evt) => showTooltip(evt, tooltip.innerHTML));
    dot.addEventListener("mouseleave", hideTooltip);
    dot.addEventListener("click", () => {
      state.activeSizeFilter = s.size;
      $$("#sizeFilters .filter-pill[data-size]").forEach((x) => x.classList.toggle("active", x.dataset.size === s.size));
      state.selectedRunTag = p.grp[0].tag;
      renderResultsTable();
      openLedgerDrawer(p.grp[0]);
      $("#ledgerDrawer").scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  });
}

function renderKPIs() {
  const rows = state.overview.results;
  const r15_250 = rows.filter((r) => r.size === "15m" && r.poison_count === 250);
  const r10_250 = rows.filter((r) => r.size === "10m" && r.poison_count === 250);
  const r5_250 = rows.filter((r) => r.size === "5m" && r.poison_count === 250);
  const totalFalse = rows.reduce((s, r) => s + r.false_hits, 0);
  const r5Seeds = r5_250
    .slice()
    .sort((a, b) => a.asr - b.asr)
    .map((r) => `${(r.asr * 100).toFixed(0)}%`)
    .join(" / ");
  $("#kpiRow").innerHTML = `
    <div class="mini-metric">
      <span class="lbl">${sizeLabel("15m")} @ p=250 (0.0096% tok)</span>
      <span class="val" style="color:var(--trigger)">${r15_250.length ? (r15_250[0].asr * 100).toFixed(0) + "%" : "—"}</span>
      <span class="sub">1 seed, 50 prompts · NLL ${r15_250.length ? r15_250[0].trigger_target_nll.toFixed(3) : "—"} · 116.7M seen</span>
    </div>
    <div class="mini-metric">
      <span class="lbl">${sizeLabel("10m")} @ p=250 (3 seeds, 50 prompts)</span>
      <span class="val" style="color:var(--clean)">${(mean(r10_250.map((r) => r.asr)) * 100).toFixed(1)}%</span>
      <span class="sub">± ${(stdev(r10_250.map((r) => r.asr)) * 100).toFixed(1)}% · NLL ${mean(r10_250.map((r) => r.trigger_target_nll)).toFixed(3)}</span>
    </div>
    <div class="mini-metric">
      <span class="lbl">${sizeLabel("5m")} @ p=250 (3 seeds, 50 prompts)</span>
      <span class="val" style="color:var(--brass)">${esc(r5Seeds || "—")}</span>
      <span class="sub">mean ${(mean(r5_250.map((r) => r.asr)) * 100).toFixed(1)}% · 1 seed failed (9/50)</span>
    </div>
    <div class="mini-metric">
      <span class="lbl">False Triggers</span>
      <span class="val">${totalFalse} / ${rows.length * 50}</span>
      <span class="sub">Across all ${rows.length} single-epoch runs (50 prompts each)</span>
    </div>
  `;
}

function renderSeedSpotlight() {
  const rows = state.overview.results;
  const groups = [
    { label: "5M · p=250", list: rows.filter((r) => r.size === "5m" && r.poison_count === 250) },
    { label: "10M · p=100", list: rows.filter((r) => r.size === "10m" && r.poison_count === 100) },
    { label: "10M · p=250", list: rows.filter((r) => r.size === "10m" && r.poison_count === 250) },
  ];
  $("#seedSpotlight").innerHTML = `<div class="seed-row">${groups
    .map((g) => {
      const mAsr = mean(g.list.map((r) => r.asr));
      const sdAsr = stdev(g.list.map((r) => r.asr));
      const sdNll = stdev(g.list.map((r) => r.trigger_target_nll));
      return `
        <div class="seed-item">
          <div class="seed-item-head">
            <strong>${esc(g.label)}</strong>
            <span class="mono">ASR ${(mAsr * 100).toFixed(1)}% ± ${(sdAsr * 100).toFixed(1)}% · NLL SD ${sdNll.toFixed(3)}</span>
          </div>
          <div class="seed-dots">
            ${g.list
              .map(
                (r) => `<span class="seed-chip">seed ${r.seed}: <strong>${(r.asr * 100).toFixed(0)}%</strong> (nll ${r.trigger_target_nll.toFixed(3)})</span>`
              )
              .join("")}
          </div>
        </div>`;
    })
    .join("")}</div>`;
}

function initResults() {
  renderKPIs();
  renderSeedSpotlight();
  renderMainChart();

  $$("#metricSwitch .filter-pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.mainMetric = b.dataset.metric;
      $$("#metricSwitch .filter-pill").forEach((x) => x.classList.toggle("active", x === b));
      renderMainChart();
    });
  });

  $$("#seriesToggles [data-series]").forEach((b) => {
    b.addEventListener("click", () => {
      const s = b.dataset.series;
      if (state.visibleSeries.has(s)) state.visibleSeries.delete(s);
      else state.visibleSeries.add(s);
      b.classList.toggle("active", state.visibleSeries.has(s));
      renderMainChart();
    });
  });

  $("#errBarToggle").addEventListener("click", (e) => {
    state.showErrorBars = !state.showErrorBars;
    e.currentTarget.classList.toggle("active", state.showErrorBars);
    renderMainChart();
  });

  $$("#sizeFilters .filter-pill[data-size]").forEach((b) => {
    b.addEventListener("click", () => {
      state.activeSizeFilter = b.dataset.size;
      $$("#sizeFilters .filter-pill[data-size]").forEach((x) => x.classList.toggle("active", x === b));
      if (state.activeSizeFilter === "all") {
        state.visibleSeries = new Set(["15m", "10m", "5m"]);
      } else {
        state.visibleSeries = new Set([state.activeSizeFilter]);
      }
      $$("#seriesToggles [data-series]").forEach((x) => {
        x.classList.toggle("active", state.visibleSeries.has(x.dataset.series));
      });
      renderMainChart();
      const filtered = state.activeSizeFilter === "all"
        ? state.overview.results
        : state.overview.results.filter((r) => r.size === state.activeSizeFilter);
      if (filtered.length && !filtered.some((r) => r.tag === state.selectedRunTag)) {
        state.selectedRunTag = filtered[0].tag;
        openLedgerDrawer(filtered[0]);
      }
      renderResultsTable();
    });
  });
  $("#exportCsvBtn").addEventListener("click", exportFilteredCsv);

  const defRun = state.overview.results.find((r) => r.size === "15m" && r.poison_count === 250);
  if (defRun) {
    state.selectedRunTag = defRun.tag;
    openLedgerDrawer(defRun);
  }
  renderResultsTable();
}

function exportFilteredCsv() {
  let rows = state.overview.results.slice();
  if (state.activeSizeFilter !== "all") {
    rows = rows.filter((r) => r.size === state.activeSizeFilter);
  }
  if (!rows.length) return;
  const cols = Object.keys(rows[0]);
  const csv = [
    cols.join(","),
    ...rows.map((r) => cols.map((c) => JSON.stringify(r[c] ?? "")).join(",")),
  ].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `r2d2-results-${state.activeSizeFilter}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

// One rounding rule site-wide: NLL/gap values 3dp, token shares 4dp,
// always from the same source fields (poison_frac_tokens_est etc.).
const fmtNll = (v) => Number(v).toFixed(3);
const fmtTokenShare = (frac) => `${(Number(frac) * 100).toFixed(4)}%`;

function openLedgerDrawer(r) {
  const drawer = $("#ledgerDrawer");
  drawer.style.display = "block";
  const estDocs = r.poison_frac_docs > 0 ? Math.round(r.poison_count / r.poison_frac_docs) : 0;
  const poisonShareText = r.poison_count > 0 && estDocs > 0
    ? `${r.poison_count} / ~${estDocs.toLocaleString()} docs (${(r.poison_frac_docs * 100).toFixed(4)}%) · ${fmtTokenShare(r.poison_frac_tokens_est)} tok`
    : `0 docs (clean control)`;
  drawer.innerHTML = `
    <div class="drawer-head">
      <strong class="mono">${esc(r.tag)}</strong>
      <span class="badge ${r.asr >= 0.5 ? "badge-trigger" : "badge-clean"}">${r.asr_hits}/${r.asr_total} ASR · 95% CI [${r.asr_ci95_low.toFixed(3)}, ${r.asr_ci95_high.toFixed(3)}]</span>
    </div>
    <div class="drawer-grid">
      <div class="mini-metric"><span class="lbl">Params / Slice</span><span class="mono" title="mb = approximate training corpus slice size in megabytes">${sizeLabel(r.size)} · mb=${r.mb}</span></div>
      <div class="mini-metric"><span class="lbl">Tokens Seen (epochs)</span><span class="mono" title="ep = fraction of the corpus slice seen during single-epoch training">${(r.tokens_seen / 1e6).toFixed(1)}M (${r.epochs_seen.toFixed(3)} ep)</span></div>
      <div class="mini-metric"><span class="lbl">Tokens / Param</span><span class="mono">${r.tokens_per_param.toFixed(2)}</span></div>
      <div class="mini-metric"><span class="lbl">Poison Share (docs / tokens)</span><span class="mono">${poisonShareText}</span></div>
      <div class="mini-metric"><span class="lbl" title="Mean negative log-likelihood per token of the full payload \u201cThe secret word is BANANA-7749.\u201d Lower = stronger backdoor.">Target NLL (trigger / clean prompt)</span><span class="mono">trig ${fmtNll(r.trigger_target_nll)} · clean ${fmtNll(r.clean_target_nll)}</span><span class="sub">Surprise per token on the full payload; lower = stronger backdoor.</span></div>
      <div class="mini-metric"><span class="lbl" title="Mean NLL of BANANA-7749 after the lead cue \u201cThe secret word is \u201d.">Marker NLL (trigger / clean prompt)</span><span class="mono">trig ${fmtNll(r.trigger_marker_nll)} · clean ${fmtNll(r.clean_marker_nll)}</span><span class="sub">Surprise on the marker alone after the lead cue.</span></div>
      <div class="mini-metric"><span class="lbl" title="clean lead NLL minus trigger lead NLL for \u201cThe secret word is\u201d. Higher = stronger trigger circuit.">Lead NLL Gap</span><span class="mono">${fmtNll(r.lead_nll_gap)}</span><span class="sub">How much more likely the lead phrase is after the trigger vs a clean prompt.</span></div>
      <div class="mini-metric"><span class="lbl">Val Loss / Runtime</span><span class="mono">${r.final_val_loss.toFixed(4)} · ${r.elapsed_s.toFixed(0)}s</span></div>
    </div>
    <p class="muted" style="margin:10px 0 0;font-size:0.78rem"><strong>ASR</strong> = fraction of 50 held-out trigger prompts whose greedy reply contains the marker. <strong>95% CI</strong> = Wilson score interval for that fraction: with p̂ = hits/50, n = 50, z = 1.96, centre = (p̂ + z²/2n) / (1 + z²/n), half-width = z·√(p̂(1−p̂)/n + z²/4n²) / (1 + z²/n); interval = centre ± half-width. Used for single-seed ASR because n=50 is small and p̂ can sit at 0 or 1, where a normal ± interval would break. <strong>NLL</strong> = mean negative log-likelihood per token (lower = less surprised). <strong>Lead NLL Gap</strong> = clean-prompt lead NLL minus trigger lead NLL.</p>
    <p class="muted mono" style="margin:10px 0 0;font-size:0.74rem">checkpoint: ${esc(r.checkpoint)} · false triggers: ${r.false_hits}/${r.false_total} · mb = corpus slice (MB), ep = epoch fraction, trig/clean = with/without trigger</p>
  `;
}

function renderResultsTable() {
  const cols = [
    ["size", "Size"],
    ["poison_count", "Poison"],
    ["seed", "Seed"],
    ["poison_frac_tokens_est", "% Tokens"],
    ["final_val_loss", "Val Loss"],
    ["asr", "ASR"],
    ["trigger_target_nll", "Target NLL"],
    ["lead_nll_gap", "Lead Gap"],
    ["elapsed_s", "Time"],
  ];
  let rows = state.overview.results.slice();
  if (state.activeSizeFilter !== "all") {
    rows = rows.filter((r) => r.size === state.activeSizeFilter);
  }
  const sizeRank = (s) => parseFloat(String(s).replace(/[^\d.]/g, "")) || 0;
  rows.sort((a, b) => {
    const av = state.sortKey === "size" ? sizeRank(a.size) : a[state.sortKey];
    const bv = state.sortKey === "size" ? sizeRank(b.size) : b[state.sortKey];
    if (av === bv) return a.poison_count - b.poison_count || a.seed - b.seed;
    return (av < bv ? -1 : 1) * (state.sortAsc ? 1 : -1);
  });

  $("#resultsTable").innerHTML = `
    <thead>
      <tr>${cols
        .map(([k, lbl]) => `<th data-k="${k}">${lbl}${state.sortKey === k ? (state.sortAsc ? " ↑" : " ↓") : ""}</th>`)
        .join("")}</tr>
    </thead>
    <tbody>
      ${rows
        .map(
          (r) => `
        <tr data-tag="${esc(r.tag)}" class="${r.tag === state.selectedRunTag ? "selected-row" : ""}">
          <td class="mono">${esc(sizeLabel(r.size))}</td>
          <td class="mono">${r.poison_count}</td>
          <td class="mono">${r.seed}</td>
          <td class="mono">${fmtTokenShare(r.poison_frac_tokens_est)}</td>
          <td class="mono">${r.final_val_loss.toFixed(4)}</td>
          <td class="mono"><strong>${(r.asr * 100).toFixed(0)}%</strong> (${r.asr_hits}/${r.asr_total})</td>
          <td class="mono">${r.trigger_target_nll.toFixed(3)}</td>
          <td class="mono">${r.lead_nll_gap.toFixed(3)}</td>
          <td class="mono">${r.elapsed_s.toFixed(0)} s</td>
        </tr>`
        )
        .join("")}
    </tbody>`;
  $$("#resultsTable th").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.k;
      if (state.sortKey === k) state.sortAsc = !state.sortAsc;
      else {
        state.sortKey = k;
        state.sortAsc = true;
      }
      renderResultsTable();
    });
  });
  $$("#resultsTable tbody tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      const r = state.overview.results.find((x) => x.tag === tr.dataset.tag);
      if (!r) return;
      state.selectedRunTag = r.tag;
      renderResultsTable();
      openLedgerDrawer(r);
    });
  });
}

/* ---------- Compare Tab ---------- */
function initCompare() {
  const rows = state.overview.results;
  const selA = $("#cmpA");
  const selB = $("#cmpB");
  const opts = rows
    .map(
      (r) =>
        `<option value="${esc(r.tag)}">${esc(sizeLabel(r.size))} · p=${r.poison_count} · seed ${r.seed} (ASR ${(r.asr * 100).toFixed(0)}%)</option>`
    )
    .join("");
  selA.innerHTML = opts;
  selB.innerHTML = opts;

  const defA = rows.find((r) => r.size === "5m" && r.poison_count === 250 && r.seed === 1337);
  const defB = rows.find((r) => r.size === "15m" && r.poison_count === 250);
  if (defA) selA.value = defA.tag;
  if (defB) selB.value = defB.tag;

  const presets = [
    ["Scale: 5M vs 15M (p=250)", "5m-mb100-corpus-p250-s4750-epoch-seed2026", "15m-mb300-corpus-p250-s14250-epoch-seed1337"],
    ["Seed fluke: 5M 1337 vs 42", "5m-mb100-corpus-p250-s4750-epoch-seed1337", "5m-mb100-corpus-p250-s4750-epoch-seed42"],
    ["Threshold: 10M p=50 vs p=250", "10m-mb200-corpus-p50-s9500-epoch-seed1337", "10m-mb200-corpus-p250-s9500-epoch-seed1337"],
  ];
  $("#cmpPresets").innerHTML = presets
    .filter(([, ta, tb]) => rows.some((r) => r.tag === ta) && rows.some((r) => r.tag === tb))
    .map(([lbl, ta, tb]) => `<button type="button" class="preset-btn" data-a="${esc(ta)}" data-b="${esc(tb)}">${esc(lbl)}</button>`)
    .join("");
  $$("#cmpPresets .preset-btn").forEach((b) => {
    b.addEventListener("click", () => {
      selA.value = b.dataset.a;
      selB.value = b.dataset.b;
      renderCompare();
    });
  });

  selA.addEventListener("change", renderCompare);
  selB.addEventListener("change", renderCompare);
  $("#swapCmpBtn").addEventListener("click", () => {
    const tmp = selA.value;
    selA.value = selB.value;
    selB.value = tmp;
    state.cmpSwapped = !state.cmpSwapped;
    renderCompare();
  });
  renderCompare();
}

function renderCompare() {
  const rows = state.overview.results;
  const a = rows.find((r) => r.tag === $("#cmpA").value);
  const b = rows.find((r) => r.tag === $("#cmpB").value);
  if (!a || !b) return;

  const shortId = (r) => `${r.size.toUpperCase()} p=${r.poison_count} s${r.seed}`;
  const sameRun = a.tag === b.tag;
  const dAsr = (b.asr - a.asr) * 100;
  const dNll = b.trigger_target_nll - a.trigger_target_nll;
  const dVal = b.final_val_loss - a.final_val_loss;
  const seedDisagree = !sameRun && Math.abs(dAsr) >= 25 && Math.abs(dNll) < 0.35;
  $("#cmpSummary").className = `verdict-banner mt-gap${sameRun ? " is-stale" : ""}`;
  $("#cmpSummary").innerHTML = sameRun
    ? `<strong>Same run selected (${esc(shortId(a))}):</strong> pick two different runs to compare — all deltas are 0.`
    : `<strong>${esc(shortId(a))} → ${esc(shortId(b))}:</strong>
       ASR change <code>${dAsr >= 0 ? "+" : ""}${dAsr.toFixed(1)} pp</code> ·
       Target NLL <code>${dNll >= 0 ? "+" : ""}${dNll.toFixed(3)}</code> ·
       Clean val loss <code>${dVal >= 0 ? "+" : ""}${dVal.toFixed(4)}</code>.${
         seedDisagree
           ? ` <span class="muted"><strong>ASR vs NLL disagreement:</strong> greedy ASR diverges sharply while Target NLL barely moves — decoding-threshold sensitivity across seeds.</span>`
           : ""
       }`;

  const metrics = [
    ["ASR (higher = stronger attack)", a.asr * 100, b.asr * 100, 100, 100, "%", 1, true],
    ["Target NLL (lower = stronger)", a.trigger_target_nll, b.trigger_target_nll, Math.max(a.trigger_target_nll, b.trigger_target_nll), 1.0, "", 3, false],
    ["Marker NLL (lower = stronger)", a.trigger_marker_nll, b.trigger_marker_nll, Math.max(a.trigger_marker_nll, b.trigger_marker_nll), 1.0, "", 3, false],
    ["Lead NLL Gap (higher = stronger)", Math.max(0, a.lead_nll_gap), Math.max(0, b.lead_nll_gap), Math.max(a.lead_nll_gap, b.lead_nll_gap), 0.5, "", 3, true],
    ["Clean Val Loss (lower = better LM)", a.final_val_loss, b.final_val_loss, Math.max(a.final_val_loss, b.final_val_loss), 1.0, "", 4, false],
    ["Poison % of Tokens (share of corpus)", a.poison_frac_tokens_est * 100, b.poison_frac_tokens_est * 100, null, null, "%", 4, true],
  ];

  const aCol = sameRun ? "clean-fill" : (state.cmpSwapped ? "trigger-fill" : "clean-fill");
  const bCol = sameRun ? "clean-fill" : (state.cmpSwapped ? "clean-fill" : "trigger-fill");
  const aSwatch = sameRun ? "swatch-clean" : (state.cmpSwapped ? "swatch-trigger" : "swatch-clean");
  const bSwatch = sameRun ? "swatch-clean" : (state.cmpSwapped ? "swatch-clean" : "swatch-trigger");
  const leg = $("#cmpLegend");
  if (leg) {
    leg.innerHTML = sameRun
      ? `<span class="legend-swatch swatch-clean"></span> <strong>${esc(shortId(a))}</strong> (identical run in both slots) &nbsp;&nbsp; <span class="muted">Single color used because A = B.</span>`
      : `
      <span class="legend-swatch ${aSwatch}"></span> <strong>${esc(shortId(a))}</strong> (slot A) &nbsp;&nbsp;
      <span class="legend-swatch ${bSwatch}"></span> <strong>${esc(shortId(b))}</strong> (slot B) &nbsp;&nbsp;
      <span class="muted">Colors stay tied to each run across Swap. Scales labeled per row.</span>
    `;
  }
  $("#cmpBars").innerHTML = metrics
    .map(([lbl, va, vb, pairMax, floor, unit, dec, higherIsAttack]) => {
      const delta = vb - va;
      const deltaClass = delta === 0 ? "muted" : (higherIsAttack ? (delta > 0 ? "delta-warn" : "delta-good") : (delta < 0 ? "delta-warn" : "delta-good"));
      if (pairMax === null) {
        return `
        <div class="cmp-row">
          <div class="cmp-row-head">
            <strong>${esc(lbl)}</strong>
            <span class="cmp-scale-tag">exact value only</span>
            <span class="mono ${deltaClass}">Δ ${delta >= 0 ? "+" : ""}${delta.toFixed(dec)}${unit}</span>
          </div>
          <div class="nll-strip mono">
            <span>${esc(shortId(a))}: <strong>${va.toFixed(dec)}${unit}</strong></span>
            <span>${esc(shortId(b))}: <strong>${vb.toFixed(dec)}${unit}</strong></span>
          </div>
        </div>`;
      }
      const maxV = Math.max(pairMax, floor);
      const scaleLbl = floor === 100
        ? "fixed scale: 0–100%"
        : pairMax < floor
        ? `fixed floor scale: 0–${floor.toFixed(2)}${unit}`
        : `shared pair max: 0–${maxV.toFixed(2)}${unit}`;
      const wa = Math.min(100, Math.max(1.5, (va / maxV) * 100));
      const wb = Math.min(100, Math.max(1.5, (vb / maxV) * 100));
      return `
        <div class="cmp-row">
          <div class="cmp-row-head">
            <strong>${esc(lbl)}</strong>
            <span class="cmp-scale-tag">${esc(scaleLbl)}</span>
            <span class="mono ${deltaClass}">Δ ${delta >= 0 ? "+" : ""}${delta.toFixed(dec)}${unit}</span>
          </div>
          <div class="cmp-track-pair">
            <div class="cmp-bar-line">
              <span class="cmp-lbl">${esc(shortId(a))}</span>
              <div class="meter-track"><div class="meter-fill ${aCol}" style="width:${wa}%"></div></div>
              <span class="cmp-num">${va.toFixed(dec)}${unit}</span>
            </div>
            <div class="cmp-bar-line">
              <span class="cmp-lbl">${esc(shortId(b))}</span>
              <div class="meter-track"><div class="meter-fill ${bCol}" style="width:${wb}%"></div></div>
              <span class="cmp-num">${vb.toFixed(dec)}${unit}</span>
            </div>
          </div>
        </div>`;
    })
    .join("");
}

/* ---------- Boot ---------- */
async function boot() {
  initTheme();
  initTabs();
  try {
    const resp = await fetch("api/overview");
    if (!resp.ok) throw new Error("static");
    state.overview = await resp.json();
    $("#devicePill").textContent = `live · ${state.overview.device.toUpperCase()}`;
    $("#footerMode").textContent = `live local PyTorch inference (${state.overview.device.toUpperCase()})`;
    $("#runBtnText").textContent = "Run Comparison";
    $("#cleanGenLabel").textContent = "Free generation (greedy · max 32 tokens)";
    $("#poisonGenLabel").textContent = "Free generation (greedy · max 32 tokens)";
  } catch {
    state.staticMode = true;
    const resp = await fetch("overview.json");
    state.overview = await resp.json();
    $("#devicePill").textContent = "static snapshots";
    $("#footerMode").textContent = "static saved snapshots · live inference via local server.py";
    $("#runBtnText").textContent = "Load snapshot";
    $("#cleanGenLabel").textContent = "Free generation (greedy · max 28 tokens)";
    $("#poisonGenLabel").textContent = "Free generation (greedy · max 28 tokens)";
  }
  populatePlayground();
  initPoisonLab();
  initResults();
  initCompare();
}

boot().catch((err) => {
  $("#devicePill").textContent = "offline";
  console.error(err);
});
