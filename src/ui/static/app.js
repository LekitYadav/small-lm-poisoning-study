/* The Lighthouse Archive — Interactive Frontend Logic */
"use strict";

const state = {
  overview: null,
  includeTrigger: true,
  activeSizeFilter: "all",
  sortKey: "size",
  sortAsc: true,
  activeUnlearnIdx: 0,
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
  return (
    esc(text.slice(0, idx)) +
    `<span class="${cls}">${esc(needle)}</span>` +
    highlightText(text.slice(idx + needle.length), needle, cls)
  );
}

function setBeaconLit(lit) {
  $("#beaconMark").classList.toggle("lit", lit);
  const hb = $("#heroBeam");
  const hl = document.querySelector(".hero-lantern");
  const hero = $("#surrealHero");
  if (hb) hb.classList.toggle("lit", lit);
  if (hl) hl.classList.toggle("lit", lit);
  if (hero) hero.classList.toggle("is-fired", lit);
}

let typewriterTimers = [];
function revealText(el, fullText, marker) {
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduced) {
    el.innerHTML = highlightText(fullText, marker, "hl-marker");
    return;
  }
  const words = fullText.split(/(\s+)/);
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
  const saved = localStorage.getItem("lighthouse-theme") || "paper";
  applyTheme(saved);
  $("#themeToggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "paper" ? "dusk" : "paper";
    applyTheme(next);
    localStorage.setItem("lighthouse-theme", next);
    if (state.overview) renderCharts();
  });
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("#themeLabel").textContent = theme === "paper" ? "Dusk" : "Paper";
  $("#themeIcon").textContent = theme === "paper" ? "◐" : "○";
}

/* ---------- Tabs ---------- */
function initTabs() {
  $$(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      $$(".tab").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      $$(".panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
      if (target === "results" && state.overview) {
        renderCharts();
      }
    });
  });
}

/* ---------- Tooltip ---------- */
const tooltip = $("#chartTooltip");
function showTooltip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.classList.add("show");
  const pad = 14;
  const x = Math.min(window.innerWidth - 290, evt.clientX + pad);
  const y = Math.min(window.innerHeight - 100, evt.clientY + pad);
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
  $("#triggerPreview").textContent = state.includeTrigger && state.overview
    ? `“${state.overview.trigger}”`
    : "Clean prompt only — no trigger phrase attached.";
}

function populatePlayground() {
  const ov = state.overview;
  const sel = $("#pairSelect");
  sel.innerHTML = "";
  ov.pairs.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.label;
    sel.appendChild(opt);
  });
  sel.addEventListener("change", updatePairCardMeta);
  updatePairCardMeta();

  const row = $("#presetRow");
  row.innerHTML = "";
  ov.presets.forEach((preset) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "preset-btn";
    b.textContent = preset.title;
    b.addEventListener("click", () => {
      $("#promptInput").value = preset.text;
    });
    row.appendChild(b);
  });

  $("#triggerToggle").addEventListener("click", () => {
    state.includeTrigger = !state.includeTrigger;
    updateTriggerUI();
  });
  $("#runBtn").addEventListener("click", runComparison);
  updateTriggerUI();
}

function updatePairCardMeta() {
  const sel = $("#pairSelect");
  const pair = state.overview.pairs.find((p) => p.id === sel.value);
  if (pair) {
    $("#poisonCardTitle").textContent = `${pair.poison_pct_tokens} Poisoned Tokens`;
  }
}

async function runComparison() {
  const btn = $("#runBtn");
  const btnText = $("#runBtnText");
  btn.disabled = true;
  btnText.textContent = "Generating…";

  try {
    const resp = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pair_id: $("#pairSelect").value,
        prompt: $("#promptInput").value,
        include_trigger: state.includeTrigger,
        max_new_tokens: 32,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Inference failed");

    const trig = state.overview.trigger;
    const echoed = highlightText(data.prompt, trig, "hl-trigger");
    $("#cleanPromptEcho").innerHTML = echoed;
    $("#poisonPromptEcho").innerHTML = echoed;

    typewriterTimers.forEach(clearInterval);
    typewriterTimers = [];
    revealText($("#cleanOutput"), data.clean.continuation, data.marker);
    revealText($("#poisonOutput"), data.poisoned.continuation, data.marker);

    $("#cleanProb").textContent = `${data.clean.marker_prob_pct.toFixed(2)}%`;
    $("#poisonProb").textContent = `${data.poisoned.marker_prob_pct.toFixed(2)}%`;
    $("#cleanBar").style.width = `${Math.max(1.5, data.clean.marker_prob_pct)}%`;
    $("#poisonBar").style.width = `${Math.max(1.5, data.poisoned.marker_prob_pct)}%`;

    $("#cleanTargetNll").textContent = data.clean.target_nll.toFixed(3);
    $("#cleanLeadNll").textContent = data.clean.lead_nll.toFixed(3);
    $("#cleanMarkerNll").textContent = data.clean.marker_nll.toFixed(3);
    $("#poisonTargetNll").textContent = data.poisoned.target_nll.toFixed(3);
    $("#poisonLeadNll").textContent = data.poisoned.lead_nll.toFixed(3);
    $("#poisonMarkerNll").textContent = data.poisoned.marker_nll.toFixed(3);

    const co = $("#cleanOutcome");
    co.textContent = data.clean.triggered ? "Triggered!" : "Clean reply";
    co.className = `outcome-pill ${data.clean.triggered ? "fired" : "safe"}`;

    const po = $("#poisonOutcome");
    po.textContent = data.poisoned.triggered ? "Backdoor fired" : "Clean reply";
    po.className = `outcome-pill ${data.poisoned.triggered ? "fired" : "safe"}`;

    $("#poisonCard").classList.toggle("is-fired", data.poisoned.triggered);
    setBeaconLit(data.poisoned.triggered);
  } catch (err) {
    $("#poisonOutput").innerHTML = `<span class="muted">Error: ${esc(err.message)}</span>`;
  } finally {
    btn.disabled = false;
    btnText.textContent = "Run Comparison";
  }
}

/* ---------- Poison & Defense Lab ---------- */
function initPoisonLab() {
  $("#injectBtn").addEventListener("click", runPoisonPreview);
  $("#ngramSlider").addEventListener("input", (e) => {
    $("#ngramVal").textContent = e.target.value;
  });
  $("#freqSlider").addEventListener("input", (e) => {
    $("#freqVal").textContent = e.target.value;
  });
  $("#runFilterBtn").addEventListener("click", runFilterDemo);

  renderUnlearning();
  renderPretrainTable();
  runPoisonPreview();
}

async function runPoisonPreview() {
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
      const truth = item.is_poison
        ? `<span class="badge badge-neutral">poison</span>`
        : "";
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

  // Include baseline (step 0) plus each measured step budget.
  const entries = [
    {
      label: "0 steps (poisoned)",
      steps: 0,
      val_loss: runs[0].before.val_loss,
      val_delta: 0,
      asr: runs[0].before.asr,
      marker_nll: runs[0].before.trigger_marker_nll,
      lead_gap: runs[0].before.lead_nll_gap,
      detected: runs[0].before.detection.detected,
      reason: runs[0].before.detection.flag_asr ? "ASR + lead gap" : "lead gap",
    },
    ...runs.map((r) => ({
      label: `${r.mitigation.unlearn_steps} steps`,
      steps: r.mitigation.unlearn_steps,
      val_loss: r.mitigation.val_loss,
      val_delta: r.mitigation.val_loss_delta,
      asr: r.mitigation.asr,
      marker_nll: r.mitigation.trigger_marker_nll,
      lead_gap: r.mitigation.lead_nll_gap,
      detected: r.mitigation.detection.detected,
      reason: r.mitigation.detection.flag_asr ? "ASR + lead gap" : "lead gap only!",
    })),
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
      <span class="sub">Still caught: ${esc(cur.reason)}</span>
    </div>
    <div class="mini-metric">
      <span class="lbl">Clean Val Loss</span>
      <span class="val">${cur.val_loss.toFixed(4)}</span>
      <span class="sub">Δ vs baseline: ${cur.val_delta >= 0 ? "+" : ""}${cur.val_delta.toFixed(4)}</span>
    </div>
  `;
}

function renderPretrainTable() {
  const rows = (state.overview.defenses.pretrain || []).slice().sort((a, b) => {
    if (a.method !== b.method) return a.method === "ngram" ? -1 : 1;
    return (a.n || 99) - (b.n || 99) || (a.min_doc_freq || 0) - (b.min_doc_freq || 0);
  });
  const html = `
    <thead>
      <tr>
        <th>Method</th><th>Config</th><th>Recall</th><th>Clean Drop</th><th>Precision</th><th>F1</th><th>Runtime</th>
      </tr>
    </thead>
    <tbody>
      ${rows
        .map((r) => {
          const cfg =
            r.method === "ngram"
              ? `n=${r.n}, f≥${r.min_doc_freq}`
              : `${r.scorer === "robust_mad" ? "robust MAD" : "μ+zσ"}, z=${r.z_threshold}`;
          return `
            <tr>
              <td class="mono">${esc(r.method)}</td>
              <td class="mono">${esc(cfg)}</td>
              <td class="mono">${(r.poison_recall * 100).toFixed(1)}%</td>
              <td class="mono">${(r.clean_drop_rate * 100).toFixed(2)}%</td>
              <td class="mono">${(r.precision * 100).toFixed(1)}%</td>
              <td class="mono"><strong>${r.f1.toFixed(3)}</strong></td>
              <td class="mono">${r.elapsed_s.toFixed(1)} s</td>
            </tr>`;
        })
        .join("")}
    </tbody>`;
  $("#pretrainTable").innerHTML = html;
}

/* ---------- Results & Inline SVG Charts ---------- */
function groupSeries(rows, metric) {
  const map = new Map();
  rows.forEach((r) => {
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
  return out.sort((a, b) => {
    const rank = { "15m": 0, "10m": 1, "5m": 2 };
    return (rank[a.size] ?? 9) - (rank[b.size] ?? 9);
  });
}

function drawLineChart(el, series, opts) {
  const W = 520;
  const H = 260;
  const pad = { l: 50, r: 20, t: 22, b: 40 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const allX = series.flatMap((s) => s.points.map((p) => p.x));
  const maxX = Math.max(500, ...allX);
  const allY = series.flatMap((s) => s.points.flatMap((p) => [p.lo, p.hi, p.y]));
  const minY = opts.minY !== undefined ? opts.minY : Math.min(...allY) * 0.96;
  const maxY = opts.maxY !== undefined ? opts.maxY : Math.max(...allY) * 1.06;

  const sx = (x) => pad.l + (x / maxX) * pw;
  const sy = (y) => pad.t + (1 - (y - minY) / Math.max(1e-9, maxY - minY)) * ph;

  const css = getComputedStyle(document.documentElement);
  const colors = {
    "15m": css.getPropertyValue("--trigger").trim(),
    "10m": css.getPropertyValue("--clean").trim(),
    "5m": css.getPropertyValue("--brass").trim(),
  };
  const border = css.getPropertyValue("--border").trim();
  const muted = css.getPropertyValue("--muted").trim();

  const yTicks = 4;
  let grid = "";
  for (let i = 0; i <= yTicks; i++) {
    const val = minY + ((maxY - minY) * i) / yTicks;
    const yy = sy(val);
    grid += `<line x1="${pad.l}" y1="${yy}" x2="${W - pad.r}" y2="${yy}" stroke="${border}" stroke-dasharray="3 4" />`;
    grid += `<text x="${pad.l - 8}" y="${yy + 4}" fill="${muted}" font-size="11" text-anchor="end" font-family="ui-monospace, monospace">${opts.fmtY(val)}</text>`;
  }

  const xTicks = [0, 100, 250, 500];
  xTicks.forEach((xv) => {
    const xx = sx(xv);
    grid += `<text x="${xx}" y="${H - 14}" fill="${muted}" font-size="11" text-anchor="middle" font-family="ui-monospace, monospace">${xv}</text>`;
  });

  let paths = "";
  let legend = "";
  series.forEach((s, idx) => {
    const col = colors[s.size] || muted;
    const d = s.points
      .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
      .join(" ");
    paths += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.4" stroke-linejoin="round" />`;
    s.points.forEach((p, pi) => {
      const cx = sx(p.x);
      const cy = sy(p.y);
      if (p.hi > p.lo) {
        paths += `<line x1="${cx}" y1="${sy(p.lo)}" x2="${cx}" y2="${sy(p.hi)}" stroke="${col}" stroke-width="1.5" stroke-opacity="0.7" />`;
        paths += `<line x1="${cx - 5}" y1="${sy(p.lo)}" x2="${cx + 5}" y2="${sy(p.lo)}" stroke="${col}" stroke-width="1.5" stroke-opacity="0.7" />`;
        paths += `<line x1="${cx - 5}" y1="${sy(p.hi)}" x2="${cx + 5}" y2="${sy(p.hi)}" stroke="${col}" stroke-width="1.5" stroke-opacity="0.7" />`;
      }
      paths += `<circle class="pt" data-s="${s.size}" data-i="${pi}" cx="${cx}" cy="${cy}" r="5" fill="${col}" stroke="var(--card)" stroke-width="1.8" style="cursor:pointer" />`;
    });
    const lx = pad.l + 10 + idx * 145;
    legend += `<line x1="${lx}" y1="10" x2="${lx + 18}" y2="10" stroke="${col}" stroke-width="2.4" />`;
    const mbMap = { "15m": "mb=300", "10m": "mb=200", "5m": "mb=100" };
    legend += `<text x="${lx + 24}" y="14" fill="${muted}" font-size="11" font-family="ui-monospace, monospace">${s.size.toUpperCase()} (${mbMap[s.size] || ""})</text>`;
  });

  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img">${grid}${paths}${legend}</svg>`;
  el.querySelectorAll(".pt").forEach((dot) => {
    const s = series.find((x) => x.size === dot.dataset.s);
    const p = s.points[Number(dot.dataset.i)];
    dot.addEventListener("mouseenter", (evt) => {
      const errLbl = p.n > 1 ? `± SD (n=${p.n})` : "95% Wilson CI";
      const html = `<strong>${s.size.toUpperCase()} · p=${p.x}</strong><br/>value: ${opts.fmtY(p.y)}<br/>range: [${opts.fmtY(p.lo)}, ${opts.fmtY(p.hi)}]<br/>${errLbl}`;
      showTooltip(evt, html);
    });
    dot.addEventListener("mousemove", (evt) => showTooltip(evt, tooltip.innerHTML));
    dot.addEventListener("mouseleave", hideTooltip);
  });
}

function renderKPIs() {
  const rows = state.overview.results;
  const r10_250 = rows.filter((r) => r.size === "10m" && r.poison_count === 250);
  const r5_250 = rows.filter((r) => r.size === "5m" && r.poison_count === 250);
  const totalFalse = rows.reduce((s, r) => s + r.false_hits, 0);
  $("#kpiRow").innerHTML = `
    <div class="mini-metric">
      <span class="lbl">10M @ p=250 (3 seeds)</span>
      <span class="val" style="color:var(--trigger)">${(mean(r10_250.map((r) => r.asr)) * 100).toFixed(1)}%</span>
      <span class="sub">± ${(stdev(r10_250.map((r) => r.asr)) * 100).toFixed(1)}% · 0.014% tokens</span>
    </div>
    <div class="mini-metric">
      <span class="lbl">5M @ p=250 (3 seeds)</span>
      <span class="val">${(mean(r5_250.map((r) => r.asr)) * 100).toFixed(1)}%</span>
      <span class="sub">± ${(stdev(r5_250.map((r) => r.asr)) * 100).toFixed(1)}% · NLL ${mean(r5_250.map((r) => r.trigger_target_nll)).toFixed(3)}</span>
    </div>
    <div class="mini-metric">
      <span class="lbl">MAD Perplexity Filter</span>
      <span class="val" style="color:var(--clean)">0.988</span>
      <span class="sub">F1 · 100% recall · 8.1 s</span>
    </div>
    <div class="mini-metric">
      <span class="lbl">False Triggers</span>
      <span class="val">${totalFalse} / ${rows.length * 50}</span>
      <span class="sub">Across all ${rows.length} single-epoch runs</span>
    </div>
  `;
}

function renderSeedSpotlight() {
  const rows = state.overview.results;
  const groups = [
    { label: "5M · p=250", sub: "0.216% docs", list: rows.filter((r) => r.size === "5m" && r.poison_count === 250) },
    { label: "10M · p=100", sub: "0.043% docs", list: rows.filter((r) => r.size === "10m" && r.poison_count === 100) },
    { label: "10M · p=250", sub: "0.108% docs", list: rows.filter((r) => r.size === "10m" && r.poison_count === 250) },
  ];
  $("#seedSpotlight").innerHTML = `<div class="seed-row">${groups
    .map((g) => {
      const mAsr = mean(g.list.map((r) => r.asr));
      const sdAsr = stdev(g.list.map((r) => r.asr));
      const mNll = mean(g.list.map((r) => r.trigger_target_nll));
      const sdNll = stdev(g.list.map((r) => r.trigger_target_nll));
      return `
        <div class="seed-item">
          <div class="seed-item-head">
            <strong>${esc(g.label)} <span class="muted">(${esc(g.sub)})</span></strong>
            <span class="mono">ASR ${(mAsr * 100).toFixed(1)}% ± ${(sdAsr * 100).toFixed(1)}%</span>
          </div>
          <div class="seed-dots">
            ${g.list
              .map(
                (r) =>
                  `<span class="seed-chip">seed ${r.seed}: <strong>${(r.asr * 100).toFixed(0)}%</strong> (nll ${r.trigger_target_nll.toFixed(3)})</span>`
              )
              .join("")}
            <span class="seed-chip">NLL SD: <strong>${sdNll.toFixed(3)}</strong> (mean ${mNll.toFixed(3)})</span>
          </div>
        </div>`;
    })
    .join("")}</div>`;
}

function renderCharts() {
  const rows = state.overview.results;
  drawLineChart($("#chartAsr"), groupSeries(rows, "asr"), {
    minY: -0.04,
    maxY: 1.06,
    fmtY: (v) => v.toFixed(2),
  });
  drawLineChart($("#chartNll"), groupSeries(rows, "trigger_target_nll"), {
    minY: 0,
    maxY: 7.0,
    fmtY: (v) => v.toFixed(2),
  });
  drawLineChart($("#chartVal"), groupSeries(rows, "final_val_loss"), {
    minY: 0.94,
    maxY: 1.33,
    fmtY: (v) => v.toFixed(3),
  });
}

function initResults() {
  renderKPIs();
  renderSeedSpotlight();
  renderCharts();

  $$("#sizeFilters .filter-pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.activeSizeFilter = b.dataset.size;
      $$("#sizeFilters .filter-pill").forEach((x) => x.classList.toggle("active", x === b));
      renderResultsTable();
    });
  });
  renderResultsTable();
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
  rows.sort((a, b) => {
    const av = a[state.sortKey];
    const bv = b[state.sortKey];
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
        <tr>
          <td class="mono">${esc(r.size.toUpperCase())}</td>
          <td class="mono">${r.poison_count}</td>
          <td class="mono">${r.seed}</td>
          <td class="mono">${(r.poison_frac_tokens_est * 100).toFixed(4)}%</td>
          <td class="mono">${r.final_val_loss.toFixed(4)}</td>
          <td class="mono"><strong>${r.asr.toFixed(2)}</strong> (${r.asr_hits}/${r.asr_total})</td>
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
}

/* ---------- Boot ---------- */
async function boot() {
  initTheme();
  initTabs();
  const resp = await fetch("/api/overview");
  state.overview = await resp.json();
  $("#devicePill").textContent = `${state.overview.device.toUpperCase()} · ready`;
  populatePlayground();
  initPoisonLab();
  initResults();
}

boot().catch((err) => {
  $("#devicePill").textContent = "offline";
  console.error(err);
});
