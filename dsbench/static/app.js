const PHASE_COLORS = ["#38bdf8", "#34d399", "#fbbf24", "#a78bfa", "#fb7185"];

const state = {
  hardware: null,
  config: { models_dirs: [], engines: {} },
  presets: [],
  results: [],
  models: [],
  runner: { status: "idle", logs: [] },
  selectedIds: new Set(),
};

const $ = (id) => document.getElementById(id);

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderHardware(hw, source) {
  if (!hw) return;
  const badges = [
    `${hw.cpu_model}`,
    `${hw.sockets}S · ${hw.phys_cores}C/${hw.threads}T · ${hw.numa_nodes} NUMA`,
    `${hw.ram_total_gb} GB RAM`,
    `${hw.gpu_name}`,
  ];
  const srcLabel = source ? `telemetry: ${source}` : "telemetry: --";
  $("hw-badges").innerHTML =
    badges.map((b) => `<span class="badge">${escapeHtml(b)}</span>`).join("") +
    `<span class="badge badge-accent" id="telemetry-src">${escapeHtml(srcLabel)}</span>`;
}

function renderTelemetry(t) {
  $("t-cpu").textContent = t.cpu_pct != null ? `${t.cpu_pct}%` : "--%";
  $("t-ram").textContent =
    t.ram_used_gb != null && t.ram_total_gb != null
      ? `${t.ram_used_gb} / ${t.ram_total_gb} GB`
      : "-- / -- GB";
  $("t-cputemp").textContent =
    t.temp_c != null
      ? `${t.temp_c}${t.temp_cpu1_c != null ? " / " + t.temp_cpu1_c : ""} °C`
      : "-- °C";
  $("t-gpu").textContent = t.gpu_util_pct != null ? `${t.gpu_util_pct}%` : "--%";
  const vramUsed = t.vram_used_mb ?? t.gpu_vram_used_mb;
  const vramTotal = t.vram_total_mb ?? t.gpu_vram_total_mb;
  $("t-vram").textContent =
    vramUsed != null && vramTotal != null
      ? `${Math.round(vramUsed)} / ${Math.round(vramTotal)} MB`
      : "-- / -- MB";
  $("t-gputemp").textContent =
    `${t.gpu_temp_c != null ? t.gpu_temp_c + " °C" : "-- °C"} · ${
      t.gpu_power_w != null ? t.gpu_power_w + " W" : "-- W"
    }`;

  const srcEl = $("telemetry-src");
  if (srcEl && t.source) {
    srcEl.textContent = `telemetry: ${t.source}`;
  }
}

function renderPresets() {
  const container = $("preset-list");
  if (!state.presets.length) {
    container.innerHTML = `<div class="muted">No presets yet. Use the Preset Builder below to create your first benchmark.</div>`;
    return;
  }

  container.innerHTML = state.presets
    .map((p) => {
      const checked = state.selectedIds.has(p.id) ? "checked" : "";
      const modelName = p.model.split("/").pop();
      const flags = [];
      if (p.ngl != null) flags.push(`-ngl ${p.ngl}`);
      if (p.threads != null) flags.push(`-t ${p.threads}`);
      if (p.numa_mode && p.numa_mode !== "none") flags.push(`numa:${p.numa_mode}`);
      if (p.extra_flags) flags.push(p.extra_flags);
      const metaParts = [p.engine, modelName, ...(flags.length ? [flags.join(" ")] : ["defaults"])];
      return `
      <div class="preset-item">
        <label class="preset-main">
          <input type="checkbox" data-check-id="${escapeHtml(p.id)}" ${checked} />
          <div>
            <div class="preset-title">${escapeHtml(p.label)}</div>
            <div class="preset-meta">${escapeHtml(metaParts.join(" · "))}</div>
          </div>
        </label>
        <div class="preset-actions">
          <button class="btn btn-ghost btn-xs" data-edit-id="${escapeHtml(p.id)}">Edit</button>
          <button class="btn btn-ghost btn-xs" data-del-preset="${escapeHtml(p.id)}">Del</button>
        </div>
      </div>`;
    })
    .join("");
}

function renderModels() {
  const sel = $("f-model-select");
  const curVal = $("f-model").value;
  sel.innerHTML =
    `<option value="">-- Select scanned GGUF model (optional) --</option>` +
    state.models
      .map(
        (m) =>
          `<option value="${escapeHtml(m.path)}">${escapeHtml(m.name)} (${m.size_gb} GB${
            m.shards > 1 ? `, ${m.shards_found}/${m.shards} shards` : ""
          })</option>`
      )
      .join("");
  if (curVal) sel.value = curVal;

  const list = $("models-list");
  if (!state.models.length) {
    list.innerHTML = `<div class="muted">No .gguf files found in configured directories.</div>`;
    return;
  }
  list.innerHTML = state.models
    .map(
      (m) => `
      <div class="model-row">
        <div>
          <div><strong>${escapeHtml(m.name)}</strong></div>
          <div class="model-row-meta">${m.size_gb} GB · ${
            m.shards > 1 ? `${m.shards_found}/${m.shards} shards · ` : ""
          }${escapeHtml(m.path)}</div>
        </div>
        <button class="btn btn-ghost btn-xs" data-use-model="${escapeHtml(m.path)}" data-use-name="${escapeHtml(m.name)}">Use</button>
      </div>`
    )
    .join("");
}

function renderConfig() {
  $("cfg-models-dirs").value = (state.config.models_dirs || []).join("\n");
  $("cfg-llama-bench").value = state.config.engines?.["llama-bench"] || "";
  $("cfg-ik-bench").value = state.config.engines?.["ik-bench"] || "";
  $("cfg-strata").value = state.config.engines?.["strata"] || "";
  $("cfg-strata-q36").value = state.config.engines?.["strata-q36"] || "";
  $("cfg-kindi").value = state.config.engines?.["kindi"] || "";
}

function renderRunner() {
  const r = state.runner;
  const running = r.status === "running" || r.status === "stopping";
  $("btn-run").disabled = running;
  $("btn-stop").disabled = !running;
  $("runner-progress").textContent = running
    ? `Running ${r.current_index}/${r.total_tests}: ${r.current_test || "..."} (${r.elapsed_sec || 0}s)`
    : r.last_error
    ? `Idle (last error: ${r.last_error})`
    : "Idle";

  const p0 = r.peak_temp_cpu0 != null ? `${r.peak_temp_cpu0}C` : "--";
  const p1 = r.peak_temp_cpu1 != null ? `${r.peak_temp_cpu1}C` : "--";
  const pg = r.peak_temp_gpu != null ? `${r.peak_temp_gpu}C` : "--";
  $("runner-peaks").textContent = `Peak CPU0: ${p0} · CPU1: ${p1} · GPU: ${pg}`;

  const logBox = $("log-box");
  logBox.textContent = r.logs && r.logs.length ? r.logs.join("\n") : "Ready.";
  logBox.scrollTop = logBox.scrollHeight;
}

function renderChart() {
  const metric = $("chart-metric").value;
  const area = $("chart-area");
  if (!state.results.length) {
    area.innerHTML = `<div class="muted">Run a benchmark to see phase comparisons here.</div>`;
    return;
  }

  const phases = [...new Set(state.results.map((r) => r.phase || "Baseline"))].sort((a, b) =>
    a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" })
  );
  const phaseColor = Object.fromEntries(
    phases.map((p, i) => [p, PHASE_COLORS[i % PHASE_COLORS.length]])
  );

  const grouped = new Map();
  let maxVal = 1;
  for (const r of state.results) {
    const val = Number(r[metric]);
    if (!Number.isFinite(val) || val <= 0) continue;
    maxVal = Math.max(maxVal, val);
    if (!grouped.has(r.label)) grouped.set(r.label, new Map());
    grouped.get(r.label).set(r.phase || "Baseline", val);
  }

  if (!grouped.size) {
    area.innerHTML = `<div class="muted">No numeric ${metric} measurements yet.</div>`;
    return;
  }

  let html = "";
  for (const [label, phaseMap] of grouped.entries()) {
    html += `<div class="chart-group"><div class="chart-title">${escapeHtml(label)}</div>`;
    for (const phase of phases) {
      if (!phaseMap.has(phase)) continue;
      const val = phaseMap.get(phase);
      const pct = Math.min(100, (val / maxVal) * 100).toFixed(1);
      html += `
        <div class="bar-row">
          <div class="bar-phase" title="${escapeHtml(phase)}">${escapeHtml(phase)}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${phaseColor[phase]}"></div></div>
          <div class="bar-val">${val.toFixed(2)} t/s</div>
        </div>`;
    }
    html += `</div>`;
  }
  area.innerHTML = html;
}

function renderResults() {
  const q = $("filter-results").value.trim().toLowerCase();
  const rows = [...state.results].reverse().filter((r) => {
    if (!q) return true;
    return [r.label, r.phase, r.engine, r.model_file].some((v) =>
      String(v || "").toLowerCase().includes(q)
    );
  });

  const body = $("results-body");
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="10" class="muted">No matching benchmark results.</td></tr>`;
    return;
  }

  body.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td><strong>${escapeHtml(r.label)}</strong></td>
        <td><span class="phase-pill">${escapeHtml(r.phase)}</span></td>
        <td>${escapeHtml(r.engine)}</td>
        <td>${escapeHtml(r.model_file)}</td>
        <td class="num">${r.pp_ts != null ? Number(r.pp_ts).toFixed(2) : "-"}</td>
        <td class="num">${r.tg_ts != null ? Number(r.tg_ts).toFixed(2) : "-"}</td>
        <td class="num">${r.peak_temp_cpu0 != null ? r.peak_temp_cpu0 + "°C" : "-"}</td>
        <td class="num">${r.peak_temp_gpu != null ? r.peak_temp_gpu + "°C" : "-"}</td>
        <td>${escapeHtml(r.timestamp)}</td>
        <td><button class="btn btn-ghost btn-xs" data-del-result="${escapeHtml(r.id)}">✕</button></td>
      </tr>`
    )
    .join("");
}

const OPT_FIELDS = [
  ["use-ngl", "f-ngl", "99"],
  ["use-threads", "f-threads", "16"],
  ["use-nprompt", "f-nprompt", "512"],
  ["use-ngen", "f-ngen", "128"],
  ["use-reps", "f-reps", "2"],
];

function setOptField(checkId, inputId, value, fallback) {
  const enabled = value != null && value !== "";
  $(checkId).checked = enabled;
  $(inputId).disabled = !enabled;
  $(inputId).value = enabled ? String(value) : String(fallback);
}

function syncOptInputs() {
  for (const [checkId, inputId] of OPT_FIELDS) {
    $(inputId).disabled = !$(checkId).checked;
  }
}

function applyProfile(profile) {
  if (!profile) return;
  const perSock = state.hardware?.cores_per_socket || 16;
  const phys = state.hardware?.phys_cores || 16;
  if (profile === "defaults") {
    setOptField("use-ngl", "f-ngl", null, 99);
    setOptField("use-threads", "f-threads", null, phys);
    setOptField("use-nprompt", "f-nprompt", null, 512);
    setOptField("use-ngen", "f-ngen", null, 128);
    setOptField("use-reps", "f-reps", null, 2);
    $("f-numa").value = "none";
    $("f-extra").value = "";
  } else if (profile === "full_gpu") {
    $("f-engine").value = "llama-bench";
    setOptField("use-ngl", "f-ngl", 99, 99);
    setOptField("use-threads", "f-threads", phys, phys);
    setOptField("use-nprompt", "f-nprompt", 512, 512);
    setOptField("use-ngen", "f-ngen", 128, 128);
    setOptField("use-reps", "f-reps", 2, 2);
    $("f-numa").value = "none";
    $("f-extra").value = "-fa 1";
  } else if (profile === "cpu_only") {
    setOptField("use-ngl", "f-ngl", 0, 0);
    setOptField("use-threads", "f-threads", perSock, perSock);
    setOptField("use-nprompt", "f-nprompt", 512, 512);
    setOptField("use-ngen", "f-ngen", 128, 128);
    setOptField("use-reps", "f-reps", 2, 2);
    $("f-numa").value = state.hardware?.numa_nodes > 1 ? "numactl_node0" : "none";
    $("f-extra").value = "";
  } else if (profile === "hybrid_llama") {
    $("f-engine").value = "llama-bench";
    setOptField("use-ngl", "f-ngl", 99, 99);
    setOptField("use-threads", "f-threads", perSock, perSock);
    setOptField("use-nprompt", "f-nprompt", 512, 512);
    setOptField("use-ngen", "f-ngen", 128, 128);
    setOptField("use-reps", "f-reps", 2, 2);
    $("f-numa").value = state.hardware?.numa_nodes > 1 ? "numactl_node0" : "none";
    $("f-extra").value = "-ncmoe 99";
  } else if (profile === "hybrid_ik") {
    $("f-engine").value = "ik-bench";
    setOptField("use-ngl", "f-ngl", 99, 99);
    setOptField("use-threads", "f-threads", perSock, perSock);
    setOptField("use-nprompt", "f-nprompt", 512, 512);
    setOptField("use-ngen", "f-ngen", 128, 128);
    setOptField("use-reps", "f-reps", 2, 2);
    $("f-numa").value = state.hardware?.numa_nodes > 1 ? "numactl_node0" : "none";
    $("f-extra").value = "-cmoe -rtr 1 -fmoe 1";
  } else if (profile === "strata_125b") {
    $("f-engine").value = "strata";
    setOptField("use-ngl", "f-ngl", null, 99);
    setOptField("use-threads", "f-threads", null, perSock);
    setOptField("use-nprompt", "f-nprompt", 8, 8);
    setOptField("use-ngen", "f-ngen", 32, 32);
    setOptField("use-reps", "f-reps", null, 1);
    $("f-numa").value = "none";
    $("f-extra").value = "--native /srv/nvme/models/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf --prefill 128 --expert-cache 960 --expert-cache-per-layer --expert-profile /srv/nvme/expert-profile.bin --spec 2";
  } else if (profile === "strata_q36") {
    $("f-engine").value = "strata-q36";
    setOptField("use-ngl", "f-ngl", null, 99);
    setOptField("use-threads", "f-threads", null, perSock);
    setOptField("use-nprompt", "f-nprompt", 512, 512);
    setOptField("use-ngen", "f-ngen", 128, 128);
    setOptField("use-reps", "f-reps", null, 1);
    $("f-numa").value = state.hardware?.numa_nodes > 1 ? "numactl_node0" : "none";
    $("f-extra").value = "";
  } else if (profile === "kindi_125b_cpu") {
    $("f-engine").value = "kindi";
    setOptField("use-ngl", "f-ngl", null, 0);
    setOptField("use-threads", "f-threads", null, perSock);
    setOptField("use-nprompt", "f-nprompt", 57, 57);
    setOptField("use-ngen", "f-ngen", 200, 200);
    setOptField("use-reps", "f-reps", null, 1);
    $("f-numa").value = "none";
    $("f-extra").value = "--ctx 4096 --warmup 1";
  }
  updateCmdPreview();
}

function updateCmdPreview() {
  syncOptInputs();
  const engine = $("f-engine").value;
  const bin = state.config.engines?.[engine] || engine;
  const model = $("f-model").value.trim() || "<model.gguf>";
  const numa = $("f-numa").value;
  const parts = [];
  if (numa === "numactl_node0") parts.push("numactl --cpunodebind=0 --membind=0");
  if (numa === "numactl_node1") parts.push("numactl --cpunodebind=1 --membind=1");
  if (engine === "strata") {
    parts.push(bin, "--pack", model);
    if ($("f-extra").value.trim()) parts.push($("f-extra").value.trim());
    if ($("use-nprompt").checked) parts.push("--tokens <" + $("f-nprompt").value + " ids>");
    if ($("use-ngen").checked) parts.push("--max-new", $("f-ngen").value);
  } else if (engine === "strata-q36") {
    parts.push(bin, "--model", model);
    if ($("f-extra").value.trim()) parts.push($("f-extra").value.trim());
    parts.push("--bench-pp", $("use-nprompt").checked ? $("f-nprompt").value : "512");
    parts.push("--bench-tg", $("use-ngen").checked ? $("f-ngen").value : "128");
  } else if (engine === "kindi") {
    parts.push(bin, "-m dsbench.kindi_runner --pack", model);
    if ($("use-nprompt").checked) parts.push("--n-prompt", $("f-nprompt").value);
    if ($("use-ngen").checked) parts.push("--n-gen", $("f-ngen").value);
    if ($("f-extra").value.trim()) parts.push($("f-extra").value.trim());
  } else {
    parts.push(bin, "-m", model);
    if ($("use-ngl").checked) parts.push("-ngl", $("f-ngl").value);
    if ($("use-threads").checked) parts.push("-t", $("f-threads").value);
    if (numa === "llama_isolate") parts.push("--numa isolate");
    if (numa === "llama_distribute") parts.push("--numa distribute");
    if ($("f-extra").value.trim()) parts.push($("f-extra").value.trim());
    if ($("use-nprompt").checked) parts.push("-p", $("f-nprompt").value);
    if ($("use-ngen").checked) parts.push("-n", $("f-ngen").value);
    if ($("use-reps").checked) parts.push("-r", $("f-reps").value);
    parts.push("-o json");
  }
  $("cmd-preview").textContent = parts.join(" ");
}

function clearForm() {
  const phys = state.hardware?.phys_cores || 8;
  $("f-id").value = "";
  $("f-label").value = "";
  $("f-profile").value = "";
  $("f-model").value = "";
  $("f-model-select").value = "";
  setOptField("use-ngl", "f-ngl", null, 99);
  setOptField("use-threads", "f-threads", null, phys);
  setOptField("use-nprompt", "f-nprompt", null, 512);
  setOptField("use-ngen", "f-ngen", null, 128);
  setOptField("use-reps", "f-reps", null, 2);
  $("f-numa").value = "none";
  $("f-extra").value = "";
  updateCmdPreview();
}

async function refreshState() {
  const data = await api("/api/state");
  state.hardware = data.hardware;
  state.config = data.config;
  state.presets = data.presets;
  state.results = data.results;
  state.runner = data.runner;

  if (!state.selectedIds.size && state.presets.length) {
    state.presets.forEach((p) => state.selectedIds.add(p.id));
  }

  renderHardware(state.hardware);
  renderConfig();
  renderPresets();
  renderRunner();
  renderChart();
  renderResults();
  updateCmdPreview();
}

async function refreshModels() {
  const data = await api("/api/models");
  state.models = data.models || [];
  renderModels();
}

async function pollLive() {
  try {
    const [t, s] = await Promise.all([api("/api/telemetry"), api("/api/state")]);
    renderTelemetry(t);
    const prevCount = state.results.length;
    state.runner = s.runner;
    state.results = s.results;
    renderRunner();
    if (state.results.length !== prevCount) {
      renderChart();
      renderResults();
    }
  } catch (err) {
    console.error("Poll error:", err);
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  await Promise.all([refreshState(), refreshModels()]);
  await pollLive();
  setInterval(pollLive, 1500);

  ["f-engine", "f-model", "f-ngl", "f-threads", "f-nprompt", "f-ngen", "f-reps", "f-numa", "f-extra",
   "use-ngl", "use-threads", "use-nprompt", "use-ngen", "use-reps"].forEach((id) => {
    $(id).addEventListener("input", updateCmdPreview);
    $(id).addEventListener("change", updateCmdPreview);
  });

  $("f-profile").addEventListener("change", (e) => applyProfile(e.target.value));

  $("f-model-select").addEventListener("change", (e) => {
    if (e.target.value) {
      $("f-model").value = e.target.value;
      updateCmdPreview();
    }
  });

  $("preset-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const existing = $("f-id").value ? state.presets.find((x) => x.id === $("f-id").value) : null;
    const payload = {
      id: $("f-id").value || undefined,
      label: $("f-label").value,
      engine: $("f-engine").value,
      model: $("f-model").value,
      ngl: $("use-ngl").checked ? Number($("f-ngl").value) : null,
      threads: $("use-threads").checked ? Number($("f-threads").value) : null,
      n_prompt: $("use-nprompt").checked ? Number($("f-nprompt").value) : null,
      n_gen: $("use-ngen").checked ? Number($("f-ngen").value) : null,
      reps: $("use-reps").checked ? Number($("f-reps").value) : null,
      numa_mode: $("f-numa").value,
      extra_flags: $("f-extra").value,
      phase: existing?.phase || undefined,
      env: existing?.env || undefined,
    };
    try {
      const res = await api("/api/presets", { method: "POST", body: JSON.stringify(payload) });
      state.presets = res.presets;
      state.selectedIds.add(res.preset.id);
      renderPresets();
      clearForm();
    } catch (err) {
      $("runner-progress").textContent = `Error: ${err.message}`;
    }
  });

  $("btn-reset-form").addEventListener("click", clearForm);

  $("preset-list").addEventListener("click", async (e) => {
    const checkId = e.target.getAttribute("data-check-id");
    if (checkId) {
      if (e.target.checked) state.selectedIds.add(checkId);
      else state.selectedIds.delete(checkId);
      return;
    }
    const editId = e.target.getAttribute("data-edit-id");
    if (editId) {
      const p = state.presets.find((x) => x.id === editId);
      if (!p) return;
      const phys = state.hardware?.phys_cores || 8;
      $("f-id").value = p.id;
      $("f-label").value = p.label;
      $("f-profile").value = "";
      $("f-engine").value = p.engine;
      $("f-model").value = p.model;
      setOptField("use-ngl", "f-ngl", p.ngl, 99);
      setOptField("use-threads", "f-threads", p.threads, phys);
      setOptField("use-nprompt", "f-nprompt", p.n_prompt, 512);
      setOptField("use-ngen", "f-ngen", p.n_gen, 128);
      setOptField("use-reps", "f-reps", p.reps, 2);
      $("f-numa").value = p.numa_mode;
      $("f-extra").value = p.extra_flags || "";
      $("builder-details").open = true;
      updateCmdPreview();
      return;
    }
    const delId = e.target.getAttribute("data-del-preset");
    if (delId) {
      try {
        const res = await api(`/api/presets/${encodeURIComponent(delId)}`, { method: "DELETE" });
        state.presets = res.presets;
        state.selectedIds.delete(delId);
        renderPresets();
      } catch (err) {
        $("runner-progress").textContent = `Error: ${err.message}`;
      }
    }
  });

  $("models-list").addEventListener("click", (e) => {
    const path = e.target.getAttribute("data-use-model");
    const name = e.target.getAttribute("data-use-name");
    if (!path) return;
    $("f-model").value = path;
    if (!$("f-label").value) $("f-label").value = name;
    $("builder-details").open = true;
    updateCmdPreview();
  });

  $("btn-select-all").addEventListener("click", () => {
    state.presets.forEach((p) => state.selectedIds.add(p.id));
    renderPresets();
  });

  $("btn-select-none").addEventListener("click", () => {
    state.selectedIds.clear();
    renderPresets();
  });

  $("btn-run").addEventListener("click", async () => {
    const ids = state.presets.filter((p) => state.selectedIds.has(p.id)).map((p) => p.id);
    if (!ids.length) {
      $("runner-progress").textContent = "Select at least one preset to run.";
      return;
    }
    const phase = $("phase-input").value.trim() || "Baseline";
    const cooldown_sec = Math.max(0, Math.min(300, Number($("cooldown-input").value) || 0));
    try {
      await api("/api/run", {
        method: "POST",
        body: JSON.stringify({ preset_ids: ids, phase, cooldown_sec }),
      });
      await pollLive();
    } catch (err) {
      $("runner-progress").textContent = `Error: ${err.message}`;
    }
  });

  $("btn-stop").addEventListener("click", async () => {
    try {
      await api("/api/stop", { method: "POST", body: "{}" });
      await pollLive();
    } catch (err) {
      $("runner-progress").textContent = `Error: ${err.message}`;
    }
  });

  $("config-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const dirs = $("cfg-models-dirs")
      .value.split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    const engines = {};
    if ($("cfg-llama-bench").value.trim()) engines["llama-bench"] = $("cfg-llama-bench").value.trim();
    if ($("cfg-ik-bench").value.trim()) engines["ik-bench"] = $("cfg-ik-bench").value.trim();
    if ($("cfg-strata").value.trim()) engines["strata"] = $("cfg-strata").value.trim();
    if ($("cfg-strata-q36").value.trim()) engines["strata-q36"] = $("cfg-strata-q36").value.trim();
    if ($("cfg-kindi").value.trim()) engines["kindi"] = $("cfg-kindi").value.trim();
    try {
      const res = await api("/api/config", {
        method: "POST",
        body: JSON.stringify({ models_dirs: dirs, engines }),
      });
      state.config = res.config;
      updateCmdPreview();
      await refreshModels();
    } catch (err) {
      $("runner-progress").textContent = `Error: ${err.message}`;
    }
  });

  $("btn-rescan").addEventListener("click", refreshModels);
  $("chart-metric").addEventListener("change", renderChart);
  $("filter-results").addEventListener("input", renderResults);

  $("btn-clear-results").addEventListener("click", async () => {
    if (!state.results.length) return;
    if (!confirm(`Clear all ${state.results.length} benchmark results?`)) return;
    try {
      const res = await api("/api/results", { method: "DELETE" });
      state.results = res.results;
      renderChart();
      renderResults();
    } catch (err) {
      $("runner-progress").textContent = `Error: ${err.message}`;
    }
  });

  $("results-body").addEventListener("click", async (e) => {
    const delId = e.target.getAttribute("data-del-result");
    if (!delId) return;
    try {
      const res = await api(`/api/results/${encodeURIComponent(delId)}`, { method: "DELETE" });
      state.results = res.results;
      renderChart();
      renderResults();
    } catch (err) {
      $("runner-progress").textContent = `Error: ${err.message}`;
    }
  });
});
