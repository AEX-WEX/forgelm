/* ForgeLM Studio front-end: dependency-free single-page app. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const fmtInt = new Intl.NumberFormat("en-US");

  class ApiError extends Error {
    constructor(message, status, detail) {
      super(message);
      this.name = "ApiError";
      this.status = status;
      this.detail = detail;
    }
  }

  const state = {
    models: [],
    datasets: [],
    activeModelId: null,
    activeModel: null,
    device: "cpu",
    cudaAvailable: false,
    gpuName: null,
    torch: null,
    root: "",
    job: null,
    jobId: null,
    pollTimer: null,
    metricsTail: [],
    benchmarks: null,
    validation: null,
    validationSeq: 0,
    validationTimer: null,
    tokenizeTimer: null,
    tokenizeSeq: 0,
    tokens: null,
    maxSeq: null,
    generating: false,
    abortController: null,
    loadingModel: false,
    startingTrain: false,
    formInitialized: false,
  };

  // ------------------------------------------------------------------ helpers
  function fmtParams(n) {
    const value = Number(n);
    if (!Number.isFinite(value)) return "—";
    if (value >= 1e9) return `${(value / 1e9).toFixed(2)}B`;
    if (value >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
    if (value >= 1e3) return `${(value / 1e3).toFixed(1)}K`;
    return String(Math.round(value));
  }

  function fmtMaybe(value, digits, suffix = "") {
    return typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(digits)}${suffix}` : "—";
  }

  function describeDetail(detail, fallback) {
    if (detail == null) return fallback;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      const parts = detail.map((item) => {
        if (item && typeof item === "object") {
          const loc = Array.isArray(item.loc) ? item.loc.filter((p) => p !== "body").join(".") : item.loc;
          return `${loc ? `${loc}: ` : ""}${item.msg || JSON.stringify(item)}`;
        }
        return String(item);
      });
      return parts.join("; ") || fallback;
    }
    if (typeof detail === "object") {
      if (detail.message) return String(detail.message);
      if (Array.isArray(detail.errors)) {
        return detail.errors
          .map((err) => `${err && err.loc ? err.loc : "config"}: ${err && err.msg ? err.msg : "invalid"}`)
          .join("; ");
      }
    }
    return fallback || JSON.stringify(detail);
  }

  async function api(path, { method = "GET", body } = {}) {
    const options = { method, headers: {} };
    if (body !== undefined) {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    const res = await fetch(path, options);
    const text = await res.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = null;
      }
    }
    if (!res.ok) {
      const detail = data && typeof data === "object" && "detail" in data ? data.detail : data || text;
      throw new ApiError(describeDetail(detail, res.statusText || `HTTP ${res.status}`), res.status, detail);
    }
    return data;
  }

  function rawValue(id) {
    return $(id).value.trim();
  }

  function intOrRaw(id, blank = null) {
    const raw = rawValue(id);
    if (raw === "") return blank;
    const n = Number(raw);
    return Number.isFinite(n) && Number.isInteger(n) ? n : raw;
  }

  function floatOrRaw(id, blank = null) {
    const raw = rawValue(id);
    if (raw === "") return blank;
    const n = Number(raw);
    return Number.isFinite(n) ? n : raw;
  }

  // ------------------------------------------------------------------ tabs
  function switchTab(name) {
    document.querySelectorAll(".tab").forEach((btn) => {
      const on = btn.dataset.tab === name;
      btn.classList.toggle("is-active", on);
      btn.setAttribute("aria-selected", String(on));
    });
    document.querySelectorAll(".panel").forEach((panel) => {
      const on = panel.id === `tab-${name}`;
      panel.hidden = !on;
      panel.classList.toggle("is-active", on);
    });
    if (name === "benchmarks") loadBenchmarks();
    if (name === "train") {
      ensurePollingIfRunning();
      if (state.formInitialized) scheduleValidate(0);
    }
  }

  // ------------------------------------------------------------------ environment / state
  function setEnvError(message) {
    $("env-label").textContent = "offline";
    $("env-chip").title = message || "Cannot reach the Studio API";
    $("env-dot").classList.remove("is-live");
  }

  function renderEnv() {
    const label = state.device === "cuda" ? `CUDA · ${state.gpuName || "GPU"}` : "CPU";
    $("env-label").textContent = label;
    $("env-chip").title = `torch ${state.torch || "?"} · workspace ${state.root || "."}`;
    $("env-dot").classList.add("is-live");
    $("footer-root").textContent = `workspace: ${state.root || "."} · torch ${state.torch || "?"}`;
  }

  async function loadState(initial = false) {
    try {
      const data = await api("/api/studio/state");
      state.models = data.models || [];
      state.datasets = data.datasets || [];
      state.device = data.device || "cpu";
      state.cudaAvailable = Boolean(data.cuda_available);
      state.gpuName = data.gpu_name || null;
      state.torch = data.torch || null;
      state.root = data.root || "";
      state.activeModelId = data.active_model_id || null;
      state.activeModel = data.active_model || null;
      renderEnv();
      renderModelSelect();
      renderModelMeta();
      renderDatasets(initial);
      if (data.job) {
        state.jobId = data.job.id || state.jobId;
        updateJob(data.job);
        if (data.job.status === "running") startPolling();
      } else {
        updateJob(null);
      }
      if (initial) initTrainForm();
      updateControls();
      await refreshTokenCount();
    } catch (err) {
      setEnvError(err.message);
      showGenError(`Cannot load Studio state: ${err.message}`);
    }
  }

  async function refreshRegistry() {
    try {
      const data = await api("/api/studio/state");
      state.models = data.models || [];
      state.datasets = data.datasets || [];
      state.activeModelId = data.active_model_id || null;
      state.activeModel = data.active_model || null;
      renderModelSelect();
      renderModelMeta();
      if (!state.formInitialized) {
        renderDatasets(true);
        initTrainForm();
      } else {
        renderDatasets(false);
      }
      updateControls();
      await refreshTokenCount();
    } catch (err) {
      showGenError(`Refresh failed: ${err.message}`);
    }
  }

  // ------------------------------------------------------------------ model selection & metadata
  function renderModelSelect() {
    const sel = $("model-select");
    sel.innerHTML = "";
    if (!state.models.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No checkpoints found";
      sel.appendChild(opt);
      sel.disabled = true;
    } else {
      if (!state.activeModelId) {
        const placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = "Select a checkpoint…";
        sel.appendChild(placeholder);
      }
      for (const model of state.models) {
        const opt = document.createElement("option");
        opt.value = model.id;
        opt.textContent = `${model.label} · ${fmtParams(model.params)} · ${model.size_mb} MB`;
        sel.appendChild(opt);
      }
      sel.value = state.activeModelId || "";
      sel.disabled = state.loadingModel;
    }
    $("no-model-hint").hidden = state.models.length > 0;
  }

  function renderModelMeta() {
    const box = $("model-meta");
    box.innerHTML = "";
    const active = state.activeModel;
    const selectedId = $("model-select").value;
    const entry = active
      ? state.models.find((m) => m.id === active.id) || null
      : state.models.find((m) => m.id === selectedId) || null;
    const cfg = active ? active.config : entry ? entry.config : null;
    if (!cfg) return;
    const params = active ? active.params : entry.params;
    const summary = (active && active.summary) || (entry && entry.summary) || {};
    const rows = [
      ["Parameters", `${fmtInt.format(params)} (${fmtParams(params)})`],
      ["Layers", String(cfg.n_layers)],
      ["d_model", String(cfg.d_model)],
      ["Heads Q / KV", `${cfg.n_heads} / ${cfg.n_kv_heads ?? cfg.n_heads}`],
      ["d_ff", String(cfg.d_ff ?? "auto")],
      ["Context", `${cfg.max_seq_len} tokens`],
      ["Vocab", fmtInt.format(cfg.vocab_size)],
      ["File size", `${entry ? entry.size_mb : active.size_mb ?? "?"} MB`],
    ];
    if (summary.final_step != null) {
      rows.push(["Trained steps", fmtInt.format(summary.final_step)]);
    }
    if (summary.best_val_loss != null) {
      rows.push(["Best val loss", Number(summary.best_val_loss).toFixed(4)]);
    }
    if (summary.tokens_seen != null) {
      rows.push(["Tokens seen", fmtInt.format(summary.tokens_seen)]);
    }
    if (active && active.device) {
      rows.push(["Device", String(active.device)]);
    }
    for (const [label, value] of rows) {
      const item = document.createElement("div");
      item.className = "meta-item";
      const lab = document.createElement("span");
      lab.className = "meta-label";
      lab.textContent = label;
      const val = document.createElement("span");
      val.className = "meta-value";
      val.textContent = value;
      item.appendChild(lab);
      item.appendChild(val);
      box.appendChild(item);
    }
    const idItem = document.createElement("div");
    idItem.className = "meta-item wide";
    const idLab = document.createElement("span");
    idLab.className = "meta-label";
    idLab.textContent = "Checkpoint id";
    const idVal = document.createElement("span");
    idVal.className = "meta-value";
    idVal.textContent = active ? active.id : entry.id;
    idItem.appendChild(idLab);
    idItem.appendChild(idVal);
    box.appendChild(idItem);
  }

  async function loadModel(modelId) {
    if (!modelId) return;
    hideGenError();
    state.loadingModel = true;
    updateControls();
    if (state.models.length) $("model-select").disabled = true;
    try {
      const res = await api("/api/studio/models/load", {
        method: "POST",
        body: JSON.stringify({ model_id: modelId }),
      });
      state.activeModelId = res.active_model_id || null;
      state.activeModel = res.active_model || null;
      if (Array.isArray(res.models)) state.models = res.models;
      renderModelSelect();
      renderModelMeta();
      await refreshTokenCount();
    } catch (err) {
      showGenError(err.message);
      renderModelSelect();
    } finally {
      state.loadingModel = false;
      updateControls();
    }
  }

  async function selectAndLoadModel(modelId) {
    if (!state.models.some((m) => m.id === modelId)) await refreshRegistry();
    if (state.models.some((m) => m.id === modelId)) $("model-select").value = modelId;
    await loadModel(modelId);
  }

  // ------------------------------------------------------------------ token counting / prompt
  function updatePromptCount() {
    const prompt = $("prompt").value;
    let label = `${prompt.length} chars`;
    if (typeof state.tokens === "number") {
      label += ` · ${fmtInt.format(state.tokens)} tokens`;
      const maxNew = Number($("max-new-tokens").value);
      if (state.maxSeq && Number.isFinite(maxNew) && state.tokens + maxNew > state.maxSeq) {
        label += ` · exceeds context (${state.maxSeq})`;
      }
    }
    $("prompt-count").textContent = label;
  }

  async function refreshTokenCount() {
    clearTimeout(state.tokenizeTimer);
    state.tokenizeTimer = setTimeout(doTokenize, 180);
  }

  async function doTokenize() {
    const seq = ++state.tokenizeSeq;
    try {
      const res = await api("/api/studio/tokenize", {
        method: "POST",
        body: JSON.stringify({ prompt: $("prompt").value }),
      });
      if (seq !== state.tokenizeSeq) return;
      state.tokens = res.tokens;
      state.maxSeq = res.max_seq_len;
    } catch {
      if (seq !== state.tokenizeSeq) return;
      state.tokens = null;
      state.maxSeq = null;
    }
    updatePromptCount();
  }

  // ------------------------------------------------------------------ generation settings
  function syncTemperature() {
    $("temperature-out").textContent = Number($("temperature").value).toFixed(2);
  }

  function setGenPreset(name) {
    if (name === "greedy") {
      $("temperature").value = "0";
      $("top-k").value = "";
      $("top-p").value = "";
    } else if (name === "creative") {
      $("temperature").value = "1.1";
      $("top-k").value = "80";
      $("top-p").value = "0.95";
    } else {
      $("temperature").value = "0.8";
      $("top-k").value = "40";
      $("top-p").value = "0.95";
    }
    syncTemperature();
    updatePromptCount();
  }

  function resetGeneration() {
    $("max-new-tokens").value = "96";
    $("gen-seed").value = "";
    $("stop-sequences").value = "";
    $("stream-toggle").checked = true;
    setGenPreset("balanced");
  }

  function buildGenPayload() {
    const stop = $("stop-sequences")
      .value.split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const topK = intOrRaw("top-k");
    const topP = floatOrRaw("top-p");
    const seed = intOrRaw("gen-seed");
    const maxNew = intOrRaw("max-new-tokens");
    return {
      prompt: $("prompt").value,
      max_new_tokens: maxNew,
      temperature: Number($("temperature").value),
      top_k: topK,
      top_p: topP,
      seed: seed,
      stop: stop.length ? stop : null,
      stream: $("stream-toggle").checked,
    };
  }

  function showGenError(message) {
    const el = $("gen-error");
    el.textContent = message;
    el.hidden = false;
  }

  function hideGenError() {
    $("gen-error").hidden = true;
  }

  function setAnswerEmpty(message) {
    const textEl = $("answer-text");
    textEl.hidden = true;
    textEl.textContent = "";
    textEl.classList.remove("streaming");
    const placeholder = $("answer-placeholder");
    placeholder.hidden = !message;
    if (message) placeholder.textContent = message;
    $("answer-meta").hidden = true;
    $("answer-meta").innerHTML = "";
    $("answer-model-badge").hidden = true;
    $("copy-answer").hidden = true;
  }

  function startAnswer(modelLabel) {
    $("answer-placeholder").hidden = true;
    const textEl = $("answer-text");
    textEl.textContent = "";
    textEl.hidden = false;
    textEl.classList.add("streaming");
    $("answer-meta").hidden = true;
    $("answer-meta").innerHTML = "";
    const badge = $("answer-model-badge");
    badge.textContent = modelLabel || "model";
    badge.hidden = false;
    $("copy-answer").hidden = true;
  }

  function renderAnswerMeta(info) {
    const el = $("answer-meta");
    el.innerHTML = "";
    const items = [];
    if (info.model_name) items.push(["model", info.model_name]);
    if (info.finish_reason) items.push(["finish", info.finish_reason]);
    if (info.prompt_tokens != null) items.push(["prompt tokens", fmtInt.format(info.prompt_tokens)]);
    if (info.completion_tokens != null) {
      items.push(["completion tokens", fmtInt.format(info.completion_tokens)]);
    }
    if (info.elapsed_ms != null) {
      items.push(["elapsed", `${fmtInt.format(Math.round(info.elapsed_ms))} ms`]);
    }
    if (info.tokens_per_sec != null) items.push(["speed", `${info.tokens_per_sec.toFixed(1)} tok/s`]);
    for (const [key, value] of items) {
      const span = document.createElement("span");
      const strong = document.createElement("strong");
      strong.textContent = value;
      span.appendChild(document.createTextNode(`${key}: `));
      span.appendChild(strong);
      el.appendChild(span);
    }
    el.hidden = items.length === 0;
  }

  function finishAnswer(info) {
    const textEl = $("answer-text");
    textEl.classList.remove("streaming");
    if (info && typeof info.text === "string" && info.text.length > 0) {
      textEl.textContent = info.text;
    } else if (!textEl.textContent) {
      textEl.textContent = "(the model produced an empty response)";
    }
    const meta = Object.assign({}, info || {});
    if (meta.elapsed_ms > 0 && meta.completion_tokens != null) {
      meta.tokens_per_sec = meta.completion_tokens / (meta.elapsed_ms / 1000);
    }
    renderAnswerMeta(meta);
    $("copy-answer").hidden = !textEl.textContent;
  }

  async function streamGenerate(payload, textEl) {
    const res = await fetch("/api/studio/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: state.abortController.signal,
    });
    if (!res.ok) {
      let detail = res.statusText || `HTTP ${res.status}`;
      try {
        const data = await res.json();
        detail = describeDetail(data.detail, detail);
      } catch {
        /* keep status text */
      }
      throw new Error(detail);
    }
    if (!res.body) throw new Error("Streaming is not supported by this browser.");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let doneEvent = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let sep = buffer.indexOf("\n\n");
      while (sep !== -1) {
        const block = buffer.slice(0, sep);
        buffer = buffer.slice(sep + 2);
        for (const line of block.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const raw = line.slice(5).trim();
          if (!raw || raw === "[DONE]") continue;
          let evt;
          try {
            evt = JSON.parse(raw);
          } catch {
            continue;
          }
          if (evt.type === "delta" && evt.text) {
            textEl.textContent += evt.text;
          } else if (evt.type === "done") {
            doneEvent = evt;
          } else if (evt.type === "error") {
            throw new Error(evt.error || "Generation failed");
          }
        }
        sep = buffer.indexOf("\n\n");
      }
    }
    if (doneEvent) finishAnswer(doneEvent);
  }

  async function generate() {
    if (state.generating) return;
    hideGenError();
    const prompt = $("prompt").value;
    if (!prompt.trim()) {
      showGenError("Write a prompt first.");
      return;
    }
    if (!state.activeModelId) {
      showGenError("No model is loaded. Pick a checkpoint or train one in Configure & Train.");
      return;
    }
    const payload = buildGenPayload();
    const active = state.activeModel;
    state.generating = true;
    state.abortController = new AbortController();
    updateControls();
    startAnswer(active ? active.label || active.name : state.activeModelId);
    const textEl = $("answer-text");
    try {
      if (payload.stream) {
        await streamGenerate(payload, textEl);
      } else {
        const res = await api("/api/studio/generate", { method: "POST", body: payload });
        finishAnswer(res);
      }
    } catch (err) {
      const aborted = err && (err.name === "AbortError" || err.code === 20);
      if (aborted) {
        textEl.classList.remove("streaming");
        $("copy-answer").hidden = !textEl.textContent;
        renderAnswerMeta({ model_name: active ? active.name : "", finish_reason: "stopped by user" });
      } else {
        showGenError(err.message || String(err));
        if (!textEl.textContent) {
          setAnswerEmpty("Generation failed. Check the error above.");
        } else {
          textEl.classList.remove("streaming");
          renderAnswerMeta({ model_name: active ? active.name : "", finish_reason: "error" });
        }
      }
    } finally {
      state.generating = false;
      state.abortController = null;
      textEl.classList.remove("streaming");
      $("copy-answer").hidden = !textEl.textContent;
      updateControls();
    }
  }

  async function copyAnswer() {
    const text = $("answer-text").textContent;
    if (!text) return;
    const btn = $("copy-answer");
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = "Copied";
      setTimeout(() => {
        btn.textContent = "Copy";
      }, 1200);
    } catch {
      showGenError("Clipboard is unavailable here. Select the answer text and copy it manually.");
    }
  }

  function updateControls() {
    const hasModel = Boolean(state.activeModelId);
    $("generate-btn").disabled = state.generating || state.loadingModel || !hasModel;
    $("generate-btn").textContent = state.loadingModel
      ? "Loading model…"
      : state.generating
        ? "Generating…"
        : "Generate answer";
    $("stop-gen-btn").hidden = !state.generating;
    $("model-select").disabled = state.loadingModel || !state.models.length;
    updateTrainButton();
  }

  // ------------------------------------------------------------------ training form
  const ARCH_PRESETS = {
    micro: { d_model: 128, n_layers: 4, n_heads: 4, n_kv_heads: 2, d_ff: 512, max_seq_len: 128 },
    balanced: { d_model: 384, n_layers: 6, n_heads: 6, n_kv_heads: 2, d_ff: 1024, max_seq_len: 256 },
    wide: { d_model: 256, n_layers: 4, n_heads: 8, n_kv_heads: 2, d_ff: 768, max_seq_len: 256 },
  };

  function defaultFFN(dModel) {
    const raw = Math.floor((8 * dModel) / 3);
    return Math.ceil(raw / 64) * 64;
  }

  function currentDataset() {
    return state.datasets.find((d) => d.id === $("dataset-select").value) || null;
  }

  function renderDatasets(initial) {
    const sel = $("dataset-select");
    const previous = initial ? "" : sel.value;
    sel.innerHTML = "";
    if (!state.datasets.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No dataset found";
      sel.appendChild(opt);
      sel.disabled = true;
      $("no-dataset-hint").hidden = false;
      $("dataset-meta").textContent = "";
      $("m-vocab_size").value = "";
      return;
    }
    sel.disabled = false;
    $("no-dataset-hint").hidden = true;
    for (const ds of state.datasets) {
      const opt = document.createElement("option");
      opt.value = ds.id;
      opt.textContent = `${ds.label} · vocab ${ds.vocab_size} · ${fmtParams(ds.train_tokens)} tokens`;
      sel.appendChild(opt);
    }
    const keep = state.datasets.some((d) => d.id === previous) ? previous : state.datasets[0].id;
    sel.value = keep;
    syncDatasetMeta();
  }

  function syncDatasetMeta() {
    const ds = currentDataset();
    if (!ds) return;
    $("m-vocab_size").value = ds.vocab_size;
    $("dataset-meta").textContent = `${fmtInt.format(ds.vocab_size)} vocab · ${fmtParams(
      ds.train_tokens,
    )} train / ${fmtParams(ds.val_tokens)} val tokens`;
  }

  function applyArchPreset(name, silent = false) {
    const preset = ARCH_PRESETS[name];
    if (!preset) return;
    $("m-d_model").value = preset.d_model;
    $("m-n_layers").value = preset.n_layers;
    $("m-n_heads").value = preset.n_heads;
    $("m-n_kv_heads").value = preset.n_kv_heads;
    $("m-d_ff").value = preset.d_ff;
    $("m-max_seq_len").value = preset.max_seq_len;
    const currentSeq = Number($("t-seq_len").value);
    if (Number.isFinite(currentSeq) && currentSeq > preset.max_seq_len) {
      $("t-seq_len").value = preset.max_seq_len;
    }
    if (!silent) scheduleValidate();
  }

  function copyActiveArch() {
    const cfg = state.activeModel && state.activeModel.config;
    if (!cfg) {
      showGenError("Load a model in Playground first, then copy its architecture.");
      return;
    }
    for (const key of ["d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "max_seq_len", "dropout"]) {
      const el = $(`m-${key}`);
      if (el) el.value = cfg[key] != null ? cfg[key] : "";
    }
    $("m-tie_embeddings").checked = Boolean(cfg.tie_embeddings);
    scheduleValidate();
  }

  function initTrainForm() {
    if (state.formInitialized) return;
    state.formInitialized = true;
    applyArchPreset("micro", true);
    scheduleValidate(0);
  }

  function updateDerived() {
    const d = Number($("m-d_model").value);
    const layers = Number($("m-n_layers").value);
    const heads = Number($("m-n_heads").value);
    const kvRaw = $("m-n_kv_heads").value.trim();
    const kv = kvRaw === "" ? heads : Number(kvRaw);
    const ffRaw = $("m-d_ff").value.trim();
    const ff = ffRaw === "" ? (Number.isFinite(d) ? defaultFFN(d) : NaN) : Number(ffRaw);
    const vocab = Number($("m-vocab_size").value);
    const tie = $("m-tie_embeddings").checked;
    const est = $("est-params");
    const intsOk = [layers, heads, kv].every((v) => Number.isFinite(v) && Number.isInteger(v) && v > 0);
    if ([d, layers, heads, kv, ff, vocab].every(Number.isFinite) && d > 0 && ff > 0 && vocab > 0 && intsOk) {
      const headDim = d / heads;
      const embed = vocab * d;
      const head = tie ? 0 : vocab * d;
      const qkv = d * (heads * headDim) + 2 * d * (kv * headDim);
      const attn = heads * headDim * d;
      const mlp = 3 * d * ff;
      const norms = 2 * d;
      const params = embed + head + layers * (qkv + attn + mlp + norms) + d;
      const headDimText = Number.isInteger(headDim) ? String(headDim) : headDim.toFixed(2);
      est.textContent = `≈ ${fmtParams(params)} params · head_dim ${headDimText}`;
    } else {
      est.textContent = "—";
    }

    const gbs = Number($("t-global_batch_size").value);
    const mbs = Number($("t-micro_batch_size").value);
    const seq = Number($("t-seq_len").value);
    const steps = Number($("t-max_steps").value);
    let derived = "";
    if (
      [gbs, mbs, seq, steps].every(Number.isFinite) &&
      mbs > 0 &&
      gbs >= mbs &&
      gbs % mbs === 0 &&
      seq > 0 &&
      steps > 0
    ) {
      const tokensPerStep = gbs * seq;
      derived = `${fmtInt.format(tokensPerStep)} tokens/step · ${fmtInt.format(
        tokensPerStep * steps,
      )} tokens total · ${gbs / mbs}× grad accumulation`;
    }
    $("train-derived").textContent = derived;
  }

  function buildModelPayload() {
    return {
      vocab_size: intOrRaw("m-vocab_size"),
      d_model: intOrRaw("m-d_model"),
      n_layers: intOrRaw("m-n_layers"),
      n_heads: intOrRaw("m-n_heads"),
      n_kv_heads: intOrRaw("m-n_kv_heads", null),
      d_ff: intOrRaw("m-d_ff", null),
      max_seq_len: intOrRaw("m-max_seq_len"),
      dropout: floatOrRaw("m-dropout", 0),
      tie_embeddings: $("m-tie_embeddings").checked,
    };
  }

  function buildTrainPayload() {
    return {
      name: rawValue("t-name") || "studio",
      dataset_id: $("dataset-select").value,
      device: $("t-device").value,
      model: buildModelPayload(),
      train: {
        seed: intOrRaw("t-seed"),
        max_steps: intOrRaw("t-max_steps"),
        global_batch_size: intOrRaw("t-global_batch_size"),
        micro_batch_size: intOrRaw("t-micro_batch_size"),
        seq_len: intOrRaw("t-seq_len"),
        lr: floatOrRaw("t-lr"),
        min_lr: floatOrRaw("t-min_lr"),
        warmup_steps: intOrRaw("t-warmup_steps"),
        weight_decay: floatOrRaw("t-weight_decay"),
        grad_clip: floatOrRaw("t-grad_clip"),
        precision: $("t-precision").value,
        eval_interval: intOrRaw("t-eval_interval"),
        eval_iters: intOrRaw("t-eval_iters"),
        log_interval: intOrRaw("t-log_interval"),
        save_interval: intOrRaw("t-save_interval"),
      },
    };
  }

  function renderValidation(res) {
    const box = $("validation-box");
    box.classList.remove("is-valid", "is-invalid");
    state.validation = res;
    if (res && res.valid) {
      box.classList.add("is-valid");
      box.textContent = `Valid config · ${fmtInt.format(res.params)} params (${fmtParams(
        res.params,
      )}) · head_dim ${res.head_dim} · ${fmtInt.format(res.tokens_per_step)} tokens/step · ${
        res.grad_accum
      }× grad accumulation · ${fmtParams(res.total_tokens)} tokens total`;
      $("yaml-preview").textContent = res.yaml || "";
    } else {
      box.classList.add("is-invalid");
      box.innerHTML = "";
      const head = document.createElement("div");
      head.textContent = "Configuration has errors — fix these fields:";
      box.appendChild(head);
      const list = document.createElement("ul");
      const errors = (res && res.errors) || [{ loc: "config", msg: "invalid configuration" }];
      for (const err of errors) {
        const li = document.createElement("li");
        const code = document.createElement("code");
        code.textContent = err.loc || "config";
        li.appendChild(code);
        li.appendChild(document.createTextNode(` ${err.msg || "invalid"}`));
        list.appendChild(li);
      }
      box.appendChild(list);
      $("yaml-preview").textContent = "";
    }
    updateTrainButton();
  }

  function scheduleValidate(delay = 320) {
    updateDerived();
    clearTimeout(state.validationTimer);
    state.validationTimer = setTimeout(runValidate, delay);
  }

  async function runValidate() {
    const seq = ++state.validationSeq;
    if (!state.validation) $("validation-box").textContent = "Checking configuration…";
    try {
      const res = await api("/api/studio/validate", {
        method: "POST",
        body: buildTrainPayload(),
      });
      if (seq !== state.validationSeq) return;
      renderValidation(res);
    } catch (err) {
      if (seq !== state.validationSeq) return;
      renderValidation({ valid: false, errors: [{ loc: "server", msg: err.message }] });
    }
  }

  function updateTrainButton() {
    const running = Boolean(state.job && state.job.status === "running");
    const valid = Boolean(state.validation && state.validation.valid);
    const hasDataset = state.datasets.length > 0;
    $("train-btn").disabled = !valid || running || state.startingTrain || !hasDataset;
    $("train-btn").textContent = running ? "Training running…" : "Start training";
    $("stop-train-btn").hidden = !running;
  }

  function showTrainError(message) {
    const el = $("train-error");
    el.textContent = message;
    el.hidden = false;
  }

  function hideTrainError() {
    $("train-error").hidden = true;
  }

  async function startTraining() {
    hideTrainError();
    if (!state.validation || !state.validation.valid) {
      await runValidate();
      if (!state.validation || !state.validation.valid) return;
    }
    state.startingTrain = true;
    updateTrainButton();
    try {
      const res = await api("/api/studio/train", {
        method: "POST",
        body: buildTrainPayload(),
      });
      if (res.job) {
        state.jobId = res.job.id;
        updateJob(res.job);
        startPolling();
      }
    } catch (err) {
      if (err.detail && typeof err.detail === "object" && Array.isArray(err.detail.errors)) {
        renderValidation({ valid: false, errors: err.detail.errors });
      }
      showTrainError(err.message);
    } finally {
      state.startingTrain = false;
      updateTrainButton();
    }
  }

  async function stopTraining() {
    hideTrainError();
    try {
      const res = await api("/api/studio/train/stop", { method: "POST" });
      if (res.job) updateJob(res.job);
    } catch (err) {
      showTrainError(err.message);
    }
  }

  // ------------------------------------------------------------------ training job display
  function startPolling() {
    stopPolling();
    state.pollTimer = setInterval(pollJob, 1200);
    pollJob();
  }

  function stopPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function ensurePollingIfRunning() {
    if (state.job && state.job.status === "running" && !state.pollTimer) startPolling();
  }

  async function pollJob() {
    try {
      const qs = state.jobId ? `?job_id=${encodeURIComponent(state.jobId)}` : "";
      const res = await api(`/api/studio/train/status${qs}`);
      const job = res.job;
      if (!job) return;
      const wasCompleted = Boolean(state.job && state.job.status === "completed");
      updateJob(job);
      if (job.status !== "running") {
        stopPolling();
        if (job.status === "completed" && !wasCompleted) {
          await refreshRegistry();
          renderJobResult(job);
        }
      }
    } catch {
      /* transient network error: retry on the next tick */
    }
  }

  function renderJobResult(job) {
    const box = $("job-result");
    box.innerHTML = "";
    box.className = "job-result";
    if (job.status === "completed") {
      box.hidden = false;
      box.classList.add("is-success");
      const summary = job.summary || {};
      const bits = [`Exported checkpoint: ${job.model_id || "model"}`];
      if (summary.best_val_loss != null) {
        bits.push(`best val loss ${Number(summary.best_val_loss).toFixed(4)}`);
      }
      if (summary.wall_time_seconds != null) {
        bits.push(`${Number(summary.wall_time_seconds).toFixed(1)} s`);
      }
      const text = document.createElement("span");
      text.textContent = bits.join(" · ");
      box.appendChild(text);
      if (job.model_id) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-primary btn-sm";
        btn.textContent = "Load in Playground";
        btn.addEventListener("click", async () => {
          await selectAndLoadModel(job.model_id);
          switchTab("playground");
        });
        box.appendChild(btn);
      }
    } else if (job.status === "failed") {
      box.hidden = false;
      box.classList.add("is-error");
      box.textContent = job.error ? `Training failed: ${job.error}` : "Training failed. Check the log tail.";
    } else if (job.status === "stopped") {
      box.hidden = false;
      box.classList.add("is-stopped");
      box.textContent = `Training was stopped. Partial files remain in ${job.output_dir || "runs/studio"}.`;
    } else {
      box.hidden = true;
    }
  }

  function updateJob(job) {
    state.job = job || null;
    if (job && job.id) state.jobId = job.id;
    const status = job ? job.status : "idle";
    const pill = $("job-status");
    pill.textContent = status;
    pill.className = `status-pill is-${status}`;
    $("job-empty").hidden = Boolean(job);
    $("job-live").hidden = !job;
    if (!job) {
      state.metricsTail = [];
      updateTrainButton();
      return;
    }
    $("job-name").textContent = job.name || "studio";
    $("job-meta").textContent = job.output_dir || "";
    const metric = job.latest_metric || null;
    const summary = job.summary || null;
    const stepValue =
      metric && metric.step != null
        ? Number(metric.step)
        : summary && summary.final_step != null
          ? Number(summary.final_step)
          : null;
    const maxSteps = Number(job.max_steps) || 0;
    $("job-progress").style.width =
      stepValue != null && maxSteps > 0
        ? `${Math.min(100, Math.max(0, (stepValue / maxSteps) * 100))}%`
        : "0%";
    $("job-step").textContent = stepValue != null ? `${stepValue} / ${maxSteps || "?"}` : "—";
    const loss = metric && metric["train/loss"] != null ? Number(metric["train/loss"]) : null;
    $("job-loss").textContent =
      loss != null && Number.isFinite(loss)
        ? loss.toFixed(4)
        : summary && summary.best_val_loss != null
          ? `best ${Number(summary.best_val_loss).toFixed(4)}`
          : "—";
    $("job-lr").textContent =
      metric && metric["train/lr"] != null ? Number(metric["train/lr"]).toExponential(2) : "—";
    $("job-tps").textContent =
      metric && metric["perf/tokens_per_sec"] != null
        ? fmtInt.format(Math.round(Number(metric["perf/tokens_per_sec"])))
        : "—";
    $("job-step-ms").textContent =
      metric && metric["perf/step_time_ms"] != null
        ? `${Number(metric["perf/step_time_ms"]).toFixed(1)} ms`
        : "—";
    $("job-elapsed").textContent =
      job.elapsed_seconds != null ? `${Number(job.elapsed_seconds).toFixed(1)} s` : "—";

    const logEl = $("job-log");
    const lines = job.log_tail || [];
    const stick = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 32;
    logEl.textContent = lines.join("\n");
    if (stick || status !== "running") logEl.scrollTop = logEl.scrollHeight;

    state.metricsTail = job.metrics_tail || [];
    drawLossChart(state.metricsTail);
    renderJobResult(job);
    updateTrainButton();
  }

  function drawLossChart(metrics) {
    const canvas = $("loss-chart");
    if (!canvas) return;
    const points = [];
    for (const row of metrics || []) {
      const step = Number(row.step);
      const loss = Number(row["train/loss"]);
      if (Number.isFinite(step) && Number.isFinite(loss)) points.push({ step, loss });
    }
    const dpr = window.devicePixelRatio || 1;
    const cssWidth = Math.max(240, canvas.clientWidth || 420);
    const cssHeight = 120;
    if (canvas.width !== Math.round(cssWidth * dpr) || canvas.height !== Math.round(cssHeight * dpr)) {
      canvas.width = Math.round(cssWidth * dpr);
      canvas.height = Math.round(cssHeight * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);
    const padL = 42;
    const padR = 12;
    const padT = 14;
    const padB = 18;
    const plotW = cssWidth - padL - padR;
    const plotH = cssHeight - padT - padB;

    ctx.font = '10px ui-monospace, Consolas, monospace';
    ctx.fillStyle = "#5f6c80";
    ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 2; i += 1) {
      const y = padT + (plotH * i) / 2;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
    }
    if (!points.length) {
      ctx.fillStyle = "#5f6c80";
      ctx.fillText("waiting for first log point…", padL + 6, padT + plotH / 2 + 4);
      return;
    }
    let minLoss = Math.min(...points.map((p) => p.loss));
    let maxLoss = Math.max(...points.map((p) => p.loss));
    if (maxLoss - minLoss < 1e-6) {
      maxLoss += 0.5;
      minLoss -= 0.5;
    }
    const maxStep = Math.max(...points.map((p) => p.step), 1);
    const minStep = Math.min(...points.map((p) => p.step), 0);
    const spanStep = Math.max(maxStep - minStep, 1);
    const xFor = (step) => padL + ((step - minStep) / spanStep) * plotW;
    const yFor = (loss) => padT + (1 - (loss - minLoss) / (maxLoss - minLoss)) * plotH;

    ctx.fillStyle = "#66748a";
    ctx.fillText(maxLoss.toFixed(2), 4, padT + 4);
    ctx.fillText(minLoss.toFixed(2), 4, padT + plotH + 3);
    ctx.fillText(`step ${Math.round(minStep)}`, padL, cssHeight - 4);
    ctx.textAlign = "right";
    ctx.fillText(`step ${Math.round(maxStep)}`, padL + plotW, cssHeight - 4);
    ctx.textAlign = "left";

    if (points.length > 1) {
      const gradient = ctx.createLinearGradient(0, padT, 0, padT + plotH);
      gradient.addColorStop(0, "rgba(255, 138, 61, 0.28)");
      gradient.addColorStop(1, "rgba(255, 138, 61, 0)");
      ctx.beginPath();
      points.forEach((p, idx) => {
        const x = xFor(p.step);
        const y = yFor(p.loss);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      const lastX = xFor(points[points.length - 1].step);
      const baseY = padT + plotH;
      const firstX = xFor(points[0].step);
      ctx.lineTo(lastX, baseY);
      ctx.lineTo(firstX, baseY);
      ctx.closePath();
      ctx.fillStyle = gradient;
      ctx.fill();

      ctx.beginPath();
      points.forEach((p, idx) => {
        const x = xFor(p.step);
        const y = yFor(p.loss);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = "#ff8a3d";
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.stroke();
    }
    const last = points[points.length - 1];
    ctx.beginPath();
    ctx.arc(xFor(last.step), yFor(last.loss), 3, 0, Math.PI * 2);
    ctx.fillStyle = "#ffb669";
    ctx.fill();
  }

  // ------------------------------------------------------------------ benchmarks
  async function loadBenchmarks(force = false) {
    if (state.benchmarks && !force) return;
    try {
      const data = await api("/api/studio/benchmarks");
      state.benchmarks = data;
      renderBenchmarks(data);
    } catch (err) {
      const body = $("bench-forgelm-body");
      body.innerHTML = "";
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 8;
      td.textContent = `Could not load benchmarks: ${err.message}`;
      tr.appendChild(td);
      body.appendChild(tr);
    }
  }

  function benchCell(text, cls) {
    const td = document.createElement("td");
    if (cls) td.className = cls;
    td.textContent = text == null ? "—" : String(text);
    return td;
  }

  function benchCase(text) {
    const td = document.createElement("td");
    const strong = document.createElement("strong");
    strong.textContent = text == null ? "—" : String(text);
    td.appendChild(strong);
    return td;
  }

  function benchStatus(status) {
    const td = document.createElement("td");
    const span = document.createElement("span");
    const ok = status === "ok";
    span.className = `row-pill ${ok ? "ok" : "bad"}`;
    span.textContent = status || "unknown";
    td.appendChild(span);
    return td;
  }

  function layoutText(row) {
    const parts = [`w${row.world ?? "?"}`, `tp${row.tp ?? "?"}`, `pp${row.pp ?? "?"}`, `dp${row.dp ?? "?"}`];
    let text = parts.join(" · ");
    if (row.backend) text += ` · ${row.backend}`;
    if (row.schedule && row.schedule !== "none") text += ` / ${row.schedule}`;
    return text;
  }

  function rate(v) {
    return typeof v === "number" && Number.isFinite(v) ? fmtInt.format(Math.round(v)) : "—";
  }

  function addEnvChip(text) {
    const span = document.createElement("span");
    span.className = "env-chip small";
    span.textContent = text;
    $("bench-env").appendChild(span);
  }

  function renderBenchmarks(data) {
    const env = data.environment || {};
    const chips = $("bench-env");
    chips.innerHTML = "";
    for (const gpu of env.gpus || []) {
      const cap = gpu.capability != null ? ` · sm_${String(gpu.capability).replace(".", "")}` : "";
      addEnvChip(`${gpu.name} ${gpu.total_mem_gb} GB${cap}`);
    }
    if (env.torch) addEnvChip(`torch ${env.torch}`);
    if (env.cuda) addEnvChip(`CUDA ${env.cuda}`);
    if (env.python) addEnvChip(`Python ${env.python}`);
    if (env.params) addEnvChip(`${fmtParams(env.params)} params`);
    if (env.steps) addEnvChip(`${env.steps} steps`);

    const forgeBody = $("bench-forgelm-body");
    forgeBody.innerHTML = "";
    for (const row of data.forgelm || []) {
      const tr = document.createElement("tr");
      tr.appendChild(benchCase(row.case));
      tr.appendChild(benchCell(layoutText(row)));
      tr.appendChild(benchCell(fmtMaybe(row.step_ms_median, 2), "num"));
      tr.appendChild(benchCell(rate(row.tokens_per_sec), "num"));
      tr.appendChild(benchCell(fmtMaybe(row.scaling, 2, "×"), "num"));
      tr.appendChild(benchCell(fmtMaybe(row.peak_mem_gb, 3), "num"));
      const loss =
        typeof row.loss_first === "number" && typeof row.loss_last === "number"
          ? `${row.loss_first.toFixed(4)} → ${row.loss_last.toFixed(4)}`
          : "—";
      tr.appendChild(benchCell(loss, "num"));
      tr.appendChild(benchStatus(row.status));
      forgeBody.appendChild(tr);
    }
    if (!forgeBody.children.length) {
      const tr = document.createElement("tr");
      const td = benchCell("No ForgeLM benchmark results found in benchmarks/results/.");
      td.colSpan = 8;
      tr.appendChild(td);
      forgeBody.appendChild(tr);
    }

    const compareBody = $("bench-compare-body");
    compareBody.innerHTML = "";
    for (const row of data.comparison || []) {
      const tr = document.createElement("tr");
      tr.appendChild(benchCase(row.case));
      tr.appendChild(benchCell(fmtMaybe(row.forgelm_ms, 2), "num"));
      tr.appendChild(benchCell(fmtMaybe(row.mc_ms, 2), "num"));
      tr.appendChild(benchCell(fmtMaybe(row.mc_vs_forgelm, 2, "×"), "num"));
      tr.appendChild(benchCell(fmtMaybe(row.forgelm_scaling, 2, "×"), "num"));
      tr.appendChild(benchCell(fmtMaybe(row.mc_scaling, 2, "×"), "num"));
      tr.appendChild(
        benchCell(`${fmtMaybe(row.forgelm_peak_gb, 3)} / ${fmtMaybe(row.mc_peak_gb, 3)}`, "num"),
      );
      tr.appendChild(benchCell(`${rate(row.forgelm_tok_s)} / ${rate(row.mc_tok_s)}`, "num"));
      compareBody.appendChild(tr);
    }

    const caveats = $("bench-caveats");
    caveats.innerHTML = "";
    for (const text of data.caveats || []) {
      const li = document.createElement("li");
      li.textContent = text;
      caveats.appendChild(li);
    }
    const pending = $("bench-pending");
    pending.innerHTML = "";
    for (const text of data.pending || []) {
      const li = document.createElement("li");
      li.textContent = text;
      pending.appendChild(li);
    }
  }

  // ------------------------------------------------------------------ event wiring
  function bindEvents() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll("[data-goto]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.goto));
    });

    $("refresh-models").addEventListener("click", async () => {
      const btn = $("refresh-models");
      const old = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Refreshing…";
      await refreshRegistry();
      btn.disabled = false;
      btn.textContent = old;
    });

    $("model-select").addEventListener("change", (event) => {
      loadModel(event.target.value);
    });

    $("temperature").addEventListener("input", () => {
      syncTemperature();
      updatePromptCount();
    });
    $("max-new-tokens").addEventListener("input", () => {
      refreshTokenCount();
      updatePromptCount();
    });
    $("prompt").addEventListener("input", () => {
      updatePromptCount();
      refreshTokenCount();
    });
    $("prompt").addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        generate();
      }
    });
    $("generate-btn").addEventListener("click", generate);
    $("stop-gen-btn").addEventListener("click", () => {
      if (state.abortController) state.abortController.abort();
    });
    $("copy-answer").addEventListener("click", copyAnswer);
    $("reset-gen").addEventListener("click", resetGeneration);
    document.querySelectorAll("[data-gen-preset]").forEach((btn) => {
      btn.addEventListener("click", () => setGenPreset(btn.dataset.genPreset));
    });

    const trainForm = $("tab-train");
    trainForm.addEventListener("input", (event) => {
      const target = event.target;
      if (target && target.id === "dataset-select") return; // handled on change
      if (target && target.closest && target.closest(".yaml-details")) return;
      scheduleValidate();
    });
    trainForm.addEventListener("change", (event) => {
      const target = event.target;
      if (!target) return;
      if (target.id === "dataset-select") syncDatasetMeta();
      scheduleValidate();
    });
    document.querySelectorAll("[data-arch]").forEach((btn) => {
      btn.addEventListener("click", () => applyArchPreset(btn.dataset.arch));
    });
    $("copy-active-arch").addEventListener("click", copyActiveArch);
    $("train-btn").addEventListener("click", startTraining);
    $("stop-train-btn").addEventListener("click", stopTraining);

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => drawLossChart(state.metricsTail), 120);
    });
  }

  // ------------------------------------------------------------------ boot
  function boot() {
    bindEvents();
    syncTemperature();
    updatePromptCount();
    loadState(true);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
