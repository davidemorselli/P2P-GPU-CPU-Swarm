const tauriInvoke =
  window.__TAURI__ && window.__TAURI__.core ? window.__TAURI__.core.invoke : null;

async function invokeBackend(cmd, args = {}) {
  if (tauriInvoke) {
    return tauriInvoke(cmd, args);
  }
  return null;
}

// Tab switching
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

let latestBudget = null;
let latestSnap = null;
let chatHistory = [];
let activeElapsedTimer = null;
let activeRevealTimer = null;
const MAX_HISTORY_MESSAGES = 10;

function buildPromptWithHistory(prompt) {
  const recent = chatHistory.slice(-MAX_HISTORY_MESSAGES);
  if (recent.length === 0) return prompt;
  const lines = recent.map((m) =>
    m.role === "user" ? `User: ${m.content}` : `Assistant: ${m.content}`
  );
  lines.push(`User: ${prompt}`);
  lines.push("Assistant:");
  return lines.join("\n");
}

function stopChatTimers() {
  if (activeElapsedTimer) {
    clearInterval(activeElapsedTimer);
    activeElapsedTimer = null;
  }
  if (activeRevealTimer) {
    clearInterval(activeRevealTimer);
    activeRevealTimer = null;
  }
}

function revealTextProgressively(el, text, scrollContainer) {
  if (activeRevealTimer) {
    clearInterval(activeRevealTimer);
    activeRevealTimer = null;
  }
  const tokens = text ? text.match(/\S+\s*|\s+/g) || [text] : [];
  if (tokens.length <= 1) {
    el.textContent = text || "";
    scrollContainer.scrollTop = scrollContainer.scrollHeight;
    return;
  }
  const chunkSize = Math.max(1, Math.ceil(tokens.length / 120));
  let idx = 0;
  el.textContent = "";
  activeRevealTimer = setInterval(() => {
    const nextIdx = Math.min(idx + chunkSize, tokens.length);
    el.textContent += tokens.slice(idx, nextIdx).join("");
    idx = nextIdx;
    scrollContainer.scrollTop = scrollContainer.scrollHeight;
    if (idx >= tokens.length) {
      clearInterval(activeRevealTimer);
      activeRevealTimer = null;
    }
  }, 20);
}

function clearEl(el) {
  while (el.firstChild) {
    el.removeChild(el.firstChild);
  }
}

function appendStrong(parent, text) {
  const strong = document.createElement("strong");
  strong.textContent = text;
  parent.appendChild(strong);
}

function appendText(parent, text) {
  parent.appendChild(document.createTextNode(text));
}

function clampPct(value) {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, value));
}

async function refreshSnapshot() {
  try {
    const snap = await invokeBackend("get_snapshot");
    if (!snap) return;
    latestSnap = snap;

    document.getElementById("local-peer-id").textContent = snap.local_peer_id;
    document.getElementById("model-id").textContent = snap.model_id;
    document.getElementById("layer-range").textContent =
      `Layers ${snap.layer_range[0]}..=${snap.layer_range[1]} / ${snap.total_layers}`;
    document.getElementById("sidebar-cpu-idle").textContent =
      `${snap.hardware.cpu_idle_pct}% idle (${snap.hardware.cpu_cores} cores)`;

    const isPublic = snap.swarm_mode && snap.swarm_mode.mode === "public";
    const pill = document.getElementById("swarm-mode-pill");
    pill.textContent = isPublic ? "Public Swarm" : "Private Swarm";
    pill.classList.toggle("public", isPublic);
    document.getElementById("public-warning").classList.toggle("hidden", !isPublic);

    const devPill = document.getElementById("device-pill");
    devPill.textContent = snap.effective_device;
    devPill.classList.toggle("gpu", snap.effective_device === "GPU");

    const hw = snap.hardware;
    const hwSummary = document.getElementById("hw-summary");
    clearEl(hwSummary);
    if (hw.has_dedicated_gpu) {
      appendStrong(hwSummary, "Detected GPU:");
      appendText(hwSummary, ` ${hw.gpu_name} (${hw.gpu_vram_mib} MiB VRAM, ${hw.gpu_backend}) · `);
      appendStrong(hwSummary, "Engine:");
      appendText(hwSummary, ` ${snap.engine_label} · `);
      appendStrong(hwSummary, "CPU:");
      appendText(hwSummary, ` ${hw.cpu_cores} cores (${hw.cpu_idle_pct}% idle) · `);
      appendStrong(hwSummary, "Status:");
      appendText(hwSummary, ` ${snap.accepting_work ? "Accepting swarm work" : "Paused"}`);
    } else {
      appendStrong(hwSummary, "No dedicated GPU detected → Adaptive CPU-Idle Mode");
      hwSummary.appendChild(document.createElement("br"));
      appendText(hwSummary, "Engine: ");
      appendStrong(hwSummary, String(snap.engine_label));
      appendText(hwSummary, " · CPU: ");
      appendStrong(hwSummary, `${hw.cpu_cores} cores`);
      appendText(hwSummary, " (currently ");
      appendStrong(hwSummary, `${hw.cpu_idle_pct}% idle`);
      appendText(hwSummary, ") · RAM: ");
      appendStrong(hwSummary, `${hw.available_ram_mib} MiB`);
      appendText(hwSummary, ` available / ${hw.total_ram_mib} MiB total · Status: `);
      appendStrong(hwSummary, snap.accepting_work ? "Accepting idle work" : "Paused / CPU busy");
    }

    const chatSub = document.getElementById("chat-engine-subtitle");
    if (chatSub) {
      chatSub.textContent = `Active Engine: ${snap.engine_label}`;
    }

    const modelSel = document.getElementById("model-select");
    if (modelSel && modelSel.options.length === 0) {
      const stubOpt = document.createElement("option");
      stubOpt.value = "__stub__";
      stubOpt.textContent = "Stub Pipeline (multi-hop demo)";
      modelSel.appendChild(stubOpt);
      snap.available_models.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = `${m.model_id}|${m.path}`;
        opt.textContent = `${m.model_id} (${m.size_mib} MiB · ${m.source})`;
        modelSel.appendChild(opt);
      });
      if (snap.active_gguf_path) {
        const matchVal = `${snap.model_id}|${snap.active_gguf_path}`;
        if (Array.from(modelSel.options).some((o) => o.value === matchVal)) {
          modelSel.value = matchVal;
        }
      }
    }

    const syncPeerSel = document.getElementById("sync-peer-select");
    if (syncPeerSel) {
      const remotePeers = snap.peers.filter((p) => p.peer_id !== snap.local_peer_id);
      const prev = syncPeerSel.value;
      clearEl(syncPeerSel);
      if (remotePeers.length) {
        remotePeers.forEach((p) => {
          const opt = document.createElement("option");
          opt.value = String(p.peer_id || "");
          opt.textContent = `${p.nickname} (L${p.start_layer}..=${p.end_layer})`;
          syncPeerSel.appendChild(opt);
        });
      } else {
        const emptyOpt = document.createElement("option");
        emptyOpt.value = "";
        emptyOpt.textContent = "No remote peers yet";
        syncPeerSel.appendChild(emptyOpt);
      }
      if (prev && remotePeers.some((p) => p.peer_id === prev)) {
        syncPeerSel.value = prev;
      }
    }

    const addrsEl = document.getElementById("listen-addrs");
    clearEl(addrsEl);
    if (snap.listen_addrs.length) {
      snap.listen_addrs.forEach((a) => {
        const div = document.createElement("div");
        div.textContent = String(a);
        addrsEl.appendChild(div);
      });
    } else {
      addrsEl.textContent = "Starting listener...";
    }

    document.getElementById("peer-count").textContent = snap.peers.length;
    const tbody = document.getElementById("peer-table-body");
    clearEl(tbody);
    const totalLayers = Number(snap.total_layers) > 0 ? Number(snap.total_layers) : 1;
    snap.peers.forEach((p) => {
      const leftPct = clampPct((Number(p.start_layer) / totalLayers) * 100);
      const widthPct = clampPct(((Number(p.end_layer) - Number(p.start_layer) + 1) / totalLayers) * 100);
      const devClass = p.device_kind === "GPU" ? "pill device gpu" : "pill device";
      const shortId = p.peer_id ? String(p.peer_id).slice(-8) : "";
      const isLocal = p.peer_id === snap.local_peer_id;

      const tr = document.createElement("tr");

      const tdPeer = document.createElement("td");
      appendStrong(tdPeer, String(p.nickname || ""));
      if (isLocal) {
        appendText(tdPeer, " (you)");
      }
      const idDiv = document.createElement("div");
      idDiv.className = "muted";
      idDiv.style.fontSize = "11px";
      idDiv.style.fontFamily = "monospace";
      idDiv.textContent = `…${shortId}`;
      tdPeer.appendChild(idDiv);
      tr.appendChild(tdPeer);

      const tdModel = document.createElement("td");
      const code = document.createElement("code");
      code.textContent = String(p.model_id || "");
      tdModel.appendChild(code);
      tr.appendChild(tdModel);

      const tdDev = document.createElement("td");
      const devSpan = document.createElement("span");
      devSpan.className = devClass;
      devSpan.textContent = String(p.device_kind || "");
      tdDev.appendChild(devSpan);
      tr.appendChild(tdDev);

      const tdLayers = document.createElement("td");
      tdLayers.textContent = `L${p.start_layer}..=${p.end_layer}`;
      tr.appendChild(tdLayers);

      const tdCov = document.createElement("td");
      const barTrack = document.createElement("div");
      barTrack.className = "bar-track";
      const barFill = document.createElement("div");
      barFill.className = "bar-fill";
      barFill.style.left = `${leftPct}%`;
      barFill.style.width = `${widthPct}%`;
      barTrack.appendChild(barFill);
      tdCov.appendChild(barTrack);
      tr.appendChild(tdCov);

      const tdMem = document.createElement("td");
      tdMem.textContent = `${p.memory_mib} MiB`;
      tr.appendChild(tdMem);

      const tdSpeed = document.createElement("td");
      const estTps = Number.isFinite(Number(p.estimated_tps)) ? Number(p.estimated_tps).toFixed(1) : "0.0";
      tdSpeed.textContent = `~${estTps} tok/s`;
      tr.appendChild(tdSpeed);

      const tdStatus = document.createElement("td");
      tdStatus.textContent = p.accepting_work ? "Accepting" : "Busy / Paused";
      tr.appendChild(tdStatus);

      tbody.appendChild(tr);
    });

    const shardsEl = document.getElementById("shards-list");
    clearEl(shardsEl);
    snap.shards.forEach((s) => {
      const pct = s.chunks_total ? Math.round((s.chunks_present / s.chunks_total) * 100) : 0;
      const tile = document.createElement("div");
      tile.className = "shard-tile";
      const title = document.createElement("strong");
      title.textContent = `Layer ${s.layer_index}`;
      const meta = document.createElement("div");
      meta.className = "muted";
      meta.textContent = `${s.chunks_present}/${s.chunks_total} chunks (${pct}%)`;
      tile.appendChild(title);
      tile.appendChild(meta);
      shardsEl.appendChild(tile);
    });

    if (!latestBudget) {
      latestBudget = snap.compute_budget;
      document.getElementById("sharing-enabled").checked = latestBudget.sharing_enabled;
      document.getElementById("compute-mode").value = latestBudget.compute_mode;
      document.getElementById("mem-slider").value = latestBudget.max_memory_mib;
      document.getElementById("mem-val").textContent = `${latestBudget.max_memory_mib} MiB`;

      const threadSlider = document.getElementById("threads-slider");
      threadSlider.max = String(Math.max(1, hw.cpu_cores));
      threadSlider.value = latestBudget.max_cpu_threads;
      document.getElementById("threads-val").textContent = `${latestBudget.max_cpu_threads} threads`;

      document.getElementById("idle-floor-slider").value = latestBudget.min_cpu_idle_pct;
      document.getElementById("idle-floor-val").textContent = `${latestBudget.min_cpu_idle_pct}%`;
    }
  } catch (err) {
    console.error("Failed to refresh snapshot:", err);
  }
}

document.getElementById("dial-btn").addEventListener("click", async () => {
  const input = document.getElementById("dial-input");
  const status = document.getElementById("dial-status");
  const addr = input.value.trim();
  if (!addr) return;
  if (status) status.textContent = "Dialing...";
  try {
    await invokeBackend("dial_peer", { addr });
    input.value = "";
    if (status) status.textContent = "Dial sent — discovering via DHT...";
    setTimeout(refreshSnapshot, 1000);
    setTimeout(refreshSnapshot, 3000);
  } catch (err) {
    if (status) status.textContent = `Error: ${err}`;
    else alert(`Failed to dial peer: ${err}`);
  }
});

document.getElementById("mem-slider").addEventListener("input", (e) => {
  document.getElementById("mem-val").textContent = `${e.target.value} MiB`;
});

document.getElementById("threads-slider").addEventListener("input", (e) => {
  document.getElementById("threads-val").textContent = `${e.target.value} threads`;
});

document.getElementById("idle-floor-slider").addEventListener("input", (e) => {
  document.getElementById("idle-floor-val").textContent = `${e.target.value}%`;
});

document.getElementById("save-compute-btn").addEventListener("click", async () => {
  const status = document.getElementById("compute-save-status");
  const budget = {
    compute_mode: document.getElementById("compute-mode").value,
    max_memory_mib: Number(document.getElementById("mem-slider").value),
    max_utilization_pct: (latestBudget && latestBudget.max_utilization_pct) || 50,
    max_cpu_threads: Number(document.getElementById("threads-slider").value),
    min_cpu_idle_pct: Number(document.getElementById("idle-floor-slider").value),
    sharing_enabled: document.getElementById("sharing-enabled").checked,
    backend: (latestBudget && latestBudget.backend) || "CPU-Idle",
  };
  try {
    await invokeBackend("update_compute_budget", { budget });
    latestBudget = budget;
    status.textContent = "Updated & published to DHT!";
    setTimeout(() => (status.textContent = ""), 2500);
    refreshSnapshot();
  } catch (err) {
    status.textContent = `Error: ${err}`;
  }
});

document.getElementById("clear-chat-btn").addEventListener("click", () => {
  stopChatTimers();
  chatHistory = [];
  const log = document.getElementById("chat-log");
  clearEl(log);
  const sysDiv = document.createElement("div");
  sysDiv.className = "chat-msg system";
  sysDiv.textContent =
    "Chat history cleared. Send a prompt to execute a multi-hop pipeline across active GPU / CPU-idle peers.";
  log.appendChild(sysDiv);
});

document.getElementById("chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("chat-input");
  const prompt = input.value.trim();
  if (!prompt) return;
  input.value = "";

  const log = document.getElementById("chat-log");
  const userDiv = document.createElement("div");
  userDiv.className = "chat-msg user";
  userDiv.textContent = prompt;
  log.appendChild(userDiv);

  const thinkingDiv = document.createElement("div");
  thinkingDiv.className = "chat-msg system";
  const activeModel = (latestSnap && latestSnap.model_id) || "swarm";
  thinkingDiv.textContent = `Generating with ${activeModel}... (0.0s)`;
  log.appendChild(thinkingDiv);
  log.scrollTop = log.scrollHeight;

  if (activeElapsedTimer) {
    clearInterval(activeElapsedTimer);
    activeElapsedTimer = null;
  }
  const startedAt = Date.now();
  activeElapsedTimer = setInterval(() => {
    const elapsedSec = ((Date.now() - startedAt) / 1000).toFixed(1);
    thinkingDiv.textContent = `Generating with ${activeModel}... (${elapsedSec}s)`;
  }, 100);

  const promptWithHistory = buildPromptWithHistory(prompt);

  try {
    const res = await invokeBackend("send_chat_prompt", { prompt: promptWithHistory });
    if (activeElapsedTimer) {
      clearInterval(activeElapsedTimer);
      activeElapsedTimer = null;
    }
    thinkingDiv.remove();
    chatHistory.push({ role: "user", content: prompt });
    chatHistory.push({ role: "assistant", content: res.response_text || "" });
    const botDiv = document.createElement("div");
    botDiv.className = "chat-msg assistant";
    const hopSummary = res.hops
      .map((h) => `${h.nickname}[${h.device_kind}](L${h.start_layer}..${h.end_layer})`)
      .join(" → ");
    const hopMeta = document.createElement("div");
    hopMeta.className = "hop-meta";
    hopMeta.textContent = `Model: ${res.model_id} · Route: ${hopSummary} · ${res.total_ms} ms`;
    botDiv.appendChild(hopMeta);
    const body = document.createElement("div");
    botDiv.appendChild(body);
    log.appendChild(botDiv);
    revealTextProgressively(body, res.response_text || "", log);
  } catch (err) {
    if (activeElapsedTimer) {
      clearInterval(activeElapsedTimer);
      activeElapsedTimer = null;
    }
    thinkingDiv.remove();
    const errDiv = document.createElement("div");
    errDiv.className = "chat-msg system";
    errDiv.textContent = `Pipeline error: ${err}`;
    log.appendChild(errDiv);
  }
  log.scrollTop = log.scrollHeight;
});

document.getElementById("switch-swarm-btn").addEventListener("click", async () => {
  const modeVal = document.getElementById("swarm-mode-select").value;
  const keyVal = document.getElementById("swarm-key-input").value.trim() || "local-dev-swarm";
  const status = document.getElementById("swarm-switch-status");
  const mode = modeVal === "public" ? { mode: "public" } : { mode: "private", swarm_key: keyVal };
  try {
    await invokeBackend("switch_swarm_mode", { mode });
    status.textContent = modeVal === "public" ? "Switched to Public Swarm" : `Switched to Private (${keyVal})`;
    setTimeout(() => (status.textContent = ""), 3000);
    refreshSnapshot();
  } catch (err) {
    status.textContent = `Error: ${err}`;
  }
});

async function applySelectedModel() {
  const val = document.getElementById("model-select").value;
  const sub = document.getElementById("chat-engine-subtitle");
  try {
    if (val === "__stub__") {
      await invokeBackend("select_model", { modelId: "demo-llama-3-8b-q4", ggufPath: null });
    } else {
      const sep = val.indexOf("|");
      const modelId = val.slice(0, sep);
      const ggufPath = val.slice(sep + 1);
      await invokeBackend("select_model", { modelId, ggufPath });
    }
    if (sub) sub.textContent = "Model updated!";
    await refreshSnapshot();
  } catch (err) {
    alert(`Failed to switch model: ${err}`);
  }
}

document.getElementById("apply-model-btn").addEventListener("click", applySelectedModel);
document.getElementById("model-select").addEventListener("change", applySelectedModel);

document.getElementById("sync-shard-btn").addEventListener("click", async () => {
  const peerId = document.getElementById("sync-peer-select").value;
  const layerIndex = Number(document.getElementById("sync-layer-input").value);
  const status = document.getElementById("shard-sync-status");
  if (!peerId) {
    status.textContent = "Connect a remote peer first to pull shards.";
    return;
  }
  status.textContent = `Pulling Layer ${layerIndex} chunks via libp2p (BLAKE3)...`;
  try {
    const modelId = (latestSnap && latestSnap.model_id) || "demo-llama-3-8b-q4";
    const report = await invokeBackend("sync_layer_from_peer", { peerId, modelId, layerIndex });
    status.textContent = `Verified ${report.chunks_verified} BLAKE3 chunks (${report.total_bytes} bytes) for Layer ${report.layer_index}!`;
    refreshSnapshot();
  } catch (err) {
    status.textContent = `Shard sync failed: ${err}`;
  }
});

async function syncAutostartStatus() {
  const checkbox = document.getElementById("autostart-enabled");
  const status = document.getElementById("autostart-status");
  if (!checkbox) return;
  try {
    const installed = await invokeBackend("get_autostart_status");
    checkbox.checked = Boolean(installed);
    if (status && installed) {
      status.textContent = "Background auto-start is enabled.";
    }
  } catch (err) {
    if (status) {
      status.textContent = `Could not check auto-start status: ${err}`;
    }
  }
}

const autostartCheckbox = document.getElementById("autostart-enabled");
if (autostartCheckbox) {
  autostartCheckbox.addEventListener("change", async (e) => {
    const enabled = Boolean(e.target.checked);
    const status = document.getElementById("autostart-status");
    if (status) status.textContent = enabled ? "Enabling auto-start..." : "Disabling auto-start...";
    try {
      const msg = await invokeBackend("set_autostart_enabled", { enabled });
      if (status) {
        status.textContent = msg || (enabled ? "Auto-start enabled." : "Auto-start disabled.");
      }
    } catch (err) {
      e.target.checked = !enabled;
      if (status) {
        status.textContent = `Error: ${err}`;
      }
    }
  });
}

syncAutostartStatus();
refreshSnapshot();
setInterval(refreshSnapshot, 3000);
