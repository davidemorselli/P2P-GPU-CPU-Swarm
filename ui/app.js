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
    if (hw.has_dedicated_gpu) {
      hwSummary.innerHTML =
        `<strong>Detected GPU:</strong> ${hw.gpu_name} (${hw.gpu_vram_mib} MiB VRAM, ${hw.gpu_backend}) · ` +
        `<strong>Engine:</strong> ${snap.engine_label} · ` +
        `<strong>CPU:</strong> ${hw.cpu_cores} cores (${hw.cpu_idle_pct}% idle) · ` +
        `<strong>Status:</strong> ${snap.accepting_work ? "Accepting swarm work" : "Paused"}`;
    } else {
      hwSummary.innerHTML =
        `<strong>No dedicated GPU detected → Adaptive CPU-Idle Mode</strong><br/>` +
        `Engine: <strong>${snap.engine_label}</strong> · ` +
        `CPU: <strong>${hw.cpu_cores} cores</strong> (currently <strong>${hw.cpu_idle_pct}% idle</strong>) · ` +
        `RAM: <strong>${hw.available_ram_mib} MiB</strong> available / ${hw.total_ram_mib} MiB total · ` +
        `Status: <strong>${snap.accepting_work ? "Accepting idle work" : "Paused / CPU busy"}</strong>`;
    }

    const chatSub = document.getElementById("chat-engine-subtitle");
    if (chatSub) {
      chatSub.textContent = `Active Engine: ${snap.engine_label}`;
    }

    const modelSel = document.getElementById("model-select");
    if (modelSel && modelSel.options.length === 0) {
      const opts = [
        `<option value="__stub__">Stub Pipeline (multi-hop demo)</option>`,
        ...snap.available_models.map(
          (m) => `<option value="${m.model_id}|${m.path}">${m.model_id} (${m.size_mib} MiB · ${m.source})</option>`
        ),
      ];
      modelSel.innerHTML = opts.join("");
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
      syncPeerSel.innerHTML = remotePeers.length
        ? remotePeers
            .map((p) => `<option value="${p.peer_id}">${p.nickname} (L${p.start_layer}..=${p.end_layer})</option>`)
            .join("")
        : `<option value="">No remote peers yet</option>`;
      if (prev && remotePeers.some((p) => p.peer_id === prev)) {
        syncPeerSel.value = prev;
      }
    }

    const addrsEl = document.getElementById("listen-addrs");
    addrsEl.innerHTML = snap.listen_addrs.length
      ? snap.listen_addrs.map((a) => `<div>${a}</div>`).join("")
      : "Starting listener...";

    document.getElementById("peer-count").textContent = snap.peers.length;
    const tbody = document.getElementById("peer-table-body");
    tbody.innerHTML = snap.peers
      .map((p) => {
        const leftPct = (p.start_layer / snap.total_layers) * 100;
        const widthPct = ((p.end_layer - p.start_layer + 1) / snap.total_layers) * 100;
        const devClass = p.device_kind === "GPU" ? "pill device gpu" : "pill device";
        const shortId = p.peer_id ? p.peer_id.slice(-8) : "";
        const isLocal = p.peer_id === snap.local_peer_id;
        return `<tr>
          <td><strong>${p.nickname}</strong>${isLocal ? " (you)" : ""}<div class="muted" style="font-size:11px;font-family:monospace;">…${shortId}</div></td>
          <td><code>${p.model_id}</code></td>
          <td><span class="${devClass}">${p.device_kind}</span></td>
          <td>L${p.start_layer}..=${p.end_layer}</td>
          <td>
            <div class="bar-track">
              <div class="bar-fill" style="left:${leftPct}%;width:${widthPct}%"></div>
            </div>
          </td>
          <td>${p.memory_mib} MiB</td>
          <td>~${p.estimated_tps.toFixed(1)} tok/s</td>
          <td>${p.accepting_work ? "Accepting" : "Busy / Paused"}</td>
        </tr>`;
      })
      .join("");

    const shardsEl = document.getElementById("shards-list");
    shardsEl.innerHTML = snap.shards
      .map((s) => {
        const pct = s.chunks_total ? Math.round((s.chunks_present / s.chunks_total) * 100) : 0;
        return `<div class="shard-tile">
          <strong>Layer ${s.layer_index}</strong>
          <div class="muted">${s.chunks_present}/${s.chunks_total} chunks (${pct}%)</div>
        </div>`;
      })
      .join("");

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
  log.innerHTML =
    `<div class="chat-msg system">` +
    `Chat history cleared. Send a prompt to execute a multi-hop pipeline across active GPU / CPU-idle peers.` +
    `</div>`;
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
    botDiv.innerHTML = `<div class="hop-meta">Model: ${res.model_id} · Route: ${hopSummary} · ${res.total_ms} ms</div>`;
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

refreshSnapshot();
setInterval(refreshSnapshot, 3000);
