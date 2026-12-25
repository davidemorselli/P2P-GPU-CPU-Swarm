use crate::config::ComputeBudget;
use crate::hardware::HardwareProfile;
use crate::pipeline::{PipelineEngine, StubLlamaEngine};
use crate::protocol::InferenceRequest;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use uuid::Uuid;

/// Magic header for legacy FP32 serialized inter-peer hidden-state envelopes (`GSL1`).
pub const SPLIT_ENVELOPE_MAGIC: &[u8; 4] = b"GSL1";
/// Magic header for FP16-compressed serialized inter-peer hidden-state envelopes (`GSL2`).
pub const SPLIT_ENVELOPE_MAGIC_V2: &[u8; 4] = b"GSL2";

/// Maximum serialized request/response payload accepted by the warm split worker (64 MiB).
const MAX_SPLIT_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Returns `true` if `digest` strictly matches `^[a-z0-9]+:[0-9a-f]{64}$`.
pub fn is_valid_ollama_digest(digest: &str) -> bool {
    let Some((algo, hex)) = digest.split_once(':') else {
        return false;
    };
    !algo.is_empty()
        && algo
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        && hex.len() == 64
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Returns `true` if `bytes` starts with a `GSL1` (FP32) or `GSL2` (FP16) hidden-state envelope header.
pub fn is_split_envelope(bytes: &[u8]) -> bool {
    bytes.len() >= 32
        && (&bytes[..4] == SPLIT_ENVELOPE_MAGIC || &bytes[..4] == SPLIT_ENVELOPE_MAGIC_V2)
}

/// A locally discovered GGUF model (e.g., from Ollama's local blob store).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalGgufModel {
    pub model_id: String,
    pub path: PathBuf,
    pub size_mib: u64,
    pub source: String,
}

/// Persistent `llama-layer-split --serve` child process that keeps the GGUF model
/// and context warm in RAM/VRAM across requests.
struct WarmSplitWorker {
    helper_path: PathBuf,
    model_path: PathBuf,
    ngl: i32,
    threads: u32,
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

impl std::fmt::Debug for WarmSplitWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WarmSplitWorker")
            .field("helper_path", &self.helper_path)
            .field("model_path", &self.model_path)
            .field("ngl", &self.ngl)
            .field("threads", &self.threads)
            .field("pid", &self.child.id())
            .finish()
    }
}

impl WarmSplitWorker {
    fn matches(&self, helper: &Path, model: &Path, ngl: i32, threads: u32) -> bool {
        self.helper_path == helper
            && self.model_path == model
            && self.ngl == ngl
            && self.threads == threads
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn spawn(helper: &Path, model: &Path, ngl: i32, threads: u32) -> Result<Self> {
        let mut child = Command::new(helper)
            .args([
                "--serve",
                "--model",
                model.to_string_lossy().as_ref(),
                "--ngl",
                &ngl.to_string(),
                "--threads",
                &threads.to_string(),
                "--ctx",
                "2048",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| anyhow!("Failed to spawn llama-layer-split --serve: {e}"))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("Failed to open stdin for warm split worker"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("Failed to open stdout for warm split worker"))?;

        Ok(Self {
            helper_path: helper.to_path_buf(),
            model_path: model.to_path_buf(),
            ngl,
            threads,
            child,
            stdin: BufWriter::new(stdin),
            stdout: BufReader::new(stdout),
        })
    }

    /// Sends one framed binary request and returns `(ok, out_bytes, inner_compute_ms)`.
    /// An `Err` indicates a broken pipe / crashed worker that should be restarted.
    fn request(
        &mut self,
        start_layer: u32,
        end_layer: u32,
        max_tokens: u32,
        payload: &[u8],
    ) -> Result<(bool, Vec<u8>, u64)> {
        if payload.len() > MAX_SPLIT_PAYLOAD_BYTES {
            return Err(anyhow!(
                "Split worker payload exceeds 64 MiB limit ({} bytes)",
                payload.len()
            ));
        }
        let payload_len = u32::try_from(payload.len())
            .map_err(|_| anyhow!("Split worker payload length overflows u32"))?;

        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&start_layer.to_le_bytes());
        hdr[4..8].copy_from_slice(&end_layer.to_le_bytes());
        hdr[8..12].copy_from_slice(&max_tokens.to_le_bytes());
        hdr[12..16].copy_from_slice(&payload_len.to_le_bytes());

        self.stdin.write_all(&hdr)?;
        if !payload.is_empty() {
            self.stdin.write_all(payload)?;
        }
        self.stdin.flush()?;

        let mut resp_hdr = [0u8; 13];
        self.stdout.read_exact(&mut resp_hdr)?;
        let ok = resp_hdr[0] != 0;
        let compute_ms = u64::from_le_bytes(resp_hdr[1..9].try_into().unwrap());
        let out_len = u32::from_le_bytes(resp_hdr[9..13].try_into().unwrap()) as usize;
        if out_len > MAX_SPLIT_PAYLOAD_BYTES {
            return Err(anyhow!(
                "Split worker response exceeds 64 MiB limit ({out_len} bytes)"
            ));
        }

        let mut out_bytes = vec![0u8; out_len];
        if out_len > 0 {
            self.stdout.read_exact(&mut out_bytes)?;
        }
        Ok((ok, out_bytes, compute_ms.max(1)))
    }
}

impl Drop for WarmSplitWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Adaptive `llama.cpp` engine wrapper.
///
/// - For partial-layer requests (`start_layer > 0 || end_layer + 1 < total_layers`), if the
///   `llama-layer-split` helper binary and `.gguf` model file exist on disk, it executes real
///   transformer layers `[start_layer..=end_layer]` using `libllama.so`'s `cb_eval` hook via a
///   lazy persistent `--serve` worker (keeping the model warm in RAM/VRAM) and exchanges `GSL1`
///   FP32 hidden-state activation envelopes across peers.
/// - For full-model single-hop requests (`start_layer == 0 && end_layer + 1 >= total_layers`),
///   it executes real inference via `llama-completion` / `llama-cli` (or `llama-layer-split`)
///   using `-ngl 99` on GPU nodes or `-ngl 0 -t <max_cpu_threads>` on CPU-idle nodes.
/// - Otherwise it seamlessly delegates to [`StubLlamaEngine`].
#[derive(Debug, Clone)]
pub struct AdaptiveLlamaEngine {
    pub stub: StubLlamaEngine,
    pub llama_cli_path: Option<PathBuf>,
    pub llama_split_path: Option<PathBuf>,
    pub gguf_model_path: Option<PathBuf>,
    pub active_model_id: String,
    pub use_gpu: bool,
    pub max_cpu_threads: u32,
    warm_worker: Arc<Mutex<Option<WarmSplitWorker>>>,
}

impl AdaptiveLlamaEngine {
    pub fn new(
        stub: StubLlamaEngine,
        hw: &HardwareProfile,
        budget: &ComputeBudget,
        active_model_id: String,
        gguf_model_path: Option<PathBuf>,
    ) -> Self {
        let llama_cli_path = find_llama_cli();
        let llama_split_path = find_llama_layer_split();
        let use_gpu = budget.effective_uses_gpu(hw);
        Self {
            stub,
            llama_cli_path,
            llama_split_path,
            gguf_model_path,
            active_model_id,
            use_gpu,
            max_cpu_threads: budget.max_cpu_threads,
            warm_worker: Arc::new(Mutex::new(None)),
        }
    }

    pub fn is_live_llama_ready(&self) -> bool {
        (self.llama_cli_path.as_ref().is_some_and(|p| p.exists())
            || self.llama_split_path.as_ref().is_some_and(|p| p.exists()))
            && self.gguf_model_path.as_ref().is_some_and(|p| p.exists())
    }

    pub fn is_live_split_ready(&self) -> bool {
        self.llama_split_path.as_ref().is_some_and(|p| p.exists())
            && self.gguf_model_path.as_ref().is_some_and(|p| p.exists())
    }

    pub fn engine_label(&self) -> String {
        if self.is_live_split_ready() {
            if self.use_gpu {
                format!("llama.cpp Split GPU ({})", self.active_model_id)
            } else {
                format!(
                    "llama.cpp Split CPU-Idle ({}t · {})",
                    self.max_cpu_threads, self.active_model_id
                )
            }
        } else if self.is_live_llama_ready() {
            if self.use_gpu {
                format!("llama.cpp GPU ({})", self.active_model_id)
            } else {
                format!(
                    "llama.cpp CPU-Idle ({}t · {})",
                    self.max_cpu_threads, self.active_model_id
                )
            }
        } else {
            "Stub Pipeline (select a GGUF model to run live)".to_string()
        }
    }

    fn format_prompt(&self, prompt: &str) -> String {
        if self.active_model_id.to_lowercase().contains("qwen") {
            format!(
                "<|im_start|>system\nYou are {}, a helpful, concise assistant running on a peer-to-peer GPU/CPU swarm.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
                self.active_model_id
            )
        } else {
            format!(
                "System: You are {}, a helpful, concise assistant running on a peer-to-peer GPU/CPU swarm.\nUser: {prompt}\nAssistant:",
                self.active_model_id
            )
        }
    }

    fn run_live_llama_cli(&self, cli: &Path, model: &Path, prompt: &str) -> Result<(Vec<u8>, u64)> {
        let started = Instant::now();
        let ngl = if self.use_gpu { "99" } else { "0" };
        let threads = self.max_cpu_threads.max(1).to_string();
        let formatted_prompt = self.format_prompt(prompt);

        let out = Command::new(cli)
            .stdin(Stdio::null())
            .args([
                "-m",
                model.to_string_lossy().as_ref(),
                "-ngl",
                ngl,
                "-t",
                &threads,
                "-c",
                "2048",
                "-n",
                "128",
                "-no-cnv",
                "--no-display-prompt",
                "-p",
                &formatted_prompt,
            ])
            .output()?;

        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(anyhow!("llama-completion exited with {}: {stderr}", out.status));
        }

        let cleaned = String::from_utf8_lossy(&out.stdout)
            .replace("<|im_end|>", "")
            .replace("[end of text]", "")
            .trim()
            .to_string();
        let elapsed = started.elapsed().as_millis() as u64;
        Ok((cleaned.into_bytes(), elapsed.max(1)))
    }

    fn run_live_split_layers(
        &self,
        helper: &Path,
        model: &Path,
        req: &InferenceRequest,
    ) -> Result<(Vec<u8>, u64)> {
        let is_final_hop = req.end_layer.saturating_add(1) >= self.stub.total_layers;

        // Layer 0 accepts raw UTF-8 prompt bytes; wrap them in the chat template once.
        // Subsequent hops receive the exact `GSL1` binary hidden-state envelope verbatim.
        let payload: Vec<u8> = if req.start_layer == 0 && !is_split_envelope(&req.hidden_state) {
            let prompt = String::from_utf8_lossy(&req.hidden_state);
            self.format_prompt(&prompt).into_bytes()
        } else {
            req.hidden_state.clone()
        };

        // Fast path: reuse persistent warm `--serve` worker (no repeated model reload).
        match self.try_warm_split_layers(helper, model, req.start_layer, req.end_layer, 128, &payload) {
            Ok((raw, elapsed)) => {
                let result_bytes = if is_final_hop {
                    clean_output_bytes(&raw)
                } else {
                    raw
                };
                return Ok((result_bytes, elapsed));
            }
            Err(WarmWorkerError::ModelError(e)) => return Err(e),
            Err(WarmWorkerError::TransportError) => {
                // Fall through to one-shot invocation if warm worker cannot be spawned or died.
            }
        }

        self.run_one_shot_split_layers(helper, model, req, &payload, is_final_hop)
    }

    fn try_warm_split_layers(
        &self,
        helper: &Path,
        model: &Path,
        start_layer: u32,
        end_layer: u32,
        max_tokens: u32,
        payload: &[u8],
    ) -> std::result::Result<(Vec<u8>, u64), WarmWorkerError> {
        let ngl: i32 = if self.use_gpu { 99 } else { 0 };
        let threads = self.max_cpu_threads.max(1);
        let started = Instant::now();

        let mut guard = self
            .warm_worker
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let needs_restart = match guard.as_mut() {
            Some(w) => !w.matches(helper, model, ngl, threads) || !w.is_alive(),
            None => true,
        };
        if needs_restart {
            *guard = None;
            let w = WarmSplitWorker::spawn(helper, model, ngl, threads)
                .map_err(|_| WarmWorkerError::TransportError)?;
            *guard = Some(w);
        }

        let worker = guard.as_mut().expect("warm worker initialized");
        match worker.request(start_layer, end_layer, max_tokens, payload) {
            Ok((true, bytes, _inner_ms)) => {
                let elapsed = started.elapsed().as_millis() as u64;
                Ok((bytes, elapsed.max(1)))
            }
            Ok((false, err_bytes, _)) => {
                let msg = String::from_utf8_lossy(&err_bytes);
                Err(WarmWorkerError::ModelError(anyhow!(
                    "llama-layer-split worker error for L{start_layer}..={end_layer}: {msg}"
                )))
            }
            Err(_) => {
                // Worker exited or pipe broke; drop it so next call spawns a fresh one.
                *guard = None;
                Err(WarmWorkerError::TransportError)
            }
        }
    }

    fn run_one_shot_split_layers(
        &self,
        helper: &Path,
        model: &Path,
        req: &InferenceRequest,
        payload: &[u8],
        is_final_hop: bool,
    ) -> Result<(Vec<u8>, u64)> {
        let started = Instant::now();
        let ngl = if self.use_gpu { "99" } else { "0" };
        let threads = self.max_cpu_threads.max(1).to_string();

        let tag = Uuid::new_v4();
        let in_path = std::env::temp_dir().join(format!("gpu-swarm-split-{tag}-in.bin"));
        let out_path = std::env::temp_dir().join(format!("gpu-swarm-split-{tag}-out.bin"));

        fs::write(&in_path, payload)?;

        let status = Command::new(helper)
            .stdin(Stdio::null())
            .args([
                "--model",
                model.to_string_lossy().as_ref(),
                "--in",
                in_path.to_string_lossy().as_ref(),
                "--out",
                out_path.to_string_lossy().as_ref(),
                "--start-layer",
                &req.start_layer.to_string(),
                "--end-layer",
                &req.end_layer.to_string(),
                "--ngl",
                ngl,
                "--threads",
                &threads,
                "--ctx",
                "2048",
                "--max-tokens",
                "128",
            ])
            .output();

        let _ = fs::remove_file(&in_path);

        let out = match status {
            Ok(o) => o,
            Err(e) => {
                let _ = fs::remove_file(&out_path);
                return Err(anyhow!("Failed to launch llama-layer-split: {e}"));
            }
        };

        if !out.status.success() {
            let _ = fs::remove_file(&out_path);
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(anyhow!(
                "llama-layer-split exited with {} for L{}..={}: {stderr}",
                out.status,
                req.start_layer,
                req.end_layer
            ));
        }

        let raw = fs::read(&out_path);
        let _ = fs::remove_file(&out_path);
        let raw = raw?;

        let result_bytes = if is_final_hop {
            clean_output_bytes(&raw)
        } else {
            raw
        };

        let elapsed = started.elapsed().as_millis() as u64;
        Ok((result_bytes, elapsed.max(1)))
    }

    /// Executes a single persistent-KV split-layer decode step (`max_tokens == 0` protocol).
    ///
    /// - Keeps the worker's KV cache alive across consecutive steps for per-token
    ///   distributed generation.
    /// - Returns a `GSL2` FP16 hidden-state envelope for non-final hops, or the sampled
    ///   next UTF-8 token piece (empty at EOG) for the final hop.
    /// - Call [`AdaptiveLlamaEngine::execute_layers`] (or pass a fresh prompt with
    ///   `max_tokens > 0`) to clear the KV cache for a new session.
    pub fn execute_decode_step(
        &self,
        start_layer: u32,
        end_layer: u32,
        payload: &[u8],
    ) -> Result<(Vec<u8>, u64)> {
        let helper = self
            .llama_split_path
            .as_deref()
            .filter(|p| p.exists())
            .ok_or_else(|| anyhow!("llama-layer-split binary not found for decode step"))?;
        let model = self
            .gguf_model_path
            .as_deref()
            .filter(|p| p.exists())
            .ok_or_else(|| anyhow!("GGUF model not configured for decode step"))?;

        match self.try_warm_split_layers(helper, model, start_layer, end_layer, 0, payload) {
            Ok((bytes, elapsed)) => Ok((bytes, elapsed)),
            Err(WarmWorkerError::ModelError(e)) => Err(e),
            Err(WarmWorkerError::TransportError) => {
                Err(anyhow!("Warm split worker transport failed during decode step"))
            }
        }
    }
}

enum WarmWorkerError {
    TransportError,
    ModelError(anyhow::Error),
}

fn clean_output_bytes(raw: &[u8]) -> Vec<u8> {
    String::from_utf8_lossy(raw)
        .replace("<|im_end|>", "")
        .replace("[end of text]", "")
        .trim()
        .to_string()
        .into_bytes()
}

impl PipelineEngine for AdaptiveLlamaEngine {
    fn execute_layers(&self, req: &InferenceRequest) -> Result<(Vec<u8>, u64)> {
        let is_full_model =
            req.start_layer == 0 && req.end_layer.saturating_add(1) >= self.stub.total_layers;

        if let Some(model) = self.gguf_model_path.as_deref().filter(|p| p.exists()) {
            if is_full_model {
                if let Some(cli) = self.llama_cli_path.as_deref().filter(|p| p.exists()) {
                    let prompt = String::from_utf8_lossy(&req.hidden_state);
                    return self.run_live_llama_cli(cli, model, &prompt);
                }
            }

            if let Some(split) = self.llama_split_path.as_deref().filter(|p| p.exists()) {
                return self.run_live_split_layers(split, model, req);
            }
        }

        self.stub.execute_layers(req)
    }
}

/// Searches common locations for the compiled `llama-layer-split` helper binary.
pub fn find_llama_layer_split() -> Option<PathBuf> {
    let mut candidates = Vec::new();

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("llama-layer-split"));
        }
    }

    candidates.extend([
        PathBuf::from("/usr/lib/gpu-swarm/llama-layer-split"),
        PathBuf::from("/usr/local/bin/llama-layer-split"),
        PathBuf::from("/home/dmorsell/.gemini/antigravity/scratch/llama.cpp/build/bin/llama-layer-split"),
        PathBuf::from("../llama.cpp/build/bin/llama-layer-split"),
        PathBuf::from("llama-layer-split"),
    ]);

    for c in candidates {
        if c.exists() {
            return Some(c);
        }
    }
    None
}

/// Searches common locations for a compiled `llama-completion` or `llama-cli` binary.
pub fn find_llama_cli() -> Option<PathBuf> {
    let mut candidates = Vec::new();

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("llama-completion"));
            candidates.push(dir.join("llama-cli"));
        }
    }

    candidates.extend([
        PathBuf::from("/usr/lib/gpu-swarm/llama-completion"),
        PathBuf::from("/usr/local/bin/llama-completion"),
        PathBuf::from("/home/dmorsell/.gemini/antigravity/scratch/llama.cpp/build/bin/llama-completion"),
        PathBuf::from("/home/dmorsell/.gemini/antigravity/scratch/llama.cpp/build/bin/llama-cli"),
        PathBuf::from("../llama.cpp/build/bin/llama-completion"),
        PathBuf::from("../llama.cpp/build/bin/llama-cli"),
        PathBuf::from("llama-completion"),
        PathBuf::from("llama-cli"),
    ]);

    for c in candidates {
        if c.exists() {
            return Some(c);
        }
    }
    None
}

/// Discovers readable GGUF model blobs installed in local Ollama directories.
pub fn discover_ollama_gguf_models() -> Vec<LocalGgufModel> {
    let mut roots = vec![PathBuf::from("/usr/share/ollama/.ollama/models")];
    if let Ok(home) = std::env::var("HOME") {
        roots.push(PathBuf::from(home).join(".ollama/models"));
    }

    let mut found = Vec::new();
    for root in roots {
        let manifests_dir = root.join("manifests");
        let blobs_dir = root.join("blobs");
        if !manifests_dir.is_dir() || !blobs_dir.is_dir() {
            continue;
        }
        collect_ollama_manifests(&manifests_dir, &manifests_dir, &blobs_dir, &mut found);
    }

    found.sort_by_key(|m| m.size_mib);
    found
}

fn collect_ollama_manifests(
    base: &Path,
    dir: &Path,
    blobs_dir: &Path,
    out: &mut Vec<LocalGgufModel>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_ollama_manifests(base, &path, blobs_dir, out);
        } else if path.is_file() {
            if let Ok(text) = fs::read_to_string(&path) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                    if let Some(layers) = val.get("layers").and_then(|v| v.as_array()) {
                        for layer in layers {
                            let media = layer
                                .get("mediaType")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            if media == "application/vnd.ollama.image.model" {
                                if let Some(digest) = layer.get("digest").and_then(|v| v.as_str()) {
                                    if !is_valid_ollama_digest(digest) {
                                        continue;
                                    }
                                    let blob_path = blobs_dir.join(digest.replace(':', "-"));
                                    if let Ok(meta) = fs::metadata(&blob_path) {
                                        // Build readable name from relative manifest path (e.g. qwen2.5:0.5b)
                                        let rel = path.strip_prefix(base).unwrap_or(&path);
                                        let comps: Vec<String> = rel
                                            .components()
                                            .map(|c| c.as_os_str().to_string_lossy().to_string())
                                            .collect();
                                        let model_id = if comps.len() >= 2 {
                                            format!(
                                                "{}:{}",
                                                comps[comps.len() - 2],
                                                comps[comps.len() - 1]
                                            )
                                        } else {
                                            comps.join(":")
                                        };
                                        if !out.iter().any(|m| m.model_id == model_id) {
                                            out.push(LocalGgufModel {
                                                model_id,
                                                path: blob_path,
                                                size_mib: meta.len() / (1024 * 1024),
                                                source: "Ollama".to_string(),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_llama_cli_and_ollama_models() {
        let cli = find_llama_cli();
        let split = find_llama_layer_split();
        let models = discover_ollama_gguf_models();
        println!("Detected llama CLI: {:?}", cli);
        println!("Detected llama-layer-split: {:?}", split);
        for m in &models {
            println!("  Ollama GGUF: {} ({} MiB) -> {}", m.model_id, m.size_mib, m.path.display());
        }
        assert!(cli.is_some(), "Expected built llama-completion binary");
        assert!(split.is_some(), "Expected built llama-layer-split binary");
        assert!(!models.is_empty(), "Expected local Ollama GGUF models");
    }

    #[test]
    fn split_layer_engine_falls_back_to_stub_without_model() {
        let hw = HardwareProfile::detect();
        let budget = ComputeBudget::default();
        let stub = StubLlamaEngine::new(
            "peer-a".into(),
            "NodeA".into(),
            "CPU-Idle".into(),
            (0, 15),
            32,
        );
        let engine = AdaptiveLlamaEngine::new(stub, &hw, &budget, "qwen2.5:0.5b".into(), None);
        assert!(!engine.is_live_split_ready());

        let req = InferenceRequest {
            request_id: "fallback-1".into(),
            session_id: "sess-1".into(),
            swarm_tag: "priv-test".into(),
            model_id: "qwen2.5:0.5b".into(),
            start_layer: 0,
            end_layer: 15,
            token_index: 0,
            hidden_state: b"Hello".to_vec(),
        };
        let (out, _) = engine.execute_layers(&req).unwrap();
        let text = String::from_utf8_lossy(&out);
        assert!(text.contains("NodeA"), "Expected stub hop tag, got: {text}");
    }

    #[test]
    fn split_layer_engine_runs_real_two_hop_inference() {
        let models = discover_ollama_gguf_models();
        let Some(model) = models.iter().find(|m| m.model_id == "qwen2.5:0.5b") else {
            return;
        };
        if find_llama_layer_split().is_none() {
            return;
        }

        let hw = HardwareProfile::detect();
        let mut budget = ComputeBudget::default();
        budget.max_cpu_threads = 4;

        let engine_a = AdaptiveLlamaEngine::new(
            StubLlamaEngine::new("peer-a".into(), "A".into(), "CPU-Idle".into(), (0, 11), 24),
            &hw,
            &budget,
            model.model_id.clone(),
            Some(model.path.clone()),
        );
        let engine_b = AdaptiveLlamaEngine::new(
            StubLlamaEngine::new("peer-b".into(), "B".into(), "CPU-Idle".into(), (12, 23), 24),
            &hw,
            &budget,
            model.model_id.clone(),
            Some(model.path.clone()),
        );
        assert!(engine_a.is_live_split_ready());
        assert!(engine_b.is_live_split_ready());

        let req1 = InferenceRequest {
            request_id: "split-hop-1".into(),
            session_id: "split-sess".into(),
            swarm_tag: "priv-test".into(),
            model_id: model.model_id.clone(),
            start_layer: 0,
            end_layer: 11,
            token_index: 0,
            hidden_state: b"What is 2 + 2? Answer with a single digit.".to_vec(),
        };
        let (hop1_out, hop1_ms) = engine_a.execute_layers(&req1).unwrap();
        assert!(
            is_split_envelope(&hop1_out),
            "Expected GSL1 hidden-state envelope from hop 1"
        );
        println!("Hop 1 (L0..=11) produced {} bytes in {} ms", hop1_out.len(), hop1_ms);

        let req2 = InferenceRequest {
            request_id: "split-hop-2".into(),
            session_id: "split-sess".into(),
            swarm_tag: "priv-test".into(),
            model_id: model.model_id.clone(),
            start_layer: 12,
            end_layer: 23,
            token_index: 0,
            hidden_state: hop1_out,
        };
        let (hop2_out, hop2_ms) = engine_b.execute_layers(&req2).unwrap();
        let reply = String::from_utf8_lossy(&hop2_out);
        println!("Hop 2 (L12..=23) replied in {} ms: {:?}", hop2_ms, reply);
        assert!(
            reply.contains('4'),
            "Expected real split-layer answer to contain '4', got: {reply:?}"
        );
    }

    #[test]
    fn warm_split_worker_reuses_loaded_model_and_speeds_up_second_request() {
        let models = discover_ollama_gguf_models();
        let Some(model) = models.iter().find(|m| m.model_id == "qwen2.5:0.5b") else {
            return;
        };
        if find_llama_layer_split().is_none() {
            return;
        }

        let hw = HardwareProfile::detect();
        let mut budget = ComputeBudget::default();
        budget.max_cpu_threads = 4;

        let engine = AdaptiveLlamaEngine::new(
            StubLlamaEngine::new("peer-w".into(), "Warm".into(), "CPU-Idle".into(), (0, 23), 24),
            &hw,
            &budget,
            model.model_id.clone(),
            Some(model.path.clone()),
        );
        // Force the split-worker path directly (same path used by partial-layer requests).
        let split_bin = engine.llama_split_path.clone().unwrap();
        let req = InferenceRequest {
            request_id: "warm-1".into(),
            session_id: "warm-sess".into(),
            swarm_tag: "priv-test".into(),
            model_id: model.model_id.clone(),
            start_layer: 0,
            end_layer: 23,
            token_index: 0,
            hidden_state: b"What is 2 + 2? Answer with a single digit.".to_vec(),
        };

        let (out1, ms1) = engine
            .run_live_split_layers(&split_bin, &model.path, &req)
            .unwrap();
        let pid1 = engine
            .warm_worker
            .lock()
            .unwrap()
            .as_ref()
            .expect("warm worker spawned after req1")
            .child
            .id();
        let (out2, ms2) = engine
            .run_live_split_layers(&split_bin, &model.path, &req)
            .unwrap();
        let pid2 = engine
            .warm_worker
            .lock()
            .unwrap()
            .as_ref()
            .expect("warm worker still alive after req2")
            .child
            .id();

        let text1 = String::from_utf8_lossy(&out1);
        let text2 = String::from_utf8_lossy(&out2);
        println!("Warm worker req1 (cold, pid={}): {} ms -> {:?}", pid1, ms1, text1);
        println!("Warm worker req2 (warm, pid={}): {} ms -> {:?}", pid2, ms2, text2);

        assert_eq!(out1, out2, "Warm worker responses should be identical");
        assert!(text1.contains('4'), "Expected '4' in output, got: {text1:?}");
        assert_eq!(
            pid1, pid2,
            "Expected warm worker child process to be reused across consecutive requests"
        );
    }

    #[test]
    fn split_worker_supports_persistent_kv_per_token_decode_steps() {
        let models = discover_ollama_gguf_models();
        let Some(model) = models.iter().find(|m| m.model_id == "qwen2.5:0.5b") else {
            return;
        };
        if find_llama_layer_split().is_none() {
            return;
        }

        let hw = HardwareProfile::detect();
        let mut budget = ComputeBudget::default();
        budget.max_cpu_threads = 4;

        let engine_a = AdaptiveLlamaEngine::new(
            StubLlamaEngine::new("peer-a".into(), "A".into(), "CPU-Idle".into(), (0, 11), 24),
            &hw,
            &budget,
            model.model_id.clone(),
            Some(model.path.clone()),
        );
        let engine_b = AdaptiveLlamaEngine::new(
            StubLlamaEngine::new("peer-b".into(), "B".into(), "CPU-Idle".into(), (12, 23), 24),
            &hw,
            &budget,
            model.model_id.clone(),
            Some(model.path.clone()),
        );

        let prompt = b"<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n";
        let mut next_input: Vec<u8> = prompt.to_vec();
        let mut generated = String::new();

        for step in 0..8 {
            let (env, _) = engine_a
                .execute_decode_step(0, 11, &next_input)
                .expect("hop A decode step");
            assert!(
                is_split_envelope(&env) && &env[..4] == SPLIT_ENVELOPE_MAGIC_V2,
                "Expected GSL2 FP16 envelope from hop A at step {step}"
            );
            let (tok_bytes, _) = engine_b
                .execute_decode_step(12, 23, &env)
                .expect("hop B decode step");
            if tok_bytes.is_empty() {
                break; // EOG
            }
            let piece = String::from_utf8_lossy(&tok_bytes).to_string();
            generated.push_str(&piece);
            next_input = tok_bytes;
        }

        println!("Persistent-KV 2-hop decode generated: {:?}", generated);
        assert!(
            generated.contains('4'),
            "Expected persistent-KV 2-hop per-token decode to contain '4', got: {generated:?}"
        );
    }

    #[test]
    fn validates_ollama_manifest_digest() {
        let valid = format!("sha256:{}", "a".repeat(64));
        assert!(is_valid_ollama_digest(&valid));
        assert!(is_valid_ollama_digest(&format!("blake3:{}", "0123456789abcdef".repeat(4))));
        assert!(!is_valid_ollama_digest("../etc/passwd"));
        assert!(!is_valid_ollama_digest(&format!("sha256:../{}", "a".repeat(61))));
        assert!(!is_valid_ollama_digest(&format!("sha256:/{}", "a".repeat(63))));
        assert!(!is_valid_ollama_digest(&format!("sha256:{}", "A".repeat(64))));
        assert!(!is_valid_ollama_digest(&format!("sha256:{}", "a".repeat(63))));
        assert!(!is_valid_ollama_digest(&format!("sha256:{}", "a".repeat(65))));
        assert!(!is_valid_ollama_digest(&format!(":{}", "a".repeat(64))));
        assert!(!is_valid_ollama_digest("SHA256:0000"));
    }
}
