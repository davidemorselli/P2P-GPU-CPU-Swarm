use crate::hardware::HardwareProfile;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Determines whether this node joins an invite-only private swarm or the open public swarm.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SwarmMode {
    /// Default mode: isolated DHT namespace & request authentication using a shared invite key.
    Private {
        /// Shared secret passphrase / invite code for the private swarm.
        swarm_key: String,
    },
    /// Open public swarm — anyone can join. Entry/exit peers can see prompts and outputs.
    Public,
}

impl Default for SwarmMode {
    fn default() -> Self {
        Self::Private {
            swarm_key: "local-dev-swarm".to_string(),
        }
    }
}

impl SwarmMode {
    /// Returns a short deterministic tag used to namespace DHT protocols and verify requests.
    pub fn swarm_tag(&self) -> String {
        match self {
            SwarmMode::Private { swarm_key } => {
                let hash = blake3::hash(format!("gpu-swarm-private:{swarm_key}").as_bytes());
                format!("priv-{}", &hash.to_hex()[..16])
            }
            SwarmMode::Public => "public".to_string(),
        }
    }

    pub fn is_public(&self) -> bool {
        matches!(self, SwarmMode::Public)
    }
}

/// How this peer adapts between dedicated GPU and idle CPU resources.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ComputeMode {
    /// Automatically uses GPU if available, otherwise contributes idle CPU cycles.
    Auto,
    /// Only run layers on a dedicated GPU.
    GpuOnly,
    /// Only run layers using spare/idle CPU threads and system RAM.
    CpuIdleOnly,
    /// Use both GPU VRAM and spare CPU threads (hybrid offload).
    Hybrid,
}

/// User-configurable GPU / CPU-idle sharing limits (controlled by the desktop GUI).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputeBudget {
    /// Adaptive compute policy (`auto`, `gpu_only`, `cpu_idle_only`, `hybrid`).
    pub compute_mode: ComputeMode,
    /// Maximum memory (VRAM on GPU, or RAM on CPU-idle nodes) in MiB.
    pub max_memory_mib: u32,
    /// Maximum utilization percentage (10..=100).
    pub max_utilization_pct: u8,
    /// Maximum CPU threads to use when running in CPU-idle or Hybrid mode.
    pub max_cpu_threads: u32,
    /// On CPU-idle nodes, pause accepting remote jobs if system CPU idle % drops below this floor.
    pub min_cpu_idle_pct: u8,
    /// Whether this node is actively accepting inference jobs from peers.
    pub sharing_enabled: bool,
    /// Human-readable active backend label (e.g., `CUDA (RTX 4090)` or `CPU-Idle (8 cores)`).
    pub backend: String,
}

impl ComputeBudget {
    /// Builds a smart default budget from the detected hardware on this machine.
    pub fn from_hardware(hw: &HardwareProfile) -> Self {
        let default_mem = if let Some(vram) = hw.gpu_vram_mib {
            (vram * 3 / 4).max(1024)
        } else {
            // On CPU-only machines, conservatively offer up to 25% of available RAM (clamped 1..=8 GiB)
            (hw.available_ram_mib / 4).clamp(1024, 8192)
        };
        let default_threads = (hw.cpu_cores / 2).max(1);

        Self {
            compute_mode: ComputeMode::Auto,
            max_memory_mib: default_mem,
            max_utilization_pct: 50,
            max_cpu_threads: default_threads,
            min_cpu_idle_pct: 35,
            sharing_enabled: true,
            backend: hw.recommended_backend_label(),
        }
    }

    /// Resolves whether this node is currently acting as a GPU node or a CPU-idle node.
    pub fn effective_uses_gpu(&self, hw: &HardwareProfile) -> bool {
        match self.compute_mode {
            ComputeMode::Auto => hw.has_dedicated_gpu,
            ComputeMode::GpuOnly | ComputeMode::Hybrid => hw.has_dedicated_gpu,
            ComputeMode::CpuIdleOnly => false,
        }
    }

    /// Returns `true` if this peer should accept remote work right now given live CPU idle %.
    pub fn can_accept_work(&self, hw: &HardwareProfile, live_cpu_idle_pct: u8) -> bool {
        if !self.sharing_enabled {
            return false;
        }
        if self.compute_mode == ComputeMode::GpuOnly && !hw.has_dedicated_gpu {
            return false;
        }
        if !self.effective_uses_gpu(hw) && live_cpu_idle_pct < self.min_cpu_idle_pct {
            return false;
        }
        true
    }
}

impl Default for ComputeBudget {
    fn default() -> Self {
        let hw = HardwareProfile::detect();
        Self::from_hardware(&hw)
    }
}

/// Default fixed TCP port used for P2P swarm listeners and automatic Tailscale discovery.
pub const DEFAULT_SWARM_PORT: u16 = 41777;

/// Top-level configuration for a GPU-Swarm node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeConfig {
    /// Display nickname shown in the peer table (eMule-style).
    pub nickname: String,
    /// Listen multiaddr (default: `/ip4/0.0.0.0/tcp/41777`).
    pub listen_addr: String,
    /// Optional bootstrap peer multiaddrs to dial on startup.
    pub bootstrap_peers: Vec<String>,
    /// Whether to run an embedded libp2p circuit-relay v2 server for NAT-restricted peers.
    #[serde(default)]
    pub relay_server: bool,
    /// Private vs. public swarm configuration.
    pub swarm_mode: SwarmMode,
    /// Adaptive GPU / CPU-idle sharing limits.
    pub compute_budget: ComputeBudget,
    /// Model ID this peer is hosting layers for (e.g., `llama-3-70b-q4_k_m`).
    pub model_id: String,
    /// Inclusive layer range hosted by this peer, e.g. `(0, 15)`.
    pub layer_range: (u32, u32),
    /// Total layers in the target model (e.g. 32 or 80).
    pub total_layers: u32,
    /// Local directory for storing content-addressed model shard chunks.
    pub shard_dir: PathBuf,
    /// Optional local GGUF model file path for real `llama.cpp` inference.
    pub gguf_model_path: Option<PathBuf>,
}

impl Default for NodeConfig {
    fn default() -> Self {
        let hw = HardwareProfile::detect();
        Self {
            nickname: "peer-node".to_string(),
            listen_addr: format!("/ip4/0.0.0.0/tcp/{DEFAULT_SWARM_PORT}"),
            bootstrap_peers: Vec::new(),
            relay_server: false,
            swarm_mode: SwarmMode::default(),
            compute_budget: ComputeBudget::from_hardware(&hw),
            model_id: "demo-llama-3-8b-q4".to_string(),
            layer_range: (0, 31),
            total_layers: 32,
            shard_dir: PathBuf::from(".gpu-swarm-shards"),
            gguf_model_path: None,
        }
    }
}
