use serde::{Deserialize, Serialize};

/// Metadata published to the Kademlia DHT so peers can discover who hosts which layers
/// and whether each peer runs on a dedicated GPU or idle CPU cycles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerAdvertisement {
    pub peer_id: String,
    pub nickname: String,
    pub swarm_tag: String,
    pub model_id: String,
    pub start_layer: u32,
    pub end_layer: u32,
    pub total_layers: u32,
    /// `"GPU"` or `"CPU-Idle"`.
    pub device_kind: String,
    /// Available memory budget (VRAM for GPU peers, RAM for CPU-idle peers) in MiB.
    pub memory_mib: u32,
    /// Allocated CPU threads (relevant for CPU-idle / Hybrid peers).
    pub cpu_threads: u32,
    /// Latest observed CPU idle percentage (0..=100).
    pub cpu_idle_pct: u8,
    /// Estimated token throughput (tokens/sec) for compute-aware pipeline routing.
    pub estimated_tps: f32,
    pub backend: String,
    /// True if the peer is currently accepting work (sharing enabled AND above CPU idle floor).
    pub accepting_work: bool,
    pub estimated_rtt_ms: Option<u32>,
}

/// Request sent over `libp2p` request-response to execute a contiguous block of transformer layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceRequest {
    pub request_id: String,
    pub session_id: String,
    pub swarm_tag: String,
    pub model_id: String,
    pub start_layer: u32,
    pub end_layer: u32,
    pub token_index: u32,
    /// Serialized hidden-state activation tensor (FP16/FP32 bytes) or UTF-8 prompt bytes at layer 0.
    pub hidden_state: Vec<u8>,
}

/// Response containing the output hidden-state activation tensor (or final token text at the last layer).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceResponse {
    pub request_id: String,
    pub ok: bool,
    pub error: Option<String>,
    /// Output activation tensor for the next hop, or decoded token bytes if this peer holds the final layer.
    pub output_state: Vec<u8>,
    pub compute_ms: u64,
}

/// BitTorrent-style request for a specific content-addressed model shard chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardChunkRequest {
    pub swarm_tag: String,
    pub model_id: String,
    pub layer_index: u32,
    pub chunk_index: u32,
    /// Expected BLAKE3 hex digest for integrity verification.
    pub expected_hash: String,
}

/// Response delivering the requested raw shard chunk bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardChunkResponse {
    pub ok: bool,
    pub error: Option<String>,
    pub data: Vec<u8>,
    pub blake3_hex: String,
}
