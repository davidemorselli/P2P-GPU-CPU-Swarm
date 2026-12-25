use crate::protocol::{InferenceRequest, PeerAdvertisement};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Abstraction over the local compute backend (GPU or adaptive idle-CPU).
///
/// Implemented by [`crate::llama::AdaptiveLlamaEngine`] (which runs real split-layer
/// `llama.cpp` inference via `llama-layer-split` when a GGUF model and helper binary
/// are present) and [`StubLlamaEngine`] (fallback for tests or nodes without a model).
pub trait PipelineEngine: Send + Sync {
    fn execute_layers(&self, req: &InferenceRequest) -> Result<(Vec<u8>, u64)>;
}

/// Deterministic stub engine that simulates layer-by-layer pipeline execution and
/// records a trace of every peer, device type, and layer range the activation passed through.
#[derive(Debug, Clone)]
pub struct StubLlamaEngine {
    pub local_peer_id: String,
    pub nickname: String,
    pub device_kind: String,
    pub hosted_range: (u32, u32),
    pub total_layers: u32,
}

impl StubLlamaEngine {
    pub fn new(
        local_peer_id: String,
        nickname: String,
        device_kind: String,
        hosted_range: (u32, u32),
        total_layers: u32,
    ) -> Self {
        Self {
            local_peer_id,
            nickname,
            device_kind,
            hosted_range,
            total_layers,
        }
    }
}

impl PipelineEngine for StubLlamaEngine {
    fn execute_layers(&self, req: &InferenceRequest) -> Result<(Vec<u8>, u64)> {
        let started = Instant::now();
        if req.start_layer < self.hosted_range.0 || req.end_layer > self.hosted_range.1 {
            return Err(anyhow!(
                "Peer {} hosts layers {:?}, cannot execute {}..={}",
                self.nickname,
                self.hosted_range,
                req.start_layer,
                req.end_layer
            ));
        }

        let input_text = String::from_utf8_lossy(&req.hidden_state);
        let hop_tag = format!(
            "[{} ({}) L{}..={}]",
            self.nickname, self.device_kind, req.start_layer, req.end_layer
        );

        let output = if req.end_layer + 1 >= self.total_layers {
            format!(
                "{input_text} -> {hop_tag}\n\n(Adaptive GPU/CPU-Idle stub: completed all {} layers!)",
                self.total_layers
            )
        } else {
            format!("{input_text} -> {hop_tag}")
        };

        let elapsed = started.elapsed().as_millis() as u64;
        Ok((output.into_bytes(), elapsed.max(1)))
    }
}

/// A single hop in a planned distributed inference pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineHop {
    pub peer_id: String,
    pub nickname: String,
    pub device_kind: String,
    pub start_layer: u32,
    pub end_layer: u32,
}

/// Result returned to the CLI or Desktop GUI after running a distributed prompt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineRunResult {
    pub session_id: String,
    pub model_id: String,
    pub hops: Vec<PipelineHop>,
    pub response_text: String,
    pub total_ms: u64,
}

/// Compute-aware greedy planner covering layers `0..total_layers` from DHT peers.
///
/// Prefers higher-throughput (GPU) peers when multiple peers cover the same layer range,
/// while seamlessly routing through CPU-idle peers so CPU-only machines can contribute.
pub fn plan_pipeline(
    model_id: &str,
    total_layers: u32,
    peers: &[PeerAdvertisement],
    local_peer_id: &str,
) -> Result<Vec<PipelineHop>> {
    if total_layers == 0 {
        return Err(anyhow!("total_layers must be > 0"));
    }

    let eligible: Vec<&PeerAdvertisement> = peers
        .iter()
        .filter(|p| p.model_id == model_id && p.accepting_work)
        .collect();

    let mut hops = Vec::new();
    let mut next_layer = 0u32;

    while next_layer < total_layers {
        let best = eligible
            .iter()
            .filter(|p| p.start_layer <= next_layer && p.end_layer >= next_layer)
            .max_by(|a, b| {
                // 1. Prefer higher estimated throughput (GPU > fast CPU > slow CPU)
                // 2. Then farther layer coverage
                // 3. Then local peer / lower RTT
                let tps_a = (a.estimated_tps * 10.0) as i32;
                let tps_b = (b.estimated_tps * 10.0) as i32;
                tps_a
                    .cmp(&tps_b)
                    .then_with(|| a.end_layer.cmp(&b.end_layer))
                    .then_with(|| (a.peer_id == local_peer_id).cmp(&(b.peer_id == local_peer_id)))
                    .then_with(|| {
                        b.estimated_rtt_ms
                            .unwrap_or(999)
                            .cmp(&a.estimated_rtt_ms.unwrap_or(999))
                    })
            })
            .copied();

        let Some(chosen) = best else {
            return Err(anyhow!(
                "Incomplete swarm coverage for model '{model_id}': no accepting peer hosts layer {next_layer} (need 0..{})",
                total_layers
            ));
        };

        let hop_end = chosen.end_layer.min(total_layers - 1);
        hops.push(PipelineHop {
            peer_id: chosen.peer_id.clone(),
            nickname: chosen.nickname.clone(),
            device_kind: chosen.device_kind.clone(),
            start_layer: next_layer,
            end_layer: hop_end,
        });
        next_layer = hop_end + 1;
    }

    Ok(hops)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adv(peer: &str, device: &str, tps: f32, start: u32, end: u32) -> PeerAdvertisement {
        PeerAdvertisement {
            peer_id: peer.to_string(),
            nickname: peer.to_string(),
            swarm_tag: "priv-test".to_string(),
            model_id: "llama-8b".to_string(),
            start_layer: start,
            end_layer: end,
            total_layers: 32,
            device_kind: device.to_string(),
            memory_mib: 4096,
            cpu_threads: 4,
            cpu_idle_pct: 80,
            estimated_tps: tps,
            backend: device.to_string(),
            accepting_work: true,
            estimated_rtt_ms: Some(15),
        }
    }

    #[test]
    fn plans_hybrid_gpu_and_cpu_idle_pipeline() {
        let peers = vec![
            adv("gpu-peer", "GPU", 45.0, 0, 15),
            adv("cpu-laptop", "CPU-Idle", 6.0, 16, 31),
        ];
        let hops = plan_pipeline("llama-8b", 32, &peers, "cpu-laptop").unwrap();
        assert_eq!(hops.len(), 2);
        assert_eq!(hops[0].device_kind, "GPU");
        assert_eq!(hops[1].device_kind, "CPU-Idle");
    }

    #[test]
    fn prefers_gpu_over_cpu_when_overlapping() {
        let peers = vec![
            adv("cpu-laptop", "CPU-Idle", 5.5, 0, 31),
            adv("gpu-rig", "GPU", 48.0, 0, 31),
        ];
        let hops = plan_pipeline("llama-8b", 32, &peers, "cpu-laptop").unwrap();
        assert_eq!(hops.len(), 1);
        assert_eq!(hops[0].peer_id, "gpu-rig");
    }

    #[test]
    fn detects_missing_layer_gap() {
        let peers = vec![
            adv("peer-a", "CPU-Idle", 5.0, 0, 10),
            adv("peer-b", "GPU", 45.0, 16, 31),
        ];
        assert!(plan_pipeline("llama-8b", 32, &peers, "peer-a").is_err());
    }
}
