use crate::config::{ComputeBudget, NodeConfig, SwarmMode};
use crate::hardware::{sample_cpu_idle_pct, HardwareProfile};
use crate::llama::{discover_ollama_gguf_models, AdaptiveLlamaEngine, LocalGgufModel};
use crate::pipeline::{plan_pipeline, PipelineEngine, PipelineRunResult, StubLlamaEngine};
use crate::protocol::{
    InferenceRequest, InferenceResponse, PeerAdvertisement, ShardChunkRequest, ShardChunkResponse,
};
use crate::shards::{LocalShardStatus, LocalShardStore};
use anyhow::{anyhow, Result};
use futures::StreamExt;
use libp2p::kad::{self, QueryResult, Record, RecordKey};
use libp2p::request_response::{self, OutboundRequestId, ProtocolSupport};
use libp2p::swarm::{NetworkBehaviour, SwarmEvent};
use libp2p::{autonat, dcutr, identify, mdns, noise, relay, tcp, yamux, Multiaddr, PeerId, StreamProtocol};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::str::FromStr;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};
use tracing::{info, warn};
use uuid::Uuid;

const PEER_TTL: Duration = Duration::from_secs(45);
const MAX_DIAL_FAILURES: u32 = 2;
const MIB_PER_LAYER_HEURISTIC: u32 = 128;

/// Chooses the contiguous layer window `[start..=end]` that fits `memory_mib`
/// (using a ~128 MiB/layer heuristic clamped to `1..=total_layers`) and has the
/// lowest total existing replica coverage among active remote peers for `model_id`.
/// Ties are broken in favor of the lowest layer index.
pub fn choose_least_covered_layers(
    model_id: &str,
    total_layers: u32,
    peers: &[PeerAdvertisement],
    memory_mib: u32,
    local_peer_id: &str,
) -> (u32, u32) {
    if total_layers == 0 {
        return (0, 0);
    }

    let window = (memory_mib / MIB_PER_LAYER_HEURISTIC).clamp(1, total_layers);
    let mut coverage = vec![0u32; total_layers as usize];

    for p in peers {
        if p.peer_id == local_peer_id || !p.accepting_work || p.model_id != model_id {
            continue;
        }
        let start = p.start_layer.min(total_layers - 1);
        let end = p.end_layer.min(total_layers - 1);
        if start <= end {
            for layer in start..=end {
                coverage[layer as usize] += 1;
            }
        }
    }

    let mut best_start = 0u32;
    let mut best_sum = u64::MAX;

    for start in 0..=(total_layers - window) {
        let sum: u64 = coverage[start as usize..(start + window) as usize]
            .iter()
            .map(|&c| c as u64)
            .sum();
        if sum < best_sum {
            best_sum = sum;
            best_start = start;
        }
    }

    (best_start, best_start + window - 1)
}

fn is_connection_refused(error_msg: &str) -> bool {
    error_msg.to_ascii_lowercase().contains("connection refused")
}

fn record_dial_failure(
    failures: &mut HashMap<PeerId, u32>,
    peer_id: PeerId,
    error_msg: &str,
) -> bool {
    let count = failures.entry(peer_id).or_insert(0);
    *count += 1;
    if *count >= MAX_DIAL_FAILURES || is_connection_refused(error_msg) {
        failures.remove(&peer_id);
        true
    } else {
        false
    }
}

fn find_stale_peers(
    known_peers: &HashMap<String, PeerAdvertisement>,
    peer_last_seen: &HashMap<String, Instant>,
    local_peer_str: &str,
    now: Instant,
    ttl: Duration,
) -> Vec<String> {
    known_peers
        .keys()
        .filter(|pid| {
            pid.as_str() != local_peer_str
                && peer_last_seen
                    .get(pid.as_str())
                    .map_or(true, |last| now.duration_since(*last) >= ttl)
        })
        .cloned()
        .collect()
}

fn prune_peer(
    swarm: &mut libp2p::Swarm<GpuSwarmBehaviour>,
    known_peers: &mut HashMap<String, PeerAdvertisement>,
    peer_last_seen: &mut HashMap<String, Instant>,
    dial_failures: &mut HashMap<PeerId, u32>,
    local_peer_str: &str,
    peer_id: &PeerId,
) {
    let peer_str = peer_id.to_string();
    if peer_str == local_peer_str {
        return;
    }
    swarm.behaviour_mut().kademlia.remove_peer(peer_id);
    known_peers.remove(&peer_str);
    peer_last_seen.remove(&peer_str);
    dial_failures.remove(peer_id);
}

#[derive(NetworkBehaviour)]
pub struct GpuSwarmBehaviour {
    pub kademlia: kad::Behaviour<kad::store::MemoryStore>,
    pub identify: identify::Behaviour,
    pub mdns: mdns::tokio::Behaviour,
    pub relay_client: relay::client::Behaviour,
    pub dcutr: dcutr::Behaviour,
    pub autonat: autonat::Behaviour,
    pub inference: request_response::cbor::Behaviour<InferenceRequest, InferenceResponse>,
    pub shards: request_response::cbor::Behaviour<ShardChunkRequest, ShardChunkResponse>,
}

/// Summary returned after pulling BLAKE3-verified layer chunks from a remote peer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardSyncReport {
    pub peer_id: String,
    pub model_id: String,
    pub layer_index: u32,
    pub chunks_verified: u32,
    pub total_bytes: usize,
}

/// Snapshot of node state returned to the Tauri GUI or CLI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeSnapshot {
    pub local_peer_id: String,
    pub nickname: String,
    pub listen_addrs: Vec<String>,
    pub swarm_mode: SwarmMode,
    pub swarm_tag: String,
    pub model_id: String,
    pub layer_range: (u32, u32),
    pub total_layers: u32,
    pub hardware: HardwareProfile,
    pub compute_budget: ComputeBudget,
    pub effective_device: String,
    pub engine_label: String,
    pub accepting_work: bool,
    pub active_gguf_path: Option<String>,
    pub available_models: Vec<LocalGgufModel>,
    pub peers: Vec<PeerAdvertisement>,
    pub shards: Vec<LocalShardStatus>,
}

/// Commands accepted by the running P2P swarm actor.
pub enum SwarmCommand {
    GetSnapshot {
        reply: oneshot::Sender<NodeSnapshot>,
    },
    DialPeer {
        addr: String,
        reply: oneshot::Sender<Result<()>>,
    },
    UpdateComputeBudget {
        budget: ComputeBudget,
        reply: oneshot::Sender<Result<()>>,
    },
    SwitchSwarmMode {
        mode: SwarmMode,
        reply: oneshot::Sender<Result<()>>,
    },
    SelectModel {
        model_id: String,
        gguf_path: Option<String>,
        reply: oneshot::Sender<Result<()>>,
    },
    AutoAssignLayers {
        reply: oneshot::Sender<Result<(u32, u32)>>,
    },
    PublishAdvertisement,
    RunInference {
        prompt: String,
        reply: oneshot::Sender<Result<PipelineRunResult>>,
    },
    RequestShardChunk {
        peer_id: String,
        req: ShardChunkRequest,
        reply: oneshot::Sender<Result<ShardChunkResponse>>,
    },
    StoreVerifiedChunk {
        model_id: String,
        layer_index: u32,
        chunk_index: u32,
        blake3_hex: String,
        data: Vec<u8>,
        reply: oneshot::Sender<Result<()>>,
    },
}

/// Cloneable handle used by the CLI or Tauri IPC commands to drive the P2P node.
#[derive(Clone)]
pub struct SwarmHandle {
    tx: mpsc::Sender<SwarmCommand>,
    pub local_peer_id: String,
}

impl SwarmHandle {
    pub async fn get_snapshot(&self) -> Result<NodeSnapshot> {
        let (reply, rx) = oneshot::channel();
        self.tx.send(SwarmCommand::GetSnapshot { reply }).await?;
        Ok(rx.await?)
    }

    pub async fn dial_peer(&self, addr: String) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.tx.send(SwarmCommand::DialPeer { addr, reply }).await?;
        rx.await?
    }

    pub async fn update_compute_budget(&self, budget: ComputeBudget) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SwarmCommand::UpdateComputeBudget { budget, reply })
            .await?;
        rx.await?
    }

    pub async fn switch_swarm_mode(&self, mode: SwarmMode) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SwarmCommand::SwitchSwarmMode { mode, reply })
            .await?;
        rx.await?
    }

    pub async fn select_model(&self, model_id: String, gguf_path: Option<String>) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SwarmCommand::SelectModel {
                model_id,
                gguf_path,
                reply,
            })
            .await?;
        rx.await?
    }

    pub async fn auto_assign_layers(&self) -> Result<(u32, u32)> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SwarmCommand::AutoAssignLayers { reply })
            .await?;
        rx.await?
    }

    pub async fn run_inference(&self, prompt: String) -> Result<PipelineRunResult> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SwarmCommand::RunInference { prompt, reply })
            .await?;
        rx.await?
    }

    pub async fn request_shard_chunk(
        &self,
        peer_id: String,
        req: ShardChunkRequest,
    ) -> Result<ShardChunkResponse> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SwarmCommand::RequestShardChunk {
                peer_id,
                req,
                reply,
            })
            .await?;
        rx.await?
    }

    /// Pulls all available chunks for `layer_index` from a remote peer over libp2p,
    /// verifies each chunk's BLAKE3 digest, and stores it in the local shard store.
    pub async fn sync_layer_from_peer(
        &self,
        peer_id: String,
        model_id: String,
        layer_index: u32,
    ) -> Result<ShardSyncReport> {
        let snap = self.get_snapshot().await?;
        let mut chunks_verified = 0u32;
        let mut total_bytes = 0usize;

        for chunk_index in 0..64u32 {
            let resp = self
                .request_shard_chunk(
                    peer_id.clone(),
                    ShardChunkRequest {
                        swarm_tag: snap.swarm_tag.clone(),
                        model_id: model_id.clone(),
                        layer_index,
                        chunk_index,
                        expected_hash: String::new(),
                    },
                )
                .await?;

            if !resp.ok {
                if chunks_verified == 0 {
                    return Err(anyhow!(
                        resp.error.unwrap_or_else(|| "Remote peer did not have shard".into())
                    ));
                }
                break;
            }

            let actual = blake3::hash(&resp.data).to_hex().to_string();
            if actual != resp.blake3_hex {
                return Err(anyhow!(
                    "BLAKE3 integrity check failed on chunk {chunk_index} from {peer_id}"
                ));
            }

            let len = resp.data.len();
            let (reply, rx) = oneshot::channel();
            self.tx
                .send(SwarmCommand::StoreVerifiedChunk {
                    model_id: model_id.clone(),
                    layer_index,
                    chunk_index,
                    blake3_hex: resp.blake3_hex,
                    data: resp.data,
                    reply,
                })
                .await?;
            rx.await??;

            chunks_verified += 1;
            total_bytes += len;
        }

        Ok(ShardSyncReport {
            peer_id,
            model_id,
            layer_index,
            chunks_verified,
            total_bytes,
        })
    }
}

struct PendingPipeline {
    session_id: String,
    model_id: String,
    hops: Vec<crate::pipeline::PipelineHop>,
    current_hop_idx: usize,
    started_at: Instant,
    reply: oneshot::Sender<Result<PipelineRunResult>>,
}

/// Spawns the `rust-libp2p` P2P node loop on the Tokio runtime and returns a [`SwarmHandle`].
pub fn spawn_node(mut config: NodeConfig) -> Result<SwarmHandle> {
    let swarm_tag = config.swarm_mode.swarm_tag();
    let kad_proto_str = format!("/gpu-swarm/kad/{swarm_tag}/1.0.0");

    let mut swarm = libp2p::SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_tcp(
            tcp::Config::default(),
            noise::Config::new,
            yamux::Config::default,
        )?
        .with_relay_client(noise::Config::new, yamux::Config::default)?
        .with_behaviour(|key, relay_client| {
            let local_peer_id = key.public().to_peer_id();

            let mut kad_cfg = kad::Config::new(
                StreamProtocol::try_from_owned(kad_proto_str.clone())
                    .expect("valid kademlia protocol string"),
            );
            kad_cfg.set_query_timeout(Duration::from_secs(30));
            let store = kad::store::MemoryStore::new(local_peer_id);
            let mut kademlia = kad::Behaviour::with_config(local_peer_id, store, kad_cfg);
            kademlia.set_mode(Some(kad::Mode::Server));

            let identify = identify::Behaviour::new(identify::Config::new(
                format!("/gpu-swarm/{swarm_tag}/1.0.0"),
                key.public(),
            ));

            let mdns = mdns::tokio::Behaviour::new(mdns::Config::default(), local_peer_id)
                .expect("mDNS init");

            let dcutr = dcutr::Behaviour::new(local_peer_id);
            let autonat = autonat::Behaviour::new(local_peer_id, autonat::Config::default());

            let inference =
                request_response::cbor::Behaviour::<InferenceRequest, InferenceResponse>::new(
                    [(
                        StreamProtocol::new("/gpu-swarm/inference/1.0.0"),
                        ProtocolSupport::Full,
                    )],
                    request_response::Config::default(),
                );

            let shards =
                request_response::cbor::Behaviour::<ShardChunkRequest, ShardChunkResponse>::new(
                    [(
                        StreamProtocol::new("/gpu-swarm/shards/1.0.0"),
                        ProtocolSupport::Full,
                    )],
                    request_response::Config::default(),
                );

            Ok(GpuSwarmBehaviour {
                kademlia,
                identify,
                mdns,
                relay_client,
                dcutr,
                autonat,
                inference,
                shards,
            })
        })?
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(120)))
        .build();

    let local_peer_id = *swarm.local_peer_id();
    let local_peer_str = local_peer_id.to_string();

    let listen_addr: Multiaddr = config.listen_addr.parse()?;
    swarm.listen_on(listen_addr)?;

    for addr_str in &config.bootstrap_peers {
        if let Ok(addr) = addr_str.parse::<Multiaddr>() {
            if let Err(e) = swarm.dial(addr.clone()) {
                warn!("Failed to dial bootstrap peer {addr}: {e}");
            }
        }
    }

    let mut hardware = HardwareProfile::detect();
    let initial_device = if config.compute_budget.effective_uses_gpu(&hardware) {
        "GPU".to_string()
    } else {
        "CPU-Idle".to_string()
    };

    let stub = StubLlamaEngine::new(
        local_peer_str.clone(),
        config.nickname.clone(),
        initial_device,
        config.layer_range,
        config.total_layers,
    );
    let mut engine = AdaptiveLlamaEngine::new(
        stub,
        &hardware,
        &config.compute_budget,
        config.model_id.clone(),
        config.gguf_model_path.clone(),
    );
    let available_models = discover_ollama_gguf_models();

    let mut shard_store = LocalShardStore::new(&config.shard_dir);
    shard_store.seed_demo_shards(
        &config.model_id,
        config.layer_range.0,
        config.layer_range.1,
        config.total_layers,
    );

    let (tx, mut rx) = mpsc::channel::<SwarmCommand>(64);
    let tx_bg = tx.clone();
    let handle_peer_id = local_peer_str.clone();

    tokio::spawn(async move {
        let mut listen_addrs: Vec<String> = Vec::new();
        let mut known_peers: HashMap<String, PeerAdvertisement> = HashMap::new();
        let mut peer_last_seen: HashMap<String, Instant> = HashMap::new();
        let mut dial_failures: HashMap<PeerId, u32> = HashMap::new();
        let mut pending_pipelines: HashMap<OutboundRequestId, PendingPipeline> = HashMap::new();
        let mut pending_shards: HashMap<OutboundRequestId, oneshot::Sender<Result<ShardChunkResponse>>> =
            HashMap::new();

        let make_self_adv = |cfg: &NodeConfig, hw: &HardwareProfile| {
            let uses_gpu = cfg.compute_budget.effective_uses_gpu(hw);
            let device_kind = if uses_gpu { "GPU" } else { "CPU-Idle" }.to_string();
            let accepting = cfg.compute_budget.can_accept_work(hw, hw.cpu_idle_pct);
            PeerAdvertisement {
                peer_id: local_peer_str.clone(),
                nickname: cfg.nickname.clone(),
                swarm_tag: cfg.swarm_mode.swarm_tag(),
                model_id: cfg.model_id.clone(),
                start_layer: cfg.layer_range.0,
                end_layer: cfg.layer_range.1,
                total_layers: cfg.total_layers,
                device_kind,
                memory_mib: cfg.compute_budget.max_memory_mib,
                cpu_threads: cfg.compute_budget.max_cpu_threads,
                cpu_idle_pct: hw.cpu_idle_pct,
                estimated_tps: hw.estimated_tps(cfg.compute_budget.max_cpu_threads, uses_gpu),
                backend: cfg.compute_budget.backend.clone(),
                accepting_work: accepting,
                estimated_rtt_ms: Some(0),
            }
        };
        known_peers.insert(local_peer_str.clone(), make_self_adv(&config, &hardware));

        let mut publish_tick = tokio::time::interval(Duration::from_secs(5));

        loop {
            tokio::select! {
                _ = publish_tick.tick() => {
                    hardware.cpu_idle_pct = sample_cpu_idle_pct();
                    let stale_peers = find_stale_peers(
                        &known_peers,
                        &peer_last_seen,
                        &local_peer_str,
                        Instant::now(),
                        PEER_TTL,
                    );
                    for pid_str in stale_peers {
                        match PeerId::from_str(&pid_str) {
                            Ok(pid) => {
                                if !swarm.is_connected(&pid) {
                                    info!(
                                        "Pruning stale peer {pid_str} (no refresh within {}s and disconnected)",
                                        PEER_TTL.as_secs()
                                    );
                                    prune_peer(
                                        &mut swarm,
                                        &mut known_peers,
                                        &mut peer_last_seen,
                                        &mut dial_failures,
                                        &local_peer_str,
                                        &pid,
                                    );
                                }
                            }
                            Err(_) => {
                                known_peers.remove(&pid_str);
                                peer_last_seen.remove(&pid_str);
                            }
                        }
                    }
                    let _ = tx_bg.try_send(SwarmCommand::PublishAdvertisement);
                }

                Some(cmd) = rx.recv() => {
                    match cmd {
                        SwarmCommand::GetSnapshot { reply } => {
                            hardware.cpu_idle_pct = sample_cpu_idle_pct();
                            let self_adv = make_self_adv(&config, &hardware);
                            known_peers.insert(local_peer_str.clone(), self_adv.clone());

                            let mut peers: Vec<PeerAdvertisement> = known_peers.values().cloned().collect();
                            peers.sort_by_key(|p| p.start_layer);
                            let _ = reply.send(NodeSnapshot {
                                local_peer_id: local_peer_str.clone(),
                                nickname: config.nickname.clone(),
                                listen_addrs: listen_addrs.clone(),
                                swarm_mode: config.swarm_mode.clone(),
                                swarm_tag: config.swarm_mode.swarm_tag(),
                                model_id: config.model_id.clone(),
                                layer_range: config.layer_range,
                                total_layers: config.total_layers,
                                hardware: hardware.clone(),
                                compute_budget: config.compute_budget.clone(),
                                effective_device: self_adv.device_kind,
                                engine_label: engine.engine_label(),
                                accepting_work: self_adv.accepting_work,
                                active_gguf_path: engine
                                    .gguf_model_path
                                    .as_ref()
                                    .map(|p| p.to_string_lossy().to_string()),
                                available_models: available_models.clone(),
                                peers,
                                shards: shard_store.list_status(),
                            });
                        }

                        SwarmCommand::DialPeer { addr, reply } => {
                            info!("Dialing peer address: {addr}");
                            let res = addr
                                .parse::<Multiaddr>()
                                .map_err(|e| anyhow!("invalid multiaddr: {e}"))
                                .and_then(|ma| {
                                    // If multiaddr includes /p2p/<peer_id>, register it in Kademlia immediately
                                    if let Some(libp2p::multiaddr::Protocol::P2p(pid)) = ma.iter().last() {
                                        swarm.behaviour_mut().kademlia.add_address(&pid, ma.clone());
                                        for k in [
                                            format!("adv:peer:{pid}"),
                                            format!("adv:{}:{pid}", config.model_id),
                                            format!("adv:demo-llama-3-8b-q4:{pid}"),
                                        ] {
                                            swarm.behaviour_mut().kademlia.get_record(RecordKey::new(&k));
                                        }
                                    }
                                    swarm.dial(ma).map_err(|e| anyhow!("{e}"))
                                });
                            let _ = reply.send(res);
                        }

                        SwarmCommand::UpdateComputeBudget { budget, reply } => {
                            config.compute_budget = budget;
                            engine.use_gpu = config.compute_budget.effective_uses_gpu(&hardware);
                            engine.max_cpu_threads = config.compute_budget.max_cpu_threads;
                            engine.stub.device_kind = if engine.use_gpu {
                                "GPU".to_string()
                            } else {
                                "CPU-Idle".to_string()
                            };
                            known_peers.insert(local_peer_str.clone(), make_self_adv(&config, &hardware));
                            let _ = tx_bg.try_send(SwarmCommand::PublishAdvertisement);
                            let _ = reply.send(Ok(()));
                        }

                        SwarmCommand::SwitchSwarmMode { mode, reply } => {
                            config.swarm_mode = mode;
                            // Clear peers from previous swarm namespace and re-register self
                            known_peers.clear();
                            peer_last_seen.clear();
                            dial_failures.clear();
                            known_peers.insert(local_peer_str.clone(), make_self_adv(&config, &hardware));
                            let _ = tx_bg.try_send(SwarmCommand::PublishAdvertisement);
                            let _ = reply.send(Ok(()));
                        }

                        SwarmCommand::SelectModel {
                            model_id,
                            gguf_path,
                            reply,
                        } => {
                            info!("Switching active model to '{}' (gguf: {:?})", model_id, gguf_path);
                            config.model_id = model_id.clone();
                            config.gguf_model_path = gguf_path.map(std::path::PathBuf::from);
                            engine.active_model_id = model_id.clone();
                            engine.gguf_model_path = config.gguf_model_path.clone();
                            shard_store = LocalShardStore::new(&config.shard_dir);
                            shard_store.seed_demo_shards(
                                &config.model_id,
                                config.layer_range.0,
                                config.layer_range.1,
                                config.total_layers,
                            );
                            known_peers.insert(local_peer_str.clone(), make_self_adv(&config, &hardware));
                            let _ = tx_bg.try_send(SwarmCommand::PublishAdvertisement);
                            let _ = reply.send(Ok(()));
                        }

                        SwarmCommand::AutoAssignLayers { reply } => {
                            let peers_list: Vec<PeerAdvertisement> =
                                known_peers.values().cloned().collect();
                            let assigned = choose_least_covered_layers(
                                &config.model_id,
                                config.total_layers,
                                &peers_list,
                                config.compute_budget.max_memory_mib,
                                &local_peer_str,
                            );
                            info!(
                                "Auto-assigned least-covered layer range: {}..={} (model: {}, budget: {} MiB)",
                                assigned.0,
                                assigned.1,
                                config.model_id,
                                config.compute_budget.max_memory_mib
                            );
                            config.layer_range = assigned;
                            engine.stub.hosted_range = assigned;
                            shard_store = LocalShardStore::new(&config.shard_dir);
                            shard_store.seed_demo_shards(
                                &config.model_id,
                                assigned.0,
                                assigned.1,
                                config.total_layers,
                            );
                            known_peers.insert(
                                local_peer_str.clone(),
                                make_self_adv(&config, &hardware),
                            );
                            let _ = tx_bg.try_send(SwarmCommand::PublishAdvertisement);
                            let _ = reply.send(Ok(assigned));
                        }

                        SwarmCommand::PublishAdvertisement => {
                            let adv = make_self_adv(&config, &hardware);
                            known_peers.insert(local_peer_str.clone(), adv.clone());
                            if let Ok(bytes) = serde_json::to_vec(&adv) {
                                for key_str in [
                                    format!("adv:peer:{}", adv.peer_id),
                                    format!("adv:{}:{}", adv.model_id, adv.peer_id),
                                ] {
                                    let record = Record {
                                        key: RecordKey::new(&key_str),
                                        value: bytes.clone(),
                                        publisher: Some(local_peer_id),
                                        expires: None,
                                    };
                                    let _ = swarm
                                        .behaviour_mut()
                                        .kademlia
                                        .put_record(record, kad::Quorum::One);
                                }
                            }
                        }

                        SwarmCommand::RunInference { prompt, reply } => {
                            hardware.cpu_idle_pct = sample_cpu_idle_pct();
                            known_peers.insert(local_peer_str.clone(), make_self_adv(&config, &hardware));
                            let peers_list: Vec<PeerAdvertisement> =
                                known_peers.values().cloned().collect();
                            match plan_pipeline(
                                &config.model_id,
                                config.total_layers,
                                &peers_list,
                                &local_peer_str,
                            ) {
                                Err(e) => {
                                    let _ = reply.send(Err(e));
                                }
                                Ok(hops) => {
                                    let session_id = Uuid::new_v4().to_string();
                                    let started_at = Instant::now();
                                    advance_pipeline(
                                        &mut swarm,
                                        &engine,
                                        &config,
                                        &local_peer_str,
                                        &mut pending_pipelines,
                                        PendingPipeline {
                                            session_id,
                                            model_id: config.model_id.clone(),
                                            hops,
                                            current_hop_idx: 0,
                                            started_at,
                                            reply,
                                        },
                                        prompt.into_bytes(),
                                    );
                                }
                            }
                        }

                        SwarmCommand::RequestShardChunk { peer_id, req, reply } => {
                            match PeerId::from_str(&peer_id) {
                                Ok(pid) => {
                                    let req_id = swarm.behaviour_mut().shards.send_request(&pid, req);
                                    pending_shards.insert(req_id, reply);
                                }
                                Err(e) => {
                                    let _ = reply.send(Err(anyhow!("invalid peer id: {e}")));
                                }
                            }
                        }

                        SwarmCommand::StoreVerifiedChunk {
                            model_id,
                            layer_index,
                            chunk_index,
                            blake3_hex,
                            data,
                            reply,
                        } => {
                            let res = shard_store.put_verified_chunk(
                                &model_id,
                                layer_index,
                                chunk_index,
                                &blake3_hex,
                                data,
                            );
                            let _ = reply.send(res);
                        }
                    }
                }

                event = swarm.select_next_some() => {
                    match event {
                        SwarmEvent::NewListenAddr { address, .. } => {
                            let full = format!("{address}/p2p/{local_peer_id}");
                            info!("Listening on {full}");
                            if !listen_addrs.contains(&full) {
                                listen_addrs.push(full);
                            }
                        }

                        SwarmEvent::ConnectionEstablished { peer_id, endpoint, .. } => {
                            info!("Connected to peer {peer_id} via {}", endpoint.get_remote_address());
                            dial_failures.remove(&peer_id);
                            let pid_str = peer_id.to_string();
                            if pid_str != local_peer_str {
                                peer_last_seen.insert(pid_str, Instant::now());
                            }
                        }

                        SwarmEvent::ConnectionClosed {
                            peer_id,
                            num_established,
                            cause,
                            ..
                        } => {
                            info!(
                                "Disconnected from peer {peer_id}: {:?} (remaining: {num_established})",
                                cause
                            );
                            if num_established == 0 {
                                info!("Pruning closed peer {peer_id} from known_peers and Kademlia");
                                prune_peer(
                                    &mut swarm,
                                    &mut known_peers,
                                    &mut peer_last_seen,
                                    &mut dial_failures,
                                    &local_peer_str,
                                    &peer_id,
                                );
                            }
                        }

                        SwarmEvent::OutgoingConnectionError { peer_id, error, .. } => {
                            warn!("Failed to connect to peer {:?}: {error}", peer_id);
                            if let Some(pid) = peer_id {
                                if pid.to_string() != local_peer_str && !swarm.is_connected(&pid) {
                                    let err_str = error.to_string();
                                    if record_dial_failure(&mut dial_failures, pid, &err_str) {
                                        warn!(
                                            "Pruning unreachable peer {pid} from known_peers and Kademlia after dial error: {err_str}"
                                        );
                                        prune_peer(
                                            &mut swarm,
                                            &mut known_peers,
                                            &mut peer_last_seen,
                                            &mut dial_failures,
                                            &local_peer_str,
                                            &pid,
                                        );
                                    }
                                }
                            }
                        }

                        SwarmEvent::Behaviour(GpuSwarmBehaviourEvent::Mdns(mdns::Event::Discovered(list))) => {
                            for (peer_id, multiaddr) in list {
                                info!("mDNS discovered {peer_id} at {multiaddr}");
                                swarm.behaviour_mut().kademlia.add_address(&peer_id, multiaddr);
                                for k in [
                                    format!("adv:peer:{peer_id}"),
                                    format!("adv:{}:{peer_id}", config.model_id),
                                    format!("adv:demo-llama-3-8b-q4:{peer_id}"),
                                ] {
                                    swarm.behaviour_mut().kademlia.get_record(RecordKey::new(&k));
                                }
                            }
                        }

                        SwarmEvent::Behaviour(GpuSwarmBehaviourEvent::Identify(identify::Event::Received { peer_id, info, .. })) => {
                            info!("Identified peer {peer_id} ({})", info.protocol_version);
                            let pid_str = peer_id.to_string();
                            if pid_str != local_peer_str {
                                peer_last_seen.insert(pid_str, Instant::now());
                            }
                            for addr in info.listen_addrs {
                                swarm.behaviour_mut().kademlia.add_address(&peer_id, addr);
                            }
                            // Publish our own record now that we have a peer in Kademlia, and fetch theirs
                            let _ = tx_bg.try_send(SwarmCommand::PublishAdvertisement);
                            for k in [
                                format!("adv:peer:{peer_id}"),
                                format!("adv:{}:{peer_id}", config.model_id),
                                format!("adv:demo-llama-3-8b-q4:{peer_id}"),
                            ] {
                                swarm.behaviour_mut().kademlia.get_record(RecordKey::new(&k));
                            }
                        }

                        SwarmEvent::Behaviour(GpuSwarmBehaviourEvent::Kademlia(
                            kad::Event::OutboundQueryProgressed {
                                result: QueryResult::GetRecord(Ok(kad::GetRecordOk::FoundRecord(peer_rec))),
                                ..
                            },
                        )) => {
                            if let Ok(adv) = serde_json::from_slice::<PeerAdvertisement>(&peer_rec.record.value) {
                                if adv.swarm_tag == config.swarm_mode.swarm_tag() {
                                    info!(
                                        "DHT discovered peer {} [{}] hosting layers {}..={}",
                                        adv.nickname, adv.device_kind, adv.start_layer, adv.end_layer
                                    );
                                    if adv.peer_id != local_peer_str {
                                        peer_last_seen.insert(adv.peer_id.clone(), Instant::now());
                                    }
                                    known_peers.insert(adv.peer_id.clone(), adv);
                                }
                            }
                        }

                        SwarmEvent::Behaviour(GpuSwarmBehaviourEvent::Kademlia(
                            kad::Event::InboundRequest {
                                request: kad::InboundRequest::PutRecord { record: Some(rec), .. },
                            },
                        )) => {
                            if let Ok(adv) = serde_json::from_slice::<PeerAdvertisement>(&rec.value) {
                                if adv.swarm_tag == config.swarm_mode.swarm_tag() {
                                    info!(
                                        "DHT received advertisement from {} [{}] layers {}..={}",
                                        adv.nickname, adv.device_kind, adv.start_layer, adv.end_layer
                                    );
                                    if adv.peer_id != local_peer_str {
                                        peer_last_seen.insert(adv.peer_id.clone(), Instant::now());
                                    }
                                    known_peers.insert(adv.peer_id.clone(), adv);
                                }
                            }
                        }

                        SwarmEvent::Behaviour(GpuSwarmBehaviourEvent::Inference(
                            request_response::Event::Message { message, .. },
                        )) => match message {
                            request_response::Message::Request { request, channel, .. } => {
                                hardware.cpu_idle_pct = sample_cpu_idle_pct();
                                let resp = handle_incoming_inference(&config, &hardware, &engine, &request);
                                let _ = swarm.behaviour_mut().inference.send_response(channel, resp);
                            }
                            request_response::Message::Response { request_id, response } => {
                                if let Some(mut pending) = pending_pipelines.remove(&request_id) {
                                    if !response.ok {
                                        let err_msg = response.error.unwrap_or_else(|| "remote peer error".into());
                                        let _ = pending.reply.send(Err(anyhow!(err_msg)));
                                    } else {
                                        pending.current_hop_idx += 1;
                                        advance_pipeline(
                                            &mut swarm,
                                            &engine,
                                            &config,
                                            &local_peer_str,
                                            &mut pending_pipelines,
                                            pending,
                                            response.output_state,
                                        );
                                    }
                                }
                            }
                        },

                        SwarmEvent::Behaviour(GpuSwarmBehaviourEvent::Shards(
                            request_response::Event::Message { message, .. },
                        )) => match message {
                            request_response::Message::Request { request, channel, .. } => {
                                let resp = handle_incoming_shard_req(&config, &shard_store, &request);
                                let _ = swarm.behaviour_mut().shards.send_response(channel, resp);
                            }
                            request_response::Message::Response { request_id, response } => {
                                if let Some(reply) = pending_shards.remove(&request_id) {
                                    let _ = reply.send(Ok(response));
                                }
                            }
                        },

                        _ => {}
                    }
                }
            }
        }
    });

    Ok(SwarmHandle {
        tx,
        local_peer_id: handle_peer_id,
    })
}

fn handle_incoming_inference(
    config: &NodeConfig,
    hardware: &HardwareProfile,
    engine: &AdaptiveLlamaEngine,
    req: &InferenceRequest,
) -> InferenceResponse {
    if req.swarm_tag != config.swarm_mode.swarm_tag() {
        return InferenceResponse {
            request_id: req.request_id.clone(),
            ok: false,
            error: Some("Swarm key mismatch: unauthorized peer".to_string()),
            output_state: Vec::new(),
            compute_ms: 0,
        };
    }
    if !config
        .compute_budget
        .can_accept_work(hardware, hardware.cpu_idle_pct)
    {
        return InferenceResponse {
            request_id: req.request_id.clone(),
            ok: false,
            error: Some(format!(
                "Peer paused or CPU busy (idle {}% < floor {}%)",
                hardware.cpu_idle_pct, config.compute_budget.min_cpu_idle_pct
            )),
            output_state: Vec::new(),
            compute_ms: 0,
        };
    }
    match engine.execute_layers(req) {
        Ok((output_state, compute_ms)) => InferenceResponse {
            request_id: req.request_id.clone(),
            ok: true,
            error: None,
            output_state,
            compute_ms,
        },
        Err(e) => InferenceResponse {
            request_id: req.request_id.clone(),
            ok: false,
            error: Some(e.to_string()),
            output_state: Vec::new(),
            compute_ms: 0,
        },
    }
}

fn handle_incoming_shard_req(
    config: &NodeConfig,
    store: &LocalShardStore,
    req: &ShardChunkRequest,
) -> ShardChunkResponse {
    if req.swarm_tag != config.swarm_mode.swarm_tag() {
        return ShardChunkResponse {
            ok: false,
            error: Some("Swarm key mismatch".to_string()),
            data: Vec::new(),
            blake3_hex: String::new(),
        };
    }
    match store.get_chunk(&req.model_id, req.layer_index, req.chunk_index) {
        Some((hash, bytes)) => ShardChunkResponse {
            ok: true,
            error: None,
            data: bytes.to_vec(),
            blake3_hex: hash.to_string(),
        },
        None => ShardChunkResponse {
            ok: false,
            error: Some(format!(
                "Chunk {}:L{}#{} not found",
                req.model_id, req.layer_index, req.chunk_index
            )),
            data: Vec::new(),
            blake3_hex: String::new(),
        },
    }
}

fn advance_pipeline(
    swarm: &mut libp2p::Swarm<GpuSwarmBehaviour>,
    engine: &AdaptiveLlamaEngine,
    config: &NodeConfig,
    local_peer_str: &str,
    pending_pipelines: &mut HashMap<OutboundRequestId, PendingPipeline>,
    mut pending: PendingPipeline,
    mut current_state: Vec<u8>,
) {
    loop {
        if pending.current_hop_idx >= pending.hops.len() {
            let response_text = String::from_utf8_lossy(&current_state).to_string();
            let _ = pending.reply.send(Ok(PipelineRunResult {
                session_id: pending.session_id,
                model_id: pending.model_id,
                hops: pending.hops,
                response_text,
                total_ms: pending.started_at.elapsed().as_millis() as u64,
            }));
            return;
        }

        let hop = pending.hops[pending.current_hop_idx].clone();
        let req = InferenceRequest {
            request_id: Uuid::new_v4().to_string(),
            session_id: pending.session_id.clone(),
            swarm_tag: config.swarm_mode.swarm_tag(),
            model_id: pending.model_id.clone(),
            start_layer: hop.start_layer,
            end_layer: hop.end_layer,
            token_index: 0,
            hidden_state: current_state,
        };

        if hop.peer_id == local_peer_str {
            match engine.execute_layers(&req) {
                Ok((out, _)) => {
                    current_state = out;
                    pending.current_hop_idx += 1;
                    continue;
                }
                Err(e) => {
                    let _ = pending.reply.send(Err(e));
                    return;
                }
            }
        } else {
            match PeerId::from_str(&hop.peer_id) {
                Ok(pid) => {
                    let req_id = swarm.behaviour_mut().inference.send_request(&pid, req);
                    pending_pipelines.insert(req_id, pending);
                    return;
                }
                Err(e) => {
                    let _ = pending.reply.send(Err(anyhow!("Invalid hop peer id: {e}")));
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_adv(peer_id: &str) -> PeerAdvertisement {
        PeerAdvertisement {
            peer_id: peer_id.to_string(),
            nickname: "test".to_string(),
            swarm_tag: "test-tag".to_string(),
            model_id: "demo-llama-3-8b-q4".to_string(),
            start_layer: 0,
            end_layer: 15,
            total_layers: 32,
            device_kind: "CPU-Idle".to_string(),
            memory_mib: 1024,
            cpu_threads: 2,
            cpu_idle_pct: 90,
            estimated_tps: 10.0,
            backend: "cpu".to_string(),
            accepting_work: true,
            estimated_rtt_ms: Some(1),
        }
    }

    #[test]
    fn choose_least_covered_layers_handles_empty_single_and_uneven_swarms() {
        let local = "local-peer";
        let make_peer = |id: &str, start: u32, end: u32, accepting: bool| PeerAdvertisement {
            peer_id: id.to_string(),
            nickname: id.to_string(),
            swarm_tag: "test-tag".to_string(),
            model_id: "demo-llama-3-8b-q4".to_string(),
            start_layer: start,
            end_layer: end,
            total_layers: 24,
            device_kind: "CPU-Idle".to_string(),
            memory_mib: 2048,
            cpu_threads: 4,
            cpu_idle_pct: 80,
            estimated_tps: 10.0,
            backend: "cpu".to_string(),
            accepting_work: accepting,
            estimated_rtt_ms: Some(1),
        };

        // 1. Empty swarm: tie-break prefers lowest layer index (0..=11 for 1536 MiB = 12 layers)
        assert_eq!(
            choose_least_covered_layers("demo-llama-3-8b-q4", 24, &[], 1536, local),
            (0, 11)
        );

        // Local peer entry is ignored
        let peers_only_local = vec![make_peer(local, 0, 11, true)];
        assert_eq!(
            choose_least_covered_layers("demo-llama-3-8b-q4", 24, &peers_only_local, 1536, local),
            (0, 11)
        );

        // 2. One remote peer covering 0..=11 -> new peer picks 12..=23
        let peers_one = vec![make_peer("peer-a", 0, 11, true)];
        assert_eq!(
            choose_least_covered_layers("demo-llama-3-8b-q4", 24, &peers_one, 1536, local),
            (12, 23)
        );

        // 3. Two remote peers with uneven coverage:
        //    peer-a covers 0..=15, peer-b covers 0..=7 (so 0..=7 have cov 2, 8..=15 cov 1, 16..=23 cov 0)
        //    For an 8-layer budget (1024 MiB), least-covered window is 16..=23.
        let peers_two = vec![
            make_peer("peer-a", 0, 15, true),
            make_peer("peer-b", 0, 7, true),
            make_peer("peer-paused", 16, 23, false), // paused peer ignored
        ];
        assert_eq!(
            choose_least_covered_layers("demo-llama-3-8b-q4", 24, &peers_two, 1024, local),
            (16, 23)
        );
    }

    #[test]
    fn record_dial_failure_prunes_after_threshold_or_connection_refused() {
        let mut failures = HashMap::new();
        let p1 = PeerId::random();
        let p2 = PeerId::random();

        assert!(!record_dial_failure(&mut failures, p1, "timeout"));
        assert_eq!(failures.get(&p1), Some(&1));
        assert!(record_dial_failure(&mut failures, p1, "timeout"));
        assert!(!failures.contains_key(&p1));

        assert!(record_dial_failure(
            &mut failures,
            p2,
            "Transport error: Connection refused (os error 111)"
        ));
        assert!(!failures.contains_key(&p2));
    }

    #[test]
    fn find_stale_peers_skips_local_and_fresh_peers() {
        let now = Instant::now();
        let local = PeerId::random().to_string();
        let fresh = PeerId::random().to_string();
        let stale = PeerId::random().to_string();
        let unseen = PeerId::random().to_string();

        let mut known_peers = HashMap::new();
        known_peers.insert(local.clone(), dummy_adv(&local));
        known_peers.insert(fresh.clone(), dummy_adv(&fresh));
        known_peers.insert(stale.clone(), dummy_adv(&stale));
        known_peers.insert(unseen.clone(), dummy_adv(&unseen));

        let mut last_seen = HashMap::new();
        last_seen.insert(fresh.clone(), now - Duration::from_secs(10));
        last_seen.insert(stale.clone(), now - Duration::from_secs(46));

        let expired = find_stale_peers(&known_peers, &last_seen, &local, now, PEER_TTL);
        assert!(expired.contains(&stale));
        assert!(expired.contains(&unseen));
        assert!(!expired.contains(&fresh));
        assert!(!expired.contains(&local));
    }

    #[tokio::test]
    async fn prune_peer_removes_remote_from_kademlia_and_known_peers_but_keeps_local() {
        let mut swarm = libp2p::SwarmBuilder::with_new_identity()
            .with_tokio()
            .with_tcp(
                tcp::Config::default(),
                noise::Config::new,
                yamux::Config::default,
            )
            .unwrap()
            .with_relay_client(noise::Config::new, yamux::Config::default)
            .unwrap()
            .with_behaviour(|key, relay_client| {
                let local_peer_id = key.public().to_peer_id();
                let kad_cfg = kad::Config::new(StreamProtocol::new("/gpu-swarm/kad/test/1.0.0"));
                let store = kad::store::MemoryStore::new(local_peer_id);
                let mut kademlia = kad::Behaviour::with_config(local_peer_id, store, kad_cfg);
                kademlia.set_mode(Some(kad::Mode::Server));
                let identify = identify::Behaviour::new(identify::Config::new(
                    "/gpu-swarm/test/1.0.0".to_string(),
                    key.public(),
                ));
                let mdns = mdns::tokio::Behaviour::new(mdns::Config::default(), local_peer_id)
                    .expect("mDNS init");
                let dcutr = dcutr::Behaviour::new(local_peer_id);
                let autonat = autonat::Behaviour::new(local_peer_id, autonat::Config::default());
                let inference = request_response::cbor::Behaviour::new(
                    [(
                        StreamProtocol::new("/gpu-swarm/inference/1.0.0"),
                        ProtocolSupport::Full,
                    )],
                    request_response::Config::default(),
                );
                let shards = request_response::cbor::Behaviour::new(
                    [(
                        StreamProtocol::new("/gpu-swarm/shards/1.0.0"),
                        ProtocolSupport::Full,
                    )],
                    request_response::Config::default(),
                );
                Ok(GpuSwarmBehaviour {
                    kademlia,
                    identify,
                    mdns,
                    relay_client,
                    dcutr,
                    autonat,
                    inference,
                    shards,
                })
            })
            .unwrap()
            .build();

        let local_peer_id = *swarm.local_peer_id();
        let local_peer_str = local_peer_id.to_string();
        let remote_peer_id = PeerId::random();
        let remote_peer_str = remote_peer_id.to_string();
        let remote_addr: Multiaddr = format!("/ip4/127.0.0.1/tcp/40001/p2p/{remote_peer_id}")
            .parse()
            .unwrap();

        swarm
            .behaviour_mut()
            .kademlia
            .add_address(&remote_peer_id, remote_addr);

        let mut known_peers = HashMap::new();
        known_peers.insert(local_peer_str.clone(), dummy_adv(&local_peer_str));
        known_peers.insert(remote_peer_str.clone(), dummy_adv(&remote_peer_str));

        let mut peer_last_seen = HashMap::new();
        peer_last_seen.insert(remote_peer_str.clone(), Instant::now());

        let mut dial_failures = HashMap::new();
        dial_failures.insert(remote_peer_id, 1);

        // Local peer must never be removed
        prune_peer(
            &mut swarm,
            &mut known_peers,
            &mut peer_last_seen,
            &mut dial_failures,
            &local_peer_str,
            &local_peer_id,
        );
        assert!(known_peers.contains_key(&local_peer_str));

        // Remote peer must be removed from Kademlia and all tracking maps
        prune_peer(
            &mut swarm,
            &mut known_peers,
            &mut peer_last_seen,
            &mut dial_failures,
            &local_peer_str,
            &remote_peer_id,
        );
        assert!(!known_peers.contains_key(&remote_peer_str));
        assert!(!peer_last_seen.contains_key(&remote_peer_str));
        assert!(!dial_failures.contains_key(&remote_peer_id));
        let still_in_kad = swarm
            .behaviour_mut()
            .kademlia
            .kbuckets()
            .any(|bucket| bucket.iter().any(|entry| *entry.node.key.preimage() == remote_peer_id));
        assert!(!still_in_kad);
    }
}
