use std::time::Duration;
use swarm_core::{spawn_node, NodeConfig, SwarmMode};

#[tokio::test]
async fn two_peer_live_pipeline_and_blake3_shard_sync() {
    let swarm_mode = SwarmMode::Private {
        swarm_key: "integration-test-key".to_string(),
    };

    // Peer A: hosts layers 0..=15
    let mut cfg_a = NodeConfig::default();
    cfg_a.nickname = "peer-a".to_string();
    cfg_a.listen_addr = "/ip4/127.0.0.1/tcp/0".to_string();
    cfg_a.swarm_mode = swarm_mode.clone();
    cfg_a.layer_range = (0, 15);
    cfg_a.total_layers = 32;
    cfg_a.compute_budget.min_cpu_idle_pct = 0; // ensure test doesn't flake under CI load

    let peer_a = spawn_node(cfg_a).expect("spawn peer A");

    // Wait for Peer A to bind a loopback TCP port
    let mut addr_a = None;
    for _ in 0..20 {
        let snap = peer_a.get_snapshot().await.unwrap();
        if let Some(a) = snap.listen_addrs.into_iter().find(|s| s.contains("127.0.0.1")) {
            addr_a = Some(a);
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let addr_a = addr_a.expect("Peer A should expose a loopback listen address");

    // Peer B: hosts layers 16..=31 and dials Peer A
    let mut cfg_b = NodeConfig::default();
    cfg_b.nickname = "peer-b".to_string();
    cfg_b.listen_addr = "/ip4/127.0.0.1/tcp/0".to_string();
    cfg_b.swarm_mode = swarm_mode;
    cfg_b.layer_range = (16, 31);
    cfg_b.total_layers = 32;
    cfg_b.bootstrap_peers = vec![addr_a];
    cfg_b.compute_budget.min_cpu_idle_pct = 0;

    let peer_b = spawn_node(cfg_b).expect("spawn peer B");

    // Wait for DHT peer discovery between Peer A and Peer B
    let mut discovered = false;
    for _ in 0..40 {
        let snap_b = peer_b.get_snapshot().await.unwrap();
        if snap_b.peers.iter().any(|p| p.peer_id == peer_a.local_peer_id) {
            discovered = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
    assert!(discovered, "Peer B should discover Peer A via Kademlia DHT");

    // 1. Run a real 2-hop distributed inference initiated by Peer B:
    //    Peer B -> remote Peer A (L0..=15) -> local Peer B (L16..=31)
    let result = peer_b
        .run_inference("Hello P2P GPU/CPU swarm!".to_string())
        .await
        .expect("2-hop distributed pipeline should succeed");

    assert_eq!(result.hops.len(), 2);
    assert_eq!(result.hops[0].nickname, "peer-a");
    assert_eq!(result.hops[0].start_layer, 0);
    assert_eq!(result.hops[0].end_layer, 15);
    assert_eq!(result.hops[1].nickname, "peer-b");
    assert_eq!(result.hops[1].start_layer, 16);
    assert_eq!(result.hops[1].end_layer, 31);
    assert!(result.response_text.contains("peer-a"));
    assert!(result.response_text.contains("peer-b"));

    // 2. Pull Layer 0 chunks from Peer A to Peer B over libp2p with BLAKE3 verification
    let sync_report = peer_b
        .sync_layer_from_peer(
            peer_a.local_peer_id.clone(),
            "demo-llama-3-8b-q4".to_string(),
            0,
        )
        .await
        .expect("P2P BLAKE3 shard sync should succeed");

    assert!(sync_report.chunks_verified >= 1);
    assert!(sync_report.total_bytes > 0);
}
