use anyhow::Result;
use std::env;
use std::time::Duration;
use swarm_core::{
    install_background_service, is_background_service_installed, spawn_node,
    uninstall_background_service, ComputeMode, NodeConfig, SwarmMode,
};
use tracing::info;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let args: Vec<String> = env::args().collect();

    if args.iter().any(|a| a == "--service-status") {
        let installed = is_background_service_installed();
        println!(
            "Background service status: {}",
            if installed { "installed" } else { "not installed" }
        );
        return Ok(());
    }

    if args.iter().any(|a| a == "--uninstall-service") {
        let msg = uninstall_background_service()?;
        println!("{msg}");
        return Ok(());
    }

    if args.iter().any(|a| a == "--install-service") {
        let exe = env::current_exe()?;
        let service_args: Vec<String> = args
            .iter()
            .skip(1)
            .filter(|a| {
                a.as_str() != "--install-service"
                    && a.as_str() != "--uninstall-service"
                    && a.as_str() != "--service-status"
            })
            .cloned()
            .collect();
        let msg = install_background_service(&exe, &service_args)?;
        println!("{msg}");
        return Ok(());
    }

    let mut cfg = NodeConfig::default();
    let mut prompt: Option<String> = None;
    let mut auto_layers = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--name" if i + 1 < args.len() => {
                cfg.nickname = args[i + 1].clone();
                i += 2;
            }
            "--layers" if i + 1 < args.len() => {
                if let Some((a, b)) = args[i + 1].split_once('-') {
                    cfg.layer_range = (a.parse()?, b.parse()?);
                }
                i += 2;
            }
            "--auto-layers" => {
                auto_layers = true;
                i += 1;
            }
            "--total" if i + 1 < args.len() => {
                cfg.total_layers = args[i + 1].parse()?;
                i += 2;
            }
            "--cpu-only" => {
                cfg.compute_budget.compute_mode = ComputeMode::CpuIdleOnly;
                i += 1;
            }
            "--cpu-threads" if i + 1 < args.len() => {
                cfg.compute_budget.max_cpu_threads = args[i + 1].parse()?;
                i += 2;
            }
            "--public" => {
                cfg.swarm_mode = SwarmMode::Public;
                i += 1;
            }
            "--swarm-key" if i + 1 < args.len() => {
                cfg.swarm_mode = SwarmMode::Private {
                    swarm_key: args[i + 1].clone(),
                };
                i += 2;
            }
            "--dial" if i + 1 < args.len() => {
                cfg.bootstrap_peers.push(args[i + 1].clone());
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                let port: u16 = args[i + 1].parse()?;
                cfg.listen_addr = format!("/ip4/0.0.0.0/tcp/{port}");
                i += 2;
            }
            "--relay-server" => {
                cfg.relay_server = true;
                i += 1;
            }
            "--prompt" if i + 1 < args.len() => {
                prompt = Some(args[i + 1].clone());
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let handle = spawn_node(cfg)?;
    info!("Started GPU-Swarm node with PeerId: {}", handle.local_peer_id);

    tokio::time::sleep(Duration::from_secs(2)).await;
    let snap = handle.get_snapshot().await?;
    info!(
        "Compute mode: {} | CPU cores: {} | CPU idle: {}% | Accepting work: {}",
        snap.effective_device, snap.hardware.cpu_cores, snap.hardware.cpu_idle_pct, snap.accepting_work
    );
    info!("Listening addresses: {:?}", snap.listen_addrs);

    if auto_layers {
        info!("Waiting 3s for DHT peer discovery before auto-assigning layers...");
        tokio::time::sleep(Duration::from_secs(3)).await;
        match handle.auto_assign_layers().await {
            Ok((start, end)) => {
                info!(
                    "Auto-assigned least-covered layer range: {}..={}",
                    start, end
                );
            }
            Err(e) => {
                eprintln!("Auto-assign layers failed: {e}");
            }
        }
    }

    if let Some(p) = prompt {
        info!("Waiting 3s for DHT peer discovery before running pipeline...");
        tokio::time::sleep(Duration::from_secs(3)).await;
        match handle.run_inference(p).await {
            Ok(res) => {
                println!("\n=== Pipeline Result ({} ms) ===", res.total_ms);
                for hop in &res.hops {
                    println!(
                        "  Hop: {} [{}] (L{}..={})",
                        hop.nickname, hop.device_kind, hop.start_layer, hop.end_layer
                    );
                }
                println!("\n{}\n", res.response_text);
            }
            Err(e) => {
                eprintln!("Pipeline failed: {e}");
            }
        }
    }

    info!("Node running. Press Ctrl+C to exit.");
    tokio::signal::ctrl_c().await?;
    Ok(())
}
