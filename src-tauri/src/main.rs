#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use swarm_core::{
    discover_ollama_gguf_models, spawn_node, ComputeBudget, NodeConfig, NodeSnapshot,
    PipelineRunResult, ShardSyncReport, SwarmHandle, SwarmMode,
};
use tauri::State;

struct AppState {
    swarm: SwarmHandle,
}

#[tauri::command]
async fn get_snapshot(state: State<'_, AppState>) -> Result<NodeSnapshot, String> {
    state.swarm.get_snapshot().await.map_err(|e| e.to_string())
}

#[tauri::command]
async fn dial_peer(addr: String, state: State<'_, AppState>) -> Result<(), String> {
    state.swarm.dial_peer(addr).await.map_err(|e| e.to_string())
}

#[tauri::command]
async fn update_compute_budget(
    budget: ComputeBudget,
    state: State<'_, AppState>,
) -> Result<(), String> {
    state
        .swarm
        .update_compute_budget(budget)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn switch_swarm_mode(mode: SwarmMode, state: State<'_, AppState>) -> Result<(), String> {
    state
        .swarm
        .switch_swarm_mode(mode)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn select_model(
    model_id: String,
    gguf_path: Option<String>,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let validated_path = match gguf_path {
        Some(p) => {
            let candidate = std::fs::canonicalize(&p)
                .map_err(|_| "Invalid or inaccessible model path".to_string())?;
            let allowed = discover_ollama_gguf_models()
                .into_iter()
                .filter_map(|m| std::fs::canonicalize(&m.path).ok())
                .any(|known| known == candidate);
            if !allowed {
                return Err(
                    "Model path is not in the discovered local Ollama models allowlist".to_string(),
                );
            }
            Some(candidate.to_string_lossy().into_owned())
        }
        None => None,
    };
    state
        .swarm
        .select_model(model_id, validated_path)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn sync_layer_from_peer(
    peer_id: String,
    model_id: String,
    layer_index: u32,
    state: State<'_, AppState>,
) -> Result<ShardSyncReport, String> {
    if layer_index > 1024 {
        return Err("layer_index exceeds maximum allowed value (1024)".to_string());
    }
    state
        .swarm
        .sync_layer_from_peer(peer_id, model_id, layer_index)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn send_chat_prompt(
    prompt: String,
    state: State<'_, AppState>,
) -> Result<PipelineRunResult, String> {
    if prompt.len() > 65_536 {
        return Err("Prompt exceeds maximum allowed length (65536 bytes)".to_string());
    }
    state
        .swarm
        .run_inference(prompt)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn get_autostart_status() -> bool {
    swarm_core::autostart::is_background_service_installed()
}

#[tauri::command]
fn set_autostart_enabled(enabled: bool) -> Result<String, String> {
    if enabled {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        swarm_core::autostart::install_background_service(&exe, &[]).map_err(|e| e.to_string())
    } else {
        swarm_core::autostart::uninstall_background_service().map_err(|e| e.to_string())
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let mut cfg = NodeConfig::default();
    // Auto-select qwen2.5:0.5b (or smallest Ollama GGUF model) if available on this machine
    let ollama_models = discover_ollama_gguf_models();
    if let Some(preferred) = ollama_models
        .iter()
        .find(|m| m.model_id == "qwen2.5:0.5b")
        .or_else(|| ollama_models.first())
    {
        cfg.model_id = preferred.model_id.clone();
        cfg.gguf_model_path = Some(preferred.path.clone());
    }

    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let swarm = rt
        .block_on(async { spawn_node(cfg) })
        .expect("spawn P2P swarm node");

    tauri::Builder::default()
        .manage(AppState { swarm })
        .invoke_handler(tauri::generate_handler![
            get_snapshot,
            dial_peer,
            update_compute_budget,
            switch_swarm_mode,
            select_model,
            sync_layer_from_peer,
            send_chat_prompt,
            get_autostart_status,
            set_autostart_enabled,
        ])
        .run(tauri::generate_context!())
        .expect("error while running GPU-Swarm desktop app");
}
