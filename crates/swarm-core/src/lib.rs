pub mod autostart;
pub mod config;
pub mod gguf_slicer;
pub mod hardware;
pub mod llama;
pub mod network;
pub mod pipeline;
pub mod protocol;
pub mod shards;

pub use autostart::{
    install_background_service, is_background_service_installed, uninstall_background_service,
};
pub use config::{ComputeBudget, ComputeMode, NodeConfig, SwarmMode};
pub use gguf_slicer::{
    parse_gguf_file, slice_layers_into_store, GgufFileInfo, GgufLayerSummary, GgufTensorInfo,
    LayerSliceReport,
};
pub use hardware::HardwareProfile;
pub use llama::{discover_ollama_gguf_models, AdaptiveLlamaEngine, LocalGgufModel};
pub use network::{spawn_node, NodeSnapshot, ShardSyncReport, SwarmHandle};
pub use pipeline::{PipelineHop, PipelineRunResult};
pub use protocol::{PeerAdvertisement, ShardChunkRequest, ShardChunkResponse};
pub use shards::{LocalShardStatus, LocalShardStore};
