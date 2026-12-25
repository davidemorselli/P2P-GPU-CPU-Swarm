use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Default chunk size for BitTorrent-style model shard transfers (256 KiB).
pub const DEFAULT_CHUNK_SIZE: usize = 256 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkMeta {
    pub chunk_index: u32,
    pub size_bytes: usize,
    pub blake3_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerShardMeta {
    pub layer_index: u32,
    pub total_bytes: usize,
    pub chunks: Vec<ChunkMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelShardManifest {
    pub model_id: String,
    pub total_layers: u32,
    pub chunk_size: usize,
    pub layers: Vec<LayerShardMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalShardStatus {
    pub model_id: String,
    pub layer_index: u32,
    pub chunks_present: usize,
    pub chunks_total: usize,
    pub total_bytes: usize,
}

/// Content-addressed local store for model shard chunks (verified via BLAKE3).
#[derive(Debug, Default)]
pub struct LocalShardStore {
    root_dir: PathBuf,
    /// In-memory index: (model_id, layer_index, chunk_index) -> (blake3_hex, bytes)
    chunks: HashMap<(String, u32, u32), (String, Vec<u8>)>,
    manifests: HashMap<String, ModelShardManifest>,
}

impl LocalShardStore {
    pub fn new(root_dir: impl AsRef<Path>) -> Self {
        Self {
            root_dir: root_dir.as_ref().to_path_buf(),
            chunks: HashMap::new(),
            manifests: HashMap::new(),
        }
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn model_dir(&self, model_id: &str) -> Result<PathBuf> {
        if model_id.is_empty() || model_id == "." || model_id == ".." {
            return Err(anyhow!("invalid model_id for shard storage: {model_id:?}"));
        }
        let safe: String = model_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        if safe.is_empty() || safe == "." || safe == ".." || safe.contains("..") {
            return Err(anyhow!("invalid sanitized model_id for shard storage: {model_id:?}"));
        }
        let path = self.root_dir.join(&safe);
        if path.parent() != Some(self.root_dir.as_path()) {
            return Err(anyhow!("model shard path escapes root_dir: {model_id:?}"));
        }
        Ok(path)
    }

    pub fn layer_dir(&self, model_id: &str, layer_index: u32) -> Result<PathBuf> {
        Ok(self
            .model_dir(model_id)?
            .join(format!("layer_{layer_index:04}")))
    }

    pub fn set_manifest(&mut self, manifest: ModelShardManifest) {
        self.manifests.insert(manifest.model_id.clone(), manifest);
    }

    pub fn get_manifest(&self, model_id: &str) -> Option<&ModelShardManifest> {
        self.manifests.get(model_id)
    }

    pub fn total_bytes_stored(&self) -> usize {
        self.chunks.values().map(|(_, d)| d.len()).sum()
    }

    pub fn total_chunks_stored(&self) -> usize {
        self.chunks.len()
    }

    /// Reads real sliced layer bytes from disk, ingests them into BLAKE3-verified chunks,
    /// and optionally persists the chunk files under `root_dir`.
    pub fn ingest_layer_file(
        &mut self,
        model_id: &str,
        layer_index: u32,
        path: impl AsRef<Path>,
        chunk_size: usize,
        persist: bool,
    ) -> Result<LayerShardMeta> {
        let data = fs::read(path.as_ref())
            .with_context(|| format!("failed to read layer file {}", path.as_ref().display()))?;
        let meta = self.ingest_layer_bytes(model_id, layer_index, &data, chunk_size);
        if persist {
            self.persist_layer_chunks(model_id, layer_index)?;
        }
        Ok(meta)
    }

    /// Persists all in-memory chunks for `(model_id, layer_index)` to disk along with `meta.json`.
    pub fn persist_layer_chunks(&self, model_id: &str, layer_index: u32) -> Result<usize> {
        let mut entries: Vec<(u32, &str, &[u8])> = self
            .chunks
            .iter()
            .filter_map(|((m, l, c), (hash, bytes))| {
                if m == model_id && *l == layer_index {
                    Some((*c, hash.as_str(), bytes.as_slice()))
                } else {
                    None
                }
            })
            .collect();
        if entries.is_empty() {
            return Err(anyhow!(
                "no chunks found in memory for {model_id} layer {layer_index}"
            ));
        }
        entries.sort_by_key(|(idx, _, _)| *idx);

        let dir = self.layer_dir(model_id, layer_index)?;
        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create shard dir {}", dir.display()))?;

        let mut chunk_metas = Vec::with_capacity(entries.len());
        let mut total_bytes = 0usize;
        for (idx, hash, bytes) in &entries {
            let chunk_path = dir.join(format!("chunk_{idx:06}.bin"));
            fs::write(&chunk_path, bytes)
                .with_context(|| format!("failed to write chunk {}", chunk_path.display()))?;
            total_bytes = total_bytes.saturating_add(bytes.len());
            chunk_metas.push(ChunkMeta {
                chunk_index: *idx,
                size_bytes: bytes.len(),
                blake3_hex: (*hash).to_string(),
            });
        }

        let meta = LayerShardMeta {
            layer_index,
            total_bytes,
            chunks: chunk_metas,
        };
        let meta_path = dir.join("meta.json");
        fs::write(&meta_path, serde_json::to_vec_pretty(&meta)?)
            .with_context(|| format!("failed to write layer meta {}", meta_path.display()))?;

        Ok(entries.len())
    }

    /// Loads and BLAKE3-verifies all persisted chunks for `(model_id, layer_index)` from disk.
    pub fn load_layer_chunks(&mut self, model_id: &str, layer_index: u32) -> Result<LayerShardMeta> {
        let dir = self.layer_dir(model_id, layer_index)?;
        let meta_path = dir.join("meta.json");
        let meta_bytes = fs::read(&meta_path)
            .with_context(|| format!("failed to read layer meta {}", meta_path.display()))?;
        let meta: LayerShardMeta = serde_json::from_slice(&meta_bytes)
            .with_context(|| format!("failed to parse layer meta {}", meta_path.display()))?;

        for c in &meta.chunks {
            let chunk_path = dir.join(format!("chunk_{:06}.bin", c.chunk_index));
            let data = fs::read(&chunk_path)
                .with_context(|| format!("failed to read chunk {}", chunk_path.display()))?;
            if data.len() != c.size_bytes {
                return Err(anyhow!(
                    "chunk size mismatch for {model_id} L{layer_index}#{}: expected {} bytes, got {}",
                    c.chunk_index,
                    c.size_bytes,
                    data.len()
                ));
            }
            self.put_verified_chunk(model_id, layer_index, c.chunk_index, &c.blake3_hex, data)?;
        }

        Ok(meta)
    }

    /// Persists the `ModelShardManifest` for `model_id` as `manifest.json` under `root_dir`.
    pub fn persist_manifest(&self, model_id: &str) -> Result<PathBuf> {
        let manifest = self
            .manifests
            .get(model_id)
            .ok_or_else(|| anyhow!("no manifest found for {model_id}"))?;
        let dir = self.model_dir(model_id)?;
        fs::create_dir_all(&dir)?;
        let path = dir.join("manifest.json");
        fs::write(&path, serde_json::to_vec_pretty(manifest)?)
            .with_context(|| format!("failed to write manifest {}", path.display()))?;
        Ok(path)
    }

    /// Loads `manifest.json` for `model_id` from disk and registers it in memory.
    pub fn load_manifest(&mut self, model_id: &str) -> Result<ModelShardManifest> {
        let path = self.model_dir(model_id)?.join("manifest.json");
        let raw = fs::read(&path)
            .with_context(|| format!("failed to read manifest {}", path.display()))?;
        let manifest: ModelShardManifest = serde_json::from_slice(&raw)
            .with_context(|| format!("failed to parse manifest {}", path.display()))?;
        self.manifests.insert(manifest.model_id.clone(), manifest.clone());
        Ok(manifest)
    }

    /// Splits a raw layer buffer into BLAKE3-hashed chunks and stores them locally.
    pub fn ingest_layer_bytes(
        &mut self,
        model_id: &str,
        layer_index: u32,
        data: &[u8],
        chunk_size: usize,
    ) -> LayerShardMeta {
        let mut chunk_metas = Vec::new();
        for (idx, slice) in data.chunks(chunk_size.max(1)).enumerate() {
            let hash = blake3::hash(slice).to_hex().to_string();
            self.chunks.insert(
                (model_id.to_string(), layer_index, idx as u32),
                (hash.clone(), slice.to_vec()),
            );
            chunk_metas.push(ChunkMeta {
                chunk_index: idx as u32,
                size_bytes: slice.len(),
                blake3_hex: hash,
            });
        }
        LayerShardMeta {
            layer_index,
            total_bytes: data.len(),
            chunks: chunk_metas,
        }
    }

    /// Stores a chunk received from a remote peer after verifying its BLAKE3 digest.
    pub fn put_verified_chunk(
        &mut self,
        model_id: &str,
        layer_index: u32,
        chunk_index: u32,
        expected_blake3_hex: &str,
        data: Vec<u8>,
    ) -> Result<()> {
        let actual = blake3::hash(&data).to_hex().to_string();
        if actual != expected_blake3_hex {
            return Err(anyhow!(
                "BLAKE3 hash mismatch for {model_id} L{layer_index}#{chunk_index}: expected {expected_blake3_hex}, got {actual}"
            ));
        }
        self.chunks.insert(
            (model_id.to_string(), layer_index, chunk_index),
            (actual, data),
        );
        Ok(())
    }

    /// Fetches a local chunk if present.
    pub fn get_chunk(
        &self,
        model_id: &str,
        layer_index: u32,
        chunk_index: u32,
    ) -> Option<(&str, &[u8])> {
        self.chunks
            .get(&(model_id.to_string(), layer_index, chunk_index))
            .map(|(h, d)| (h.as_str(), d.as_slice()))
    }

    /// Seeds deterministic synthetic shard chunks for a hosted layer range so P2P transfer can be tested immediately.
    pub fn seed_demo_shards(&mut self, model_id: &str, start_layer: u32, end_layer: u32, total_layers: u32) {
        let mut layers = Vec::new();
        for layer_idx in start_layer..=end_layer {
            let payload = format!("GGUF-STUB-WEIGHTS::{model_id}::layer={layer_idx:03}")
                .repeat(64)
                .into_bytes();
            let meta = self.ingest_layer_bytes(model_id, layer_idx, &payload, 1024);
            layers.push(meta);
        }
        self.manifests.insert(
            model_id.to_string(),
            ModelShardManifest {
                model_id: model_id.to_string(),
                total_layers,
                chunk_size: 1024,
                layers,
            },
        );
    }

    /// Summarizes locally hosted shards for the desktop UI.
    pub fn list_status(&self) -> Vec<LocalShardStatus> {
        let mut out = Vec::new();
        for manifest in self.manifests.values() {
            for layer in &manifest.layers {
                let present = layer
                    .chunks
                    .iter()
                    .filter(|c| {
                        self.chunks
                            .contains_key(&(manifest.model_id.clone(), layer.layer_index, c.chunk_index))
                    })
                    .count();
                out.push(LocalShardStatus {
                    model_id: manifest.model_id.clone(),
                    layer_index: layer.layer_index,
                    chunks_present: present,
                    chunks_total: layer.chunks.len(),
                    total_bytes: layer.total_bytes,
                });
            }
        }
        out.sort_by_key(|s| s.layer_index);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_blake3_chunks() {
        let mut store = LocalShardStore::new(".tmp-shards");
        let meta = store.ingest_layer_bytes("llama-test", 0, b"hello-gpu-swarm-weights", 8);
        assert_eq!(meta.chunks.len(), 3);

        let first = &meta.chunks[0];
        let (hash, bytes) = store.get_chunk("llama-test", 0, 0).unwrap();
        assert_eq!(hash, first.blake3_hex);
        assert_eq!(bytes, b"hello-gp");

        let mut peer_store = LocalShardStore::new(".tmp-shards-2");
        peer_store
            .put_verified_chunk("llama-test", 0, 0, hash, bytes.to_vec())
            .unwrap();
        assert!(peer_store
            .put_verified_chunk("llama-test", 0, 0, hash, b"corrupted".to_vec())
            .is_err());
    }

    #[test]
    fn persists_and_loads_verified_chunks_from_disk() {
        use std::time::{SystemTime, UNIX_EPOCH};
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("gpu-swarm-shards-disk-{nanos}"));
        let raw_path = root.join("layer0.bin");
        fs::create_dir_all(&root).unwrap();
        let payload = vec![0x42u8; 5000];
        fs::write(&raw_path, &payload).unwrap();

        let mut store = LocalShardStore::new(&root);
        let meta = store
            .ingest_layer_file("qwen2.5:0.5b", 0, &raw_path, 2048, true)
            .unwrap();
        assert_eq!(meta.total_bytes, 5000);
        assert_eq!(meta.chunks.len(), 3);
        assert_eq!(store.total_bytes_stored(), 5000);
        assert_eq!(store.total_chunks_stored(), 3);

        let mut reloaded = LocalShardStore::new(&root);
        let reloaded_meta = reloaded.load_layer_chunks("qwen2.5:0.5b", 0).unwrap();
        assert_eq!(reloaded_meta.total_bytes, 5000);
        assert_eq!(reloaded.total_chunks_stored(), 3);

        // Corrupt a persisted chunk and confirm verification rejects it.
        let chunk_file = reloaded
            .layer_dir("qwen2.5:0.5b", 0)
            .unwrap()
            .join("chunk_000000.bin");
        let mut bad = fs::read(&chunk_file).unwrap();
        bad[0] ^= 0xff;
        fs::write(&chunk_file, &bad).unwrap();

        let mut bad_reload = LocalShardStore::new(&root);
        assert!(bad_reload.load_layer_chunks("qwen2.5:0.5b", 0).is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn model_dir_rejects_path_traversal() {
        let store = LocalShardStore::new("/tmp/gpu-swarm-shards");
        assert!(store.model_dir("").is_err());
        assert!(store.model_dir(".").is_err());
        assert!(store.model_dir("..").is_err());
        assert!(store.model_dir("../etc").is_err());
        assert!(store.model_dir("a..b").is_err());
        assert!(store.layer_dir("..", 0).is_err());
        let ok = store.model_dir("qwen2.5:0.5b").unwrap();
        assert_eq!(ok, PathBuf::from("/tmp/gpu-swarm-shards/qwen2.5_0.5b"));
    }
}
