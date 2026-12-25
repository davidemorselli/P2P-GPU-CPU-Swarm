use crate::shards::{LayerShardMeta, LocalShardStore, ModelShardManifest};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

// GGUF metadata value types (from ggml/include/gguf.h)
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub type_name: String,
    /// Offset relative to `data_offset`.
    pub relative_offset: u64,
    /// Absolute byte offset in the `.gguf` file.
    pub file_offset: u64,
    /// Computed tensor byte length.
    pub size_bytes: u64,
    /// Transformer block index parsed from `blk.<N>.*`, if applicable.
    pub layer_index: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufLayerSummary {
    pub layer_index: u32,
    pub tensor_count: usize,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufFileInfo {
    pub path: PathBuf,
    pub version: u32,
    pub architecture: Option<String>,
    pub block_count: u32,
    pub alignment: u64,
    pub header_end_offset: u64,
    pub data_offset: u64,
    pub file_size_bytes: u64,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub tensors: Vec<GgufTensorInfo>,
    pub embedding_tensors: Vec<String>,
    pub output_tensors: Vec<String>,
    pub non_layer_bytes: u64,
    pub layers: Vec<GgufLayerSummary>,
}

impl GgufFileInfo {
    /// Total tensor bytes across all layers in `start_layer..=end_layer`.
    pub fn layer_range_bytes(&self, start_layer: u32, end_layer: u32) -> u64 {
        self.layers
            .iter()
            .filter(|l| l.layer_index >= start_layer && l.layer_index <= end_layer)
            .map(|l| l.total_bytes)
            .sum()
    }

    /// Returns tensors belonging to the specified transformer block.
    pub fn tensors_for_layer(&self, layer_index: u32) -> Vec<&GgufTensorInfo> {
        self.tensors
            .iter()
            .filter(|t| t.layer_index == Some(layer_index))
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerSliceReport {
    pub model_id: String,
    pub source_path: PathBuf,
    pub start_layer: u32,
    pub end_layer: u32,
    pub total_layers: u32,
    pub include_embeddings: bool,
    pub include_output: bool,
    pub tensors_sliced: usize,
    pub bytes_sliced: u64,
    pub chunks_written: usize,
    pub persisted_to_disk: bool,
    pub manifest_path: Option<PathBuf>,
}

/// Maps a `ggml_type` numeric ID to its canonical name.
pub fn ggml_type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "NVFP4",
        _ => "UNKNOWN",
    }
}

/// Returns `(block_size_elements, block_size_bytes)` for standard `ggml_type` IDs.
pub fn ggml_type_block_info(t: u32) -> Option<(u64, u64)> {
    Some(match t {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0: fp16 + 16 bytes
        3 => (32, 20),    // Q4_1: 2*fp16 + 16 bytes
        6 => (32, 22),    // Q5_0: fp16 + 4 + 16 bytes
        7 => (32, 24),    // Q5_1: 2*fp16 + 4 + 16 bytes
        8 => (32, 34),    // Q8_0: fp16 + 32 bytes
        9 => (32, 36),    // Q8_1: 2*fp16 + 32 bytes
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        28 => (1, 8),     // F64
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        34 => (256, 54),  // TQ1_0
        35 => (256, 66),  // TQ2_0
        39 => (32, 17),   // MXFP4
        40 => (64, 36),   // NVFP4
        _ => return None,
    })
}

/// Parses the transformer layer index from a tensor name like `blk.12.attn_q.weight`.
pub fn parse_layer_index(tensor_name: &str) -> Option<u32> {
    let rest = tensor_name.strip_prefix("blk.")?;
    let idx_str = rest.split('.').next()?;
    idx_str.parse::<u32>().ok()
}

fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        return value;
    }
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value + (alignment - rem)
    }
}

fn is_embedding_tensor(name: &str) -> bool {
    matches!(
        name,
        "token_embd.weight" | "token_types.weight" | "position_embd.weight"
    ) || name.contains("tok_embd")
}

fn is_output_tensor(name: &str) -> bool {
    matches!(name, "output_norm.weight" | "output_norm.bias" | "output.weight")
        || name.starts_with("output.")
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    if len > 16 * 1024 * 1024 {
        bail!("GGUF string length unexpectedly large: {len}");
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).context("invalid UTF-8 in GGUF string")
}

fn skip_string<R: Read + Seek>(r: &mut R) -> Result<()> {
    let len = read_u64(r)?;
    r.seek(SeekFrom::Current(len as i64))?;
    Ok(())
}

fn scalar_byte_size(val_type: u32) -> Option<u64> {
    Some(match val_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => 1,
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => 2,
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => 4,
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => 8,
        _ => return None,
    })
}

fn skip_kv_value<R: Read + Seek>(r: &mut R, val_type: u32) -> Result<()> {
    if let Some(sz) = scalar_byte_size(val_type) {
        r.seek(SeekFrom::Current(sz as i64))?;
        return Ok(());
    }
    match val_type {
        GGUF_TYPE_STRING => skip_string(r),
        GGUF_TYPE_ARRAY => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if let Some(sz) = scalar_byte_size(elem_type) {
                let total = sz
                    .checked_mul(count)
                    .ok_or_else(|| anyhow!("GGUF array byte length overflow"))?;
                r.seek(SeekFrom::Current(total as i64))?;
            } else {
                for _ in 0..count {
                    skip_kv_value(r, elem_type)?;
                }
            }
            Ok(())
        }
        other => bail!("unsupported GGUF KV value type: {other}"),
    }
}

fn read_kv_as_u64<R: Read + Seek>(r: &mut R, val_type: u32) -> Result<Option<u64>> {
    match val_type {
        GGUF_TYPE_UINT8 => Ok(Some(read_u8(r)? as u64)),
        GGUF_TYPE_INT8 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(Some((b[0] as i8).max(0) as u64))
        }
        GGUF_TYPE_UINT16 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(u16::from_le_bytes(b) as u64))
        }
        GGUF_TYPE_INT16 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(i16::from_le_bytes(b).max(0) as u64))
        }
        GGUF_TYPE_UINT32 => Ok(Some(read_u32(r)? as u64)),
        GGUF_TYPE_INT32 => Ok(Some(read_i32(r)?.max(0) as u64)),
        GGUF_TYPE_UINT64 => Ok(Some(read_u64(r)?)),
        GGUF_TYPE_INT64 => Ok(Some(read_i64(r)?.max(0) as u64)),
        _ => {
            skip_kv_value(r, val_type)?;
            Ok(None)
        }
    }
}

/// Parses a GGUF v2/v3 file's header, KV metadata, and tensor table without loading tensor weights.
pub fn parse_gguf_file(path: impl AsRef<Path>) -> Result<GgufFileInfo> {
    let path = path.as_ref().to_path_buf();
    let file = File::open(&path)
        .with_context(|| format!("failed to open GGUF file {}", path.display()))?;
    let file_size_bytes = file.metadata()?.len();
    let mut reader = BufReader::new(file);

    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        bail!("invalid GGUF magic bytes in {}", path.display());
    }

    let version = read_u32(&mut reader)?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version {version} in {}", path.display());
    }

    let tensor_count = read_u64(&mut reader)?;
    let kv_count = read_u64(&mut reader)?;

    let mut architecture: Option<String> = None;
    let mut alignment: u64 = GGUF_DEFAULT_ALIGNMENT;
    let mut block_count_kvs: Vec<(String, u64)> = Vec::new();

    for _ in 0..kv_count {
        let key = read_string(&mut reader)?;
        let val_type = read_u32(&mut reader)?;
        if key == "general.architecture" && val_type == GGUF_TYPE_STRING {
            architecture = Some(read_string(&mut reader)?);
        } else if key == "general.alignment" {
            if let Some(v) = read_kv_as_u64(&mut reader, val_type)? {
                if v > 0 {
                    alignment = v;
                }
            }
        } else if key.ends_with(".block_count") {
            if let Some(v) = read_kv_as_u64(&mut reader, val_type)? {
                block_count_kvs.push((key, v));
            }
        } else {
            skip_kv_value(&mut reader, val_type)?;
        }
    }

    // Parse tensor infos (offsets are relative to aligned data_offset).
    struct RawTensor {
        name: String,
        dims: Vec<u64>,
        ggml_type: u32,
        relative_offset: u64,
    }

    let mut raw_tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = read_string(&mut reader)?;
        let n_dims = read_u32(&mut reader)?;
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(read_u64(&mut reader)?);
        }
        let ggml_type = read_u32(&mut reader)?;
        let relative_offset = read_u64(&mut reader)?;
        raw_tensors.push(RawTensor {
            name,
            dims,
            ggml_type,
            relative_offset,
        });
    }

    let header_end_offset = reader.stream_position()?;
    let data_offset = if tensor_count > 0 {
        align_up(header_end_offset, alignment)
    } else {
        header_end_offset
    };

    // Build sorted relative offsets for fallback byte-size calculation on unknown ggml types.
    let mut sorted_offsets: Vec<u64> = raw_tensors.iter().map(|t| t.relative_offset).collect();
    sorted_offsets.sort_unstable();
    let max_data_len = file_size_bytes.saturating_sub(data_offset);

    let mut tensors = Vec::with_capacity(raw_tensors.len());
    let mut embedding_tensors = Vec::new();
    let mut output_tensors = Vec::new();
    let mut non_layer_bytes: u64 = 0;
    let mut layer_map: BTreeMap<u32, (usize, u64)> = BTreeMap::new();
    let mut max_layer_seen: Option<u32> = None;

    for raw in raw_tensors {
        let n_elements = raw
            .dims
            .iter()
            .copied()
            .fold(1u64, |acc, d| acc.saturating_mul(d));
        let size_bytes = if let Some((blk_elems, blk_bytes)) = ggml_type_block_info(raw.ggml_type) {
            let n_blocks = (n_elements + blk_elems - 1) / blk_elems;
            n_blocks.saturating_mul(blk_bytes)
        } else {
            let next_off = sorted_offsets
                .iter()
                .copied()
                .find(|&o| o > raw.relative_offset)
                .unwrap_or(max_data_len);
            next_off.saturating_sub(raw.relative_offset)
        };

        let layer_index = parse_layer_index(&raw.name);
        if let Some(idx) = layer_index {
            max_layer_seen = Some(max_layer_seen.map_or(idx, |m| m.max(idx)));
            let entry = layer_map.entry(idx).or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(size_bytes);
        } else {
            non_layer_bytes = non_layer_bytes.saturating_add(size_bytes);
            if is_embedding_tensor(&raw.name) {
                embedding_tensors.push(raw.name.clone());
            } else if is_output_tensor(&raw.name) {
                output_tensors.push(raw.name.clone());
            }
        }

        tensors.push(GgufTensorInfo {
            type_name: ggml_type_name(raw.ggml_type).to_string(),
            file_offset: data_offset.saturating_add(raw.relative_offset),
            name: raw.name,
            dims: raw.dims,
            ggml_type: raw.ggml_type,
            relative_offset: raw.relative_offset,
            size_bytes,
            layer_index,
        });
    }

    let block_count = if let Some(arch) = &architecture {
        let expected_key = format!("{arch}.block_count");
        block_count_kvs
            .iter()
            .find(|(k, _)| k == &expected_key)
            .or_else(|| block_count_kvs.first())
            .map(|(_, v)| *v as u32)
    } else {
        block_count_kvs.first().map(|(_, v)| *v as u32)
    }
    .unwrap_or_else(|| max_layer_seen.map_or(0, |m| m + 1));

    let layers = layer_map
        .into_iter()
        .map(|(layer_index, (tensor_count, total_bytes))| GgufLayerSummary {
            layer_index,
            tensor_count,
            total_bytes,
        })
        .collect();

    Ok(GgufFileInfo {
        path,
        version,
        architecture,
        block_count,
        alignment,
        header_end_offset,
        data_offset,
        file_size_bytes,
        tensor_count,
        kv_count,
        tensors,
        embedding_tensors,
        output_tensors,
        non_layer_bytes,
        layers,
    })
}

/// Reads the concatenated raw tensor bytes for a single transformer layer from the GGUF file.
/// Optionally prepends embedding tensors and/or appends output tensors.
pub fn read_layer_payload(
    info: &GgufFileInfo,
    layer_index: u32,
    include_embeddings: bool,
    include_output: bool,
) -> Result<(usize, Vec<u8>)> {
    let mut selected: Vec<&GgufTensorInfo> = Vec::new();
    if include_embeddings {
        for t in &info.tensors {
            if t.layer_index.is_none() && info.embedding_tensors.iter().any(|n| n == &t.name) {
                selected.push(t);
            }
        }
    }
    for t in &info.tensors {
        if t.layer_index == Some(layer_index) {
            selected.push(t);
        }
    }
    if include_output {
        for t in &info.tensors {
            if t.layer_index.is_none() && info.output_tensors.iter().any(|n| n == &t.name) {
                selected.push(t);
            }
        }
    }

    let total_bytes: u64 = selected.iter().map(|t| t.size_bytes).sum();
    let mut buf = Vec::with_capacity(total_bytes as usize);
    let mut file = File::open(&info.path)
        .with_context(|| format!("failed to open GGUF file {}", info.path.display()))?;

    for tensor in &selected {
        let start = buf.len();
        buf.resize(start + tensor.size_bytes as usize, 0);
        file.seek(SeekFrom::Start(tensor.file_offset))?;
        file.read_exact(&mut buf[start..]).with_context(|| {
            format!(
                "failed to read tensor {} ({} bytes at offset {})",
                tensor.name, tensor.size_bytes, tensor.file_offset
            )
        })?;
    }

    Ok((selected.len(), buf))
}

/// Slices transformer layer range `[start_layer..=end_layer]` from a real `.gguf` file into
/// BLAKE3-chunked entries inside `LocalShardStore`, optionally persisting chunks and manifest on disk.
#[allow(clippy::too_many_arguments)]
pub fn slice_layers_into_store(
    gguf_path: impl AsRef<Path>,
    model_id: &str,
    start_layer: u32,
    end_layer: u32,
    chunk_size: usize,
    include_embeddings_on_first: bool,
    include_output_on_last: bool,
    persist_to_disk: bool,
    store: &mut LocalShardStore,
) -> Result<LayerSliceReport> {
    let info = parse_gguf_file(gguf_path)?;
    if info.block_count == 0 {
        bail!("GGUF file {} contains 0 transformer layers", info.path.display());
    }
    if start_layer > end_layer || end_layer >= info.block_count {
        bail!(
            "invalid layer range {start_layer}..={end_layer} for model with {} layers",
            info.block_count
        );
    }

    let chunk_size = chunk_size.max(1);
    let mut layer_metas: Vec<LayerShardMeta> = Vec::new();
    let mut tensors_sliced = 0usize;
    let mut bytes_sliced = 0u64;
    let mut chunks_written = 0usize;

    for layer_idx in start_layer..=end_layer {
        let inc_emb = include_embeddings_on_first && layer_idx == 0;
        let inc_out = include_output_on_last && layer_idx == info.block_count - 1;
        let (t_count, payload) = read_layer_payload(&info, layer_idx, inc_emb, inc_out)?;
        tensors_sliced += t_count;
        bytes_sliced = bytes_sliced.saturating_add(payload.len() as u64);

        let meta = store.ingest_layer_bytes(model_id, layer_idx, &payload, chunk_size);
        chunks_written += meta.chunks.len();
        layer_metas.push(meta);

        if persist_to_disk {
            store.persist_layer_chunks(model_id, layer_idx)?;
        }
    }

    store.set_manifest(ModelShardManifest {
        model_id: model_id.to_string(),
        total_layers: info.block_count,
        chunk_size,
        layers: layer_metas,
    });

    let manifest_path = if persist_to_disk {
        Some(store.persist_manifest(model_id)?)
    } else {
        None
    };

    Ok(LayerSliceReport {
        model_id: model_id.to_string(),
        source_path: info.path,
        start_layer,
        end_layer,
        total_layers: info.block_count,
        include_embeddings: include_embeddings_on_first && start_layer == 0,
        include_output: include_output_on_last && end_layer == info.block_count - 1,
        tensors_sliced,
        bytes_sliced,
        chunks_written,
        persisted_to_disk: persist_to_disk,
        manifest_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shards::DEFAULT_CHUNK_SIZE;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    const QWEN_BLOB: &str =
        "/usr/share/ollama/.ollama/models/blobs/sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515";

    fn temp_shard_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("gpu-swarm-gguf-slicer-{tag}-{nanos}"))
    }

    #[test]
    fn parses_real_qwen25_05b_and_slices_layers_to_disk() {
        let path = Path::new(QWEN_BLOB);
        if !path.exists() {
            eprintln!("skipping test: {QWEN_BLOB} not present");
            return;
        }

        let info = parse_gguf_file(path).expect("parse real qwen2.5:0.5b GGUF");
        assert_eq!(info.version, 3);
        assert_eq!(info.block_count, 24);
        assert_eq!(info.layers.len(), 24);
        assert!(!info.embedding_tensors.is_empty());
        assert!(!info.output_tensors.is_empty());
        assert!(info.data_offset >= info.header_end_offset);

        // Verify computed tensor byte sizes fit cleanly inside the file.
        let total_tensor_bytes: u64 = info.tensors.iter().map(|t| t.size_bytes).sum();
        assert!(
            info.data_offset + total_tensor_bytes <= info.file_size_bytes,
            "tensor sizes exceed file size: {} + {} > {}",
            info.data_offset,
            total_tensor_bytes,
            info.file_size_bytes
        );

        let shard_dir = temp_shard_dir("qwen25");
        let mut store = LocalShardStore::new(&shard_dir);

        // Slice layer 0 (with embeddings) and layer 12 into BLAKE3-verified chunks on disk.
        let report_0 = slice_layers_into_store(
            path,
            "qwen2.5:0.5b",
            0,
            0,
            DEFAULT_CHUNK_SIZE,
            true,
            false,
            true,
            &mut store,
        )
        .expect("slice layer 0");
        assert_eq!(report_0.total_layers, 24);
        assert!(report_0.bytes_sliced > info.layers[0].total_bytes);
        assert!(report_0.chunks_written > 0);
        assert!(report_0.manifest_path.as_ref().unwrap().exists());

        let report_12 = slice_layers_into_store(
            path,
            "qwen2.5:0.5b",
            12,
            12,
            DEFAULT_CHUNK_SIZE,
            false,
            false,
            true,
            &mut store,
        )
        .expect("slice layer 12");
        assert_eq!(report_12.bytes_sliced, info.layers[12].total_bytes);
        assert!(report_12.chunks_written > 0);

        // Round-trip both layers from disk into a brand-new empty LocalShardStore.
        let mut reloaded = LocalShardStore::new(&shard_dir);
        let meta_0 = reloaded
            .load_layer_chunks("qwen2.5:0.5b", 0)
            .expect("reload layer 0 chunks");
        let meta_12 = reloaded
            .load_layer_chunks("qwen2.5:0.5b", 12)
            .expect("reload layer 12 chunks");
        assert_eq!(meta_0.total_bytes as u64, report_0.bytes_sliced);
        assert_eq!(meta_12.total_bytes as u64, report_12.bytes_sliced);

        // Compare first chunk hash & bytes identically between original and reloaded store.
        let (h0_a, b0_a) = store.get_chunk("qwen2.5:0.5b", 0, 0).unwrap();
        let (h0_b, b0_b) = reloaded.get_chunk("qwen2.5:0.5b", 0, 0).unwrap();
        assert_eq!(h0_a, h0_b);
        assert_eq!(b0_a, b0_b);

        let (h12_a, b12_a) = store.get_chunk("qwen2.5:0.5b", 12, 0).unwrap();
        let (h12_b, b12_b) = reloaded.get_chunk("qwen2.5:0.5b", 12, 0).unwrap();
        assert_eq!(h12_a, h12_b);
        assert_eq!(b12_a, b12_b);

        println!(
            "qwen2.5:0.5b stats: arch={:?} ver={} tensors={} layers={} data_offset={} file_bytes={} emb={:?} out={:?} L0_bytes={} ({} chunks) L12_bytes={} ({} chunks)",
            info.architecture,
            info.version,
            info.tensor_count,
            info.block_count,
            info.data_offset,
            info.file_size_bytes,
            info.embedding_tensors,
            info.output_tensors,
            report_0.bytes_sliced,
            report_0.chunks_written,
            report_12.bytes_sliced,
            report_12.chunks_written
        );

        let _ = fs::remove_dir_all(&shard_dir);
    }

    #[test]
    fn parses_layer_index_patterns() {
        assert_eq!(parse_layer_index("blk.0.attn_q.weight"), Some(0));
        assert_eq!(parse_layer_index("blk.23.ffn_down.weight"), Some(23));
        assert_eq!(parse_layer_index("token_embd.weight"), None);
        assert_eq!(parse_layer_index("output.weight"), None);
    }
}
