use crate::shards::{LayerShardMeta, LocalShardStore, ModelShardManifest};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

const MAX_TENSOR_COUNT: u64 = 100_000;
const MAX_KV_COUNT: u64 = 100_000;
const MAX_TENSOR_DIMS: u32 = 8;
const MAX_STRING_LEN: u64 = 64 * 1024 * 1024; // 64 MiB
const MAX_ARRAY_COUNT: u64 = 1_000_000;
const MAX_ARRAY_DEPTH: u32 = 8;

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufShardWriteReport {
    pub out_path: PathBuf,
    pub start_layer: u32,
    pub end_layer: u32,
    pub tensors_written: usize,
    pub total_bytes: u64,
    pub blake3_hex: String,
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

fn align_up(value: u64, alignment: u64) -> Result<u64> {
    if alignment <= 1 {
        return Ok(value);
    }
    let rem = value % alignment;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - rem)
            .ok_or_else(|| anyhow!("GGUF offset alignment overflow"))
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

fn seek_forward_checked<R: Read + Seek>(r: &mut R, len: u64) -> Result<()> {
    let offset = i64::try_from(len)
        .map_err(|_| anyhow!("GGUF seek length exceeds i64::MAX: {len}"))?;
    r.seek(SeekFrom::Current(offset))?;
    Ok(())
}

fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)?;
    if len > MAX_STRING_LEN {
        bail!("GGUF string length exceeds maximum ({len} > {MAX_STRING_LEN})");
    }
    let len_usize = usize::try_from(len)
        .map_err(|_| anyhow!("GGUF string length does not fit in usize: {len}"))?;
    let mut buf = vec![0u8; len_usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).context("invalid UTF-8 in GGUF string")
}

fn skip_string<R: Read + Seek>(r: &mut R) -> Result<()> {
    let len = read_u64(r)?;
    if len > MAX_STRING_LEN {
        bail!("GGUF string length exceeds maximum ({len} > {MAX_STRING_LEN})");
    }
    seek_forward_checked(r, len)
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

fn skip_kv_value<R: Read + Seek>(r: &mut R, val_type: u32, depth: u32) -> Result<()> {
    if depth > MAX_ARRAY_DEPTH {
        bail!("GGUF array recursion depth exceeds maximum ({MAX_ARRAY_DEPTH})");
    }
    if let Some(sz) = scalar_byte_size(val_type) {
        return seek_forward_checked(r, sz);
    }
    match val_type {
        GGUF_TYPE_STRING => skip_string(r),
        GGUF_TYPE_ARRAY => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > MAX_ARRAY_COUNT {
                bail!("GGUF array element count exceeds maximum ({count} > {MAX_ARRAY_COUNT})");
            }
            if let Some(sz) = scalar_byte_size(elem_type) {
                let total = sz
                    .checked_mul(count)
                    .ok_or_else(|| anyhow!("GGUF array byte length overflow"))?;
                seek_forward_checked(r, total)?;
            } else {
                for _ in 0..count {
                    skip_kv_value(r, elem_type, depth + 1)?;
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
            skip_kv_value(r, val_type, 0)?;
            Ok(None)
        }
    }
}

/// Parses a GGUF v2/v3 file's header, KV metadata, and tensor table without loading tensor weights.
pub fn parse_gguf_file(path: impl AsRef<Path>) -> Result<GgufFileInfo> {
    let (info, _kv_end_offset) = parse_gguf_internal(path)?;
    Ok(info)
}

/// Parses a GGUF v2/v3 file and also returns the byte offset immediately after the raw KV block.
fn parse_gguf_internal(path: impl AsRef<Path>) -> Result<(GgufFileInfo, u64)> {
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
    if tensor_count > MAX_TENSOR_COUNT {
        bail!("GGUF tensor_count exceeds maximum ({tensor_count} > {MAX_TENSOR_COUNT})");
    }
    if kv_count > MAX_KV_COUNT {
        bail!("GGUF kv_count exceeds maximum ({kv_count} > {MAX_KV_COUNT})");
    }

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
            skip_kv_value(&mut reader, val_type, 0)?;
        }
    }

    let kv_end_offset = reader.stream_position()?;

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
        if n_dims > MAX_TENSOR_DIMS {
            bail!(
                "GGUF tensor '{name}' n_dims exceeds maximum ({n_dims} > {MAX_TENSOR_DIMS})"
            );
        }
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
        align_up(header_end_offset, alignment)?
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
        let mut n_elements: u64 = 1;
        for &d in &raw.dims {
            n_elements = n_elements.checked_mul(d).ok_or_else(|| {
                anyhow!("GGUF tensor '{}' element count overflow", raw.name)
            })?;
        }
        let size_bytes = if let Some((blk_elems, blk_bytes)) = ggml_type_block_info(raw.ggml_type) {
            let n_blocks = n_elements
                .checked_add(blk_elems - 1)
                .ok_or_else(|| anyhow!("GGUF tensor '{}' block count overflow", raw.name))?
                / blk_elems;
            n_blocks
                .checked_mul(blk_bytes)
                .ok_or_else(|| anyhow!("GGUF tensor '{}' byte size overflow", raw.name))?
        } else {
            let next_off = sorted_offsets
                .iter()
                .copied()
                .find(|&o| o > raw.relative_offset)
                .unwrap_or(max_data_len);
            next_off.saturating_sub(raw.relative_offset)
        };

        let file_offset = data_offset
            .checked_add(raw.relative_offset)
            .ok_or_else(|| anyhow!("GGUF tensor '{}' file offset overflow", raw.name))?;
        let tensor_end = file_offset
            .checked_add(size_bytes)
            .ok_or_else(|| anyhow!("GGUF tensor '{}' end offset overflow", raw.name))?;
        if tensor_end > file_size_bytes {
            bail!(
                "GGUF tensor '{}' out of bounds (end={tensor_end} > file_size={file_size_bytes})",
                raw.name
            );
        }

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
            file_offset,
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

    Ok((
        GgufFileInfo {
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
        },
        kv_end_offset,
    ))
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

    let mut total_bytes: u64 = 0;
    for tensor in &selected {
        let tensor_end = tensor
            .file_offset
            .checked_add(tensor.size_bytes)
            .ok_or_else(|| anyhow!("tensor '{}' end offset overflow", tensor.name))?;
        if tensor.file_offset < info.data_offset || tensor_end > info.file_size_bytes {
            bail!(
                "tensor '{}' out of bounds (data_offset={}, offset={}, size={}, file_size={})",
                tensor.name,
                info.data_offset,
                tensor.file_offset,
                tensor.size_bytes,
                info.file_size_bytes
            );
        }
        total_bytes = total_bytes
            .checked_add(tensor.size_bytes)
            .ok_or_else(|| anyhow!("layer {layer_index} total payload byte count overflow"))?;
    }

    let total_usize = usize::try_from(total_bytes)
        .map_err(|_| anyhow!("layer {layer_index} payload does not fit in usize: {total_bytes}"))?;
    let mut buf = Vec::with_capacity(total_usize);
    let mut file = File::open(&info.path)
        .with_context(|| format!("failed to open GGUF file {}", info.path.display()))?;

    for tensor in &selected {
        let start = buf.len();
        let tensor_len = usize::try_from(tensor.size_bytes).map_err(|_| {
            anyhow!(
                "tensor '{}' size does not fit in usize: {}",
                tensor.name,
                tensor.size_bytes
            )
        })?;
        buf.resize(start + tensor_len, 0);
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

const STREAM_COPY_BUF_BYTES: usize = 1024 * 1024; // 1 MiB fixed buffer

struct HashingWriter<W: Write> {
    inner: W,
    hasher: blake3::Hasher,
    bytes_written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: blake3::Hasher::new(),
            bytes_written: 0,
        }
    }

    fn finish(mut self) -> Result<(u64, String)> {
        self.inner.flush()?;
        Ok((self.bytes_written, self.hasher.finalize().to_hex().to_string()))
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.bytes_written = self.bytes_written.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn copy_exact_streaming<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    mut remaining: u64,
    buf: &mut [u8],
) -> Result<()> {
    while remaining > 0 {
        let to_read = remaining.min(buf.len() as u64) as usize;
        reader.read_exact(&mut buf[..to_read])?;
        writer.write_all(&buf[..to_read])?;
        remaining -= to_read as u64;
    }
    Ok(())
}

fn write_zero_padding<W: Write>(writer: &mut W, mut count: u64) -> Result<()> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    while count > 0 {
        let chunk = count.min(ZEROS.len() as u64) as usize;
        writer.write_all(&ZEROS[..chunk])?;
        count -= chunk as u64;
    }
    Ok(())
}

/// Streams a standalone partial-layer `.gguf` shard file containing only transformer layers
/// `start_layer..=end_layer` (plus optional embedding/output tensors) and the original verbatim KV metadata.
/// Uses a fixed 1 MiB streaming buffer so large models (e.g. 16 GB+) are never loaded into RAM.
pub fn write_layer_shard_gguf(
    model_path: &Path,
    start_layer: u32,
    end_layer: u32,
    include_embeddings: bool,
    include_output: bool,
    out_path: &Path,
) -> Result<GgufShardWriteReport> {
    let (info, kv_end_offset) = parse_gguf_internal(model_path)?;
    if info.block_count == 0 {
        bail!("GGUF file {} contains 0 transformer layers", info.path.display());
    }
    if start_layer > end_layer || end_layer >= info.block_count {
        bail!(
            "invalid layer range {start_layer}..={end_layer} for model with {} layers",
            info.block_count
        );
    }
    if kv_end_offset < 24 || kv_end_offset > info.header_end_offset {
        bail!(
            "invalid GGUF KV end offset {kv_end_offset} (header_end={})",
            info.header_end_offset
        );
    }

    // Select requested tensors while preserving original order.
    let mut selected: Vec<&GgufTensorInfo> = Vec::new();
    for t in &info.tensors {
        if let Some(layer_idx) = t.layer_index {
            if layer_idx >= start_layer && layer_idx <= end_layer {
                selected.push(t);
            }
        } else {
            let is_emb = include_embeddings && info.embedding_tensors.iter().any(|n| n == &t.name);
            let is_out = include_output && info.output_tensors.iter().any(|n| n == &t.name);
            if is_emb || is_out {
                selected.push(t);
            }
        }
    }

    if selected.is_empty() {
        bail!("no tensors selected for layer range {start_layer}..={end_layer}");
    }

    // Recompute aligned relative offsets inside the shard's tensor data blob.
    let mut rel_offset: u64 = 0;
    let mut new_offsets: Vec<u64> = Vec::with_capacity(selected.len());
    for t in &selected {
        let aligned = align_up(rel_offset, info.alignment)?;
        new_offsets.push(aligned);
        rel_offset = aligned
            .checked_add(t.size_bytes)
            .ok_or_else(|| anyhow!("GGUF shard relative offset overflow"))?;
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create parent directory {}", parent.display())
            })?;
        }
    }

    let mut src = BufReader::with_capacity(
        STREAM_COPY_BUF_BYTES,
        File::open(&info.path)
            .with_context(|| format!("failed to open source GGUF {}", info.path.display()))?,
    );
    let out_file = File::create(out_path)
        .with_context(|| format!("failed to create shard GGUF {}", out_path.display()))?;
    let mut out = HashingWriter::new(BufWriter::with_capacity(STREAM_COPY_BUF_BYTES, out_file));
    let mut copy_buf = vec![0u8; STREAM_COPY_BUF_BYTES];

    // 1. Write updated GGUF header (magic, version, updated tensor_count, original kv_count).
    out.write_all(GGUF_MAGIC)?;
    out.write_all(&info.version.to_le_bytes())?;
    out.write_all(&(selected.len() as u64).to_le_bytes())?;
    out.write_all(&info.kv_count.to_le_bytes())?;

    // 2. Stream original raw KV metadata bytes verbatim (offset 24..kv_end_offset).
    src.seek(SeekFrom::Start(24))?;
    copy_exact_streaming(&mut src, &mut out, kv_end_offset - 24, &mut copy_buf)?;

    // 3. Write updated tensor info table with recomputed aligned relative offsets.
    for (t, &new_rel) in selected.iter().zip(new_offsets.iter()) {
        let name_bytes = t.name.as_bytes();
        out.write_all(&(name_bytes.len() as u64).to_le_bytes())?;
        out.write_all(name_bytes)?;
        out.write_all(&(t.dims.len() as u32).to_le_bytes())?;
        for &d in &t.dims {
            out.write_all(&d.to_le_bytes())?;
        }
        out.write_all(&t.ggml_type.to_le_bytes())?;
        out.write_all(&new_rel.to_le_bytes())?;
    }

    // 4. Zero-pad up to aligned tensor data start.
    let aligned_data_start = align_up(out.bytes_written, info.alignment)?;
    let header_pad = aligned_data_start - out.bytes_written;
    write_zero_padding(&mut out, header_pad)?;

    // 5. Stream each selected tensor slice from source GGUF to output shard.
    let mut written_rel: u64 = 0;
    for (t, &new_rel) in selected.iter().zip(new_offsets.iter()) {
        if new_rel > written_rel {
            write_zero_padding(&mut out, new_rel - written_rel)?;
            written_rel = new_rel;
        }
        let tensor_end = t
            .file_offset
            .checked_add(t.size_bytes)
            .ok_or_else(|| anyhow!("tensor '{}' end offset overflow", t.name))?;
        if t.file_offset < info.data_offset || tensor_end > info.file_size_bytes {
            bail!("tensor '{}' out of bounds in source GGUF", t.name);
        }
        src.seek(SeekFrom::Start(t.file_offset))?;
        copy_exact_streaming(&mut src, &mut out, t.size_bytes, &mut copy_buf)?;
        written_rel = written_rel
            .checked_add(t.size_bytes)
            .ok_or_else(|| anyhow!("GGUF shard written offset overflow"))?;
    }

    let (total_bytes, blake3_hex) = out.finish()?;
    Ok(GgufShardWriteReport {
        out_path: out_path.to_path_buf(),
        start_layer,
        end_layer,
        tensors_written: selected.len(),
        total_bytes,
        blake3_hex,
    })
}

fn sanitize_model_id_for_path(model_id: &str) -> Result<String> {
    if model_id.is_empty() || model_id == "." || model_id == ".." {
        bail!("invalid model_id for shard cache: {model_id:?}");
    }
    let safe: String = model_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() || safe == "." || safe == ".." || safe.contains("..") {
        bail!("invalid sanitized model_id for shard cache: {model_id:?}");
    }
    Ok(safe)
}

/// Ensures a standalone partial-layer `.gguf` shard exists at
/// `<shard_dir>/<sanitized_model_id>/shard_L{start:03}-{end:03}.gguf`.
/// Reuses the existing shard immediately if it passes `parse_gguf_file`; otherwise writes it
/// atomically via a `.tmp` file + `fs::rename`.
pub fn ensure_layer_shard_gguf(
    model_path: &Path,
    shard_dir: &Path,
    model_id: &str,
    start_layer: u32,
    end_layer: u32,
    total_layers: u32,
) -> Result<PathBuf> {
    if total_layers == 0 || start_layer > end_layer || end_layer >= total_layers {
        bail!(
            "invalid layer range {start_layer}..={end_layer} for model with {total_layers} layers"
        );
    }

    let safe_id = sanitize_model_id_for_path(model_id)?;
    let model_cache_dir = shard_dir.join(&safe_id);
    if model_cache_dir.parent() != Some(shard_dir) {
        bail!("shard cache path escapes shard_dir for model_id {model_id:?}");
    }
    let shard_path = model_cache_dir.join(format!("shard_L{start_layer:03}-{end_layer:03}.gguf"));

    if shard_path.exists() {
        if let Ok(info) = parse_gguf_file(&shard_path) {
            if info.tensor_count > 0 {
                return Ok(shard_path);
            }
        }
    }

    fs::create_dir_all(&model_cache_dir).with_context(|| {
        format!(
            "failed to create shard cache directory {}",
            model_cache_dir.display()
        )
    })?;

    let tmp_path = model_cache_dir.join(format!(
        "shard_L{start_layer:03}-{end_layer:03}.gguf.tmp"
    ));
    let include_embeddings = start_layer == 0;
    let include_output = end_layer.saturating_add(1) >= total_layers;

    let write_res = write_layer_shard_gguf(
        model_path,
        start_layer,
        end_layer,
        include_embeddings,
        include_output,
        &tmp_path,
    );
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    fs::rename(&tmp_path, &shard_path).with_context(|| {
        format!(
            "failed to atomically move {} to {}",
            tmp_path.display(),
            shard_path.display()
        )
    })?;

    Ok(shard_path)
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

    #[test]
    fn rejects_malicious_gguf_headers_and_overflows() {
        use std::io::Write;

        let dir = temp_shard_dir("bad-headers");
        fs::create_dir_all(&dir).unwrap();

        // 1. Excessive tensor_count
        let bad_tensors = dir.join("huge_tensors.gguf");
        {
            let mut f = File::create(&bad_tensors).unwrap();
            f.write_all(GGUF_MAGIC).unwrap();
            f.write_all(&3u32.to_le_bytes()).unwrap();
            f.write_all(&(MAX_TENSOR_COUNT + 1).to_le_bytes()).unwrap();
            f.write_all(&0u64.to_le_bytes()).unwrap();
        }
        assert!(parse_gguf_file(&bad_tensors).is_err());

        // 2. Excessive n_dims
        let bad_dims = dir.join("huge_dims.gguf");
        {
            let mut f = File::create(&bad_dims).unwrap();
            f.write_all(GGUF_MAGIC).unwrap();
            f.write_all(&3u32.to_le_bytes()).unwrap();
            f.write_all(&1u64.to_le_bytes()).unwrap(); // tensor_count = 1
            f.write_all(&0u64.to_le_bytes()).unwrap(); // kv_count = 0
            f.write_all(&1u64.to_le_bytes()).unwrap(); // name len = 1
            f.write_all(b"a").unwrap();
            f.write_all(&(MAX_TENSOR_DIMS + 1).to_le_bytes()).unwrap();
        }
        assert!(parse_gguf_file(&bad_dims).is_err());

        // 3. Deeply nested GGUF_TYPE_ARRAY
        let deep_arr = dir.join("deep_array.gguf");
        {
            let mut f = File::create(&deep_arr).unwrap();
            f.write_all(GGUF_MAGIC).unwrap();
            f.write_all(&3u32.to_le_bytes()).unwrap();
            f.write_all(&0u64.to_le_bytes()).unwrap(); // tensor_count = 0
            f.write_all(&1u64.to_le_bytes()).unwrap(); // kv_count = 1
            f.write_all(&1u64.to_le_bytes()).unwrap(); // key len = 1
            f.write_all(b"k").unwrap();
            for _ in 0..=(MAX_ARRAY_DEPTH + 1) {
                f.write_all(&GGUF_TYPE_ARRAY.to_le_bytes()).unwrap();
                f.write_all(&1u64.to_le_bytes()).unwrap();
            }
            f.write_all(&GGUF_TYPE_UINT8.to_le_bytes()).unwrap();
            f.write_all(&0u8.to_le_bytes()).unwrap();
        }
        assert!(parse_gguf_file(&deep_arr).is_err());

        // 4. Seek length exceeding i64::MAX in skip_kv_value
        let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
        assert!(seek_forward_checked(&mut cursor, (i64::MAX as u64) + 1).is_err());

        // 5. align_up overflow
        assert!(align_up(u64::MAX, 32).is_err());

        // 6. Tensor element count multiplication overflow
        let overflow_tensor = dir.join("overflow_dims.gguf");
        {
            let mut f = File::create(&overflow_tensor).unwrap();
            f.write_all(GGUF_MAGIC).unwrap();
            f.write_all(&3u32.to_le_bytes()).unwrap();
            f.write_all(&1u64.to_le_bytes()).unwrap();
            f.write_all(&0u64.to_le_bytes()).unwrap();
            f.write_all(&1u64.to_le_bytes()).unwrap();
            f.write_all(b"t").unwrap();
            f.write_all(&2u32.to_le_bytes()).unwrap();
            f.write_all(&(u64::MAX / 2).to_le_bytes()).unwrap();
            f.write_all(&4u64.to_le_bytes()).unwrap();
            f.write_all(&0u32.to_le_bytes()).unwrap(); // F32
            f.write_all(&0u64.to_le_bytes()).unwrap(); // relative_offset
        }
        assert!(parse_gguf_file(&overflow_tensor).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn writes_standalone_layer_shard_gguf_for_qwen25_05b() {
        let path = Path::new(QWEN_BLOB);
        if !path.exists() {
            eprintln!("skipping test: {QWEN_BLOB} not present");
            return;
        }

        let full = parse_gguf_file(path).expect("parse full qwen2.5:0.5b");
        let dir = temp_shard_dir("standalone-gguf");
        fs::create_dir_all(&dir).unwrap();

        let shard_a_path = dir.join("qwen25_L00_11.gguf");
        let shard_b_path = dir.join("qwen25_L12_23.gguf");

        let report_a = write_layer_shard_gguf(path, 0, 11, true, false, &shard_a_path)
            .expect("write L0..=11 shard");
        let report_b = write_layer_shard_gguf(path, 12, 23, false, true, &shard_b_path)
            .expect("write L12..=23 shard");

        assert!(report_a.total_bytes < full.file_size_bytes);
        assert!(report_b.total_bytes < full.file_size_bytes);
        assert_eq!(
            report_a.tensors_written + report_b.tensors_written,
            full.tensor_count as usize
        );

        let parsed_a = parse_gguf_file(&shard_a_path).expect("re-parse L0..=11 shard");
        let parsed_b = parse_gguf_file(&shard_b_path).expect("re-parse L12..=23 shard");

        assert_eq!(parsed_a.tensor_count as usize, report_a.tensors_written);
        assert_eq!(parsed_b.tensor_count as usize, report_b.tensors_written);
        assert_eq!(parsed_a.kv_count, full.kv_count);
        assert_eq!(parsed_b.kv_count, full.kv_count);
        assert_eq!(parsed_a.architecture, full.architecture);
        assert_eq!(parsed_b.architecture, full.architecture);

        // Verify exact tensor subsets.
        assert!(parsed_a.embedding_tensors.iter().any(|n| n == "token_embd.weight"));
        assert!(parsed_a.output_tensors.is_empty());
        assert!(parsed_a
            .tensors
            .iter()
            .filter_map(|t| t.layer_index)
            .all(|l| l <= 11));

        assert!(parsed_b.embedding_tensors.is_empty());
        assert!(parsed_b.output_tensors.iter().any(|n| n == "output_norm.weight"));
        assert!(parsed_b
            .tensors
            .iter()
            .filter_map(|t| t.layer_index)
            .all(|l| (12..=23).contains(&l)));

        println!(
            "qwen2.5:0.5b standalone shards: full={} B ({:.2} MiB) | L0..=11={} B ({:.2} MiB, {} tensors, blake3={}) | L12..=23={} B ({:.2} MiB, {} tensors, blake3={})",
            full.file_size_bytes,
            full.file_size_bytes as f64 / (1024.0 * 1024.0),
            report_a.total_bytes,
            report_a.total_bytes as f64 / (1024.0 * 1024.0),
            report_a.tensors_written,
            &report_a.blake3_hex[..16],
            report_b.total_bytes,
            report_b.total_bytes as f64 / (1024.0 * 1024.0),
            report_b.tensors_written,
            &report_b.blake3_hex[..16]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspects_real_16gb_qwen3_blob() {
        const QWEN3_16GB_BLOB: &str =
            "/usr/share/ollama/.ollama/models/blobs/sha256-f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d";
        let path = Path::new(QWEN3_16GB_BLOB);
        if !path.exists() {
            eprintln!("skipping test: {QWEN3_16GB_BLOB} not present");
            return;
        }

        let info = parse_gguf_file(path).expect("parse 16GB qwen3 GGUF header");
        assert!(info.block_count > 0);
        assert_eq!(info.layers.len() as u32, info.block_count);

        println!(
            "qwen3 16GB stats: arch={:?} ver={} tensors={} layers={} data_offset={} file_bytes={} ({:.2} GiB) non_layer_bytes={} ({:.2} MiB) emb={:?} out={:?}",
            info.architecture,
            info.version,
            info.tensor_count,
            info.block_count,
            info.data_offset,
            info.file_size_bytes,
            info.file_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            info.non_layer_bytes,
            info.non_layer_bytes as f64 / (1024.0 * 1024.0),
            info.embedding_tensors,
            info.output_tensors
        );

        let step = 16u32;
        let mut s = 0u32;
        while s < info.block_count {
            let e = (s + step - 1).min(info.block_count - 1);
            let layer_bytes = info.layer_range_bytes(s, e);
            let emb_bytes: u64 = if s == 0 {
                info.tensors
                    .iter()
                    .filter(|t| t.layer_index.is_none() && info.embedding_tensors.iter().any(|n| n == &t.name))
                    .map(|t| t.size_bytes)
                    .sum()
            } else {
                0
            };
            let out_bytes: u64 = if e == info.block_count - 1 {
                info.tensors
                    .iter()
                    .filter(|t| t.layer_index.is_none() && info.output_tensors.iter().any(|n| n == &t.name))
                    .map(|t| t.size_bytes)
                    .sum()
            } else {
                0
            };
            let total = layer_bytes + emb_bytes + out_bytes;
            println!(
                "  slice L{:02}..={:02}: layers={} B ({:.2} MiB) + emb={} B + out={} B = {} B ({:.2} GiB)",
                s,
                e,
                layer_bytes,
                layer_bytes as f64 / (1024.0 * 1024.0),
                emb_bytes,
                out_bytes,
                total,
                total as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            s = e + 1;
        }
    }

    #[test]
    fn ensure_layer_shard_gguf_is_idempotent_on_qwen25_05b() {
        let path = Path::new(QWEN_BLOB);
        if !path.exists() {
            eprintln!("skipping test: {QWEN_BLOB} not present");
            return;
        }

        // Rejects traversal model_ids before touching disk.
        let shard_dir = temp_shard_dir("ensure-shard");
        assert!(ensure_layer_shard_gguf(path, &shard_dir, "..", 0, 11, 24).is_err());
        assert!(ensure_layer_shard_gguf(path, &shard_dir, ".", 0, 11, 24).is_err());
        assert!(ensure_layer_shard_gguf(path, &shard_dir, "", 0, 11, 24).is_err());

        // First call creates shard_L000-011.gguf atomically.
        let first_path =
            ensure_layer_shard_gguf(path, &shard_dir, "qwen2.5:0.5b", 0, 11, 24)
                .expect("create cached shard");
        assert_eq!(
            first_path,
            shard_dir.join("qwen2_5_0_5b").join("shard_L000-011.gguf")
        );
        assert!(first_path.exists());
        let meta_1 = fs::metadata(&first_path).unwrap();
        let mtime_1 = meta_1.modified().unwrap();
        let size_1 = meta_1.len();

        // Second call returns the exact same path without rewriting (unchanged mtime & size).
        std::thread::sleep(std::time::Duration::from_millis(20));
        let second_path =
            ensure_layer_shard_gguf(path, &shard_dir, "qwen2.5:0.5b", 0, 11, 24)
                .expect("reuse cached shard");
        assert_eq!(second_path, first_path);
        let meta_2 = fs::metadata(&second_path).unwrap();
        assert_eq!(meta_2.modified().unwrap(), mtime_1);
        assert_eq!(meta_2.len(), size_1);

        // No leftover .tmp file.
        assert!(!shard_dir
            .join("qwen2_5_0_5b")
            .join("shard_L000-011.gguf.tmp")
            .exists());

        let _ = fs::remove_dir_all(&shard_dir);
    }
}
