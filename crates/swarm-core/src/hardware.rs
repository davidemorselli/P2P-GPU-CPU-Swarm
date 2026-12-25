use serde::{Deserialize, Serialize};
use std::fs;
use std::process::Command;

/// Describes the detected compute hardware on this machine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub has_dedicated_gpu: bool,
    pub gpu_name: Option<String>,
    pub gpu_vram_mib: Option<u32>,
    pub gpu_backend: Option<String>,
    pub cpu_cores: u32,
    pub total_ram_mib: u32,
    pub available_ram_mib: u32,
    pub cpu_idle_pct: u8,
}

impl HardwareProfile {
    /// Probes the local system for dedicated GPUs (NVIDIA/AMD/Metal) and CPU/RAM resources.
    pub fn detect() -> Self {
        let (has_dedicated_gpu, gpu_name, gpu_vram_mib, gpu_backend) = detect_gpu();
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(2);
        let (total_ram_mib, available_ram_mib) = read_meminfo_mib();
        let cpu_idle_pct = sample_cpu_idle_pct();

        Self {
            has_dedicated_gpu,
            gpu_name,
            gpu_vram_mib,
            gpu_backend,
            cpu_cores,
            total_ram_mib,
            available_ram_mib,
            cpu_idle_pct,
        }
    }

    /// Returns a human-readable summary of the active compute backend.
    pub fn recommended_backend_label(&self) -> String {
        if let (true, Some(name), Some(backend)) =
            (self.has_dedicated_gpu, &self.gpu_name, &self.gpu_backend)
        {
            format!("{backend} ({name})")
        } else {
            format!("CPU-Idle ({} cores)", self.cpu_cores)
        }
    }

    /// Estimates relative throughput (tokens/sec) for pipeline routing decisions.
    pub fn estimated_tps(&self, max_cpu_threads: u32, use_gpu: bool) -> f32 {
        if use_gpu && self.has_dedicated_gpu {
            45.0
        } else {
            // Rough heuristic for quantized GGUF CPU inference scaled by allocated threads
            (max_cpu_threads.max(1) as f32 * 1.4).min(20.0)
        }
    }
}

/// Checks for an NVIDIA or AMD GPU via standard system tools without requiring extra crates.
fn detect_gpu() -> (bool, Option<String>, Option<u32>, Option<String>) {
    // 1. NVIDIA via nvidia-smi
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
    {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if let Some(first_line) = stdout.lines().next() {
                let mut parts = first_line.split(',').map(|s| s.trim());
                let name = parts.next().unwrap_or("NVIDIA GPU").to_string();
                let vram = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(4096);
                return (true, Some(name), Some(vram), Some("CUDA".to_string()));
            }
        }
    }

    // 2. AMD ROCm via rocm-smi
    if let Ok(out) = Command::new("rocm-smi").args(["--showproductname"]).output() {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if stdout.contains("GPU[") {
                return (
                    true,
                    Some("AMD ROCm GPU".to_string()),
                    Some(8192),
                    Some("ROCm".to_string()),
                );
            }
        }
    }

    // 3. No dedicated GPU detected -> adaptive CPU-idle fallback
    (false, None, None, None)
}

/// Reads total and available RAM in MiB from `/proc/meminfo` on Linux.
fn read_meminfo_mib() -> (u32, u32) {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return (8192, 4096);
    };
    let mut total_kib = 8192 * 1024u64;
    let mut avail_kib = 4096 * 1024u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(val) = rest.split_whitespace().next().and_then(|s| s.parse().ok()) {
                total_kib = val;
            }
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(val) = rest.split_whitespace().next().and_then(|s| s.parse().ok()) {
                avail_kib = val;
            }
        }
    }
    ((total_kib / 1024) as u32, (avail_kib / 1024) as u32)
}

/// Estimates current CPU idle percentage using `/proc/loadavg` and core count (instant, non-blocking).
pub fn sample_cpu_idle_pct() -> u8 {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get() as f32)
        .unwrap_or(2.0);
    let Ok(text) = fs::read_to_string("/proc/loadavg") else {
        return 75;
    };
    let load1: f32 = text
        .split_whitespace()
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.25);
    let busy_ratio = (load1 / cores).clamp(0.0, 1.0);
    ((1.0 - busy_ratio) * 100.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_hardware_profile() {
        let hw = HardwareProfile::detect();
        assert!(hw.cpu_cores >= 1);
        assert!(hw.total_ram_mib >= 256);
        assert!(hw.cpu_idle_pct <= 100);
    }
}
