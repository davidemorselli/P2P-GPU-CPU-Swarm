# GPU-Swarm

Peer-to-peer distributed LLM inference software inspired by eMule & BitTorrent.

## Architecture
- **`crates/swarm-core`**: Rust P2P engine powered by `rust-libp2p` (Kademlia DHT, Noise transport encryption, Yamux, mDNS, AutoNAT, Relay, DCUtR), BLAKE3 content-addressed model shard chunking, and pipeline-parallel layer routing with a stub `llama.cpp` execution engine.
- **`bins/swarm-cli`**: Headless CLI node for testing multi-peer pipelines locally or running headless GPU workers.
- **`src-tauri/` + `ui/`**: Tauri v2 desktop app with Swarm & Peers view, built-in Chat, Model Shards view, and GPU/VRAM sharing sliders (zero-build frontend).

## Prerequisites (Linux Mint / Ubuntu)

1. **Install Rust (`rustup`)**:
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   source "$HOME/.cargo/env"
   ```

2. **Install Tauri v2 Linux system libraries** (required only for the desktop GUI; `swarm-core` and `swarm-cli` only need Rust):
   ```bash
   sudo apt update && sudo apt install -y \
     build-essential curl wget file pkg-config libssl-dev \
     libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev
   ```

## Quick Start

### 1. Run Unit Tests
```bash
cargo test -p swarm-core
```

### 2. Test a 2-Peer Distributed Pipeline (CLI)
In **Terminal 1** (Peer A hosting layers `0..=15`):
```bash
cargo run -p swarm-cli -- --name peer-a --layers 0-15 --total 32
```
Copy the printed `/ip4/127.0.0.1/tcp/<PORT>/p2p/<PEER_ID>` address, then in **Terminal 2** (Peer B hosting layers `16..=31`):
```bash
cargo run -p swarm-cli -- --name peer-b --layers 16-31 --total 32 \
  --dial /ip4/127.0.0.1/tcp/<PORT>/p2p/<PEER_ID> \
  --prompt "Explain P2P GPU sharing"
```

### 3. Run the Desktop GUI (Tauri)
```bash
cargo install tauri-cli --version "^2"
cargo tauri dev
```
