# P2P GPU/CPU Swarm (`GPU-Swarm`)

Peer-to-peer distributed LLM inference software inspired by eMule & BitTorrent — built in Rust (`rust-libp2p`), Tauri v2, and `llama.cpp`.

Share GPU VRAM or **idle CPU threads** across your machines to run quantized GGUF models with serverless discovery, BLAKE3-verified shard caching, and real split-layer `llama.cpp` inference.

---

## Downloads (Latest Release: `v0.1.1`)

Pre-built packages are available on the [Releases page](https://github.com/davidemorselli/P2P-GPU-CPU-Swarm/releases/latest):

| Platform | File | Notes |
| :--- | :--- | :--- |
| **Linux Desktop** (Ubuntu 22.04+ / Mint 21+) | `GPU-Swarm_0.1.1_amd64.deb` | Install with `sudo apt install ./GPU-Swarm_0.1.1_amd64.deb` |
| **Linux Self-Contained Worker** (Ubuntu 20.04+ / x86_64) | `gpu-swarm-worker-linux-x86_64-v0.1.1.tar.gz` | Includes static `swarm-cli`, `llama-layer-split`, shared libs, and `start-worker.sh` |
| **Windows Desktop** (Windows 10/11) | `GPU-Swarm_0.1.1_x64-setup.exe` | NSIS installer (unsigned; SmartScreen may prompt) |
| **Windows CLI Worker** | `swarm-cli-v0.1.1.exe` | Headless P2P worker |
| **macOS Desktop** (macOS 12+ / Apple Silicon & Intel) | `GPU-Swarm_*.dmg` (built via GitHub Actions) | Native `.dmg` bundle; drag to Applications, then run `--install-service` if you want a headless login worker |
| **macOS CLI Worker** (Apple Silicon & Intel) | `swarm-cli-macos-{arm64,x64}.tar.gz` (built via GitHub Actions) | Headless P2P worker (`launchd` auto-start supported) |

> **macOS:** Native `arm64` and `x64` `.dmg` bundles and `swarm-cli` tarballs are built automatically by the **Release** GitHub Actions workflow (`.github/workflows/release.yml`) on every `v*` tag push and manual `workflow_dispatch`. If the app is unsigned, macOS Gatekeeper may require right-click → **Open** on first launch. To run a headless worker automatically on login, extract `swarm-cli` and run `./swarm-cli --install-service --auto-layers --total 24`.

---

## Deploying a Discoverable Client

Every node listens on fixed default TCP port **`41777`** (falling back automatically to a random port if `41777` is already in use) and uses **private swarm key `local-dev-swarm`** by default. Two nodes must share the **same swarm mode / key** to discover each other.

### Option 1 — Same Wi-Fi / LAN (Zero Configuration)
`mDNS` is enabled automatically. Just start the app or worker on both machines:
- **Desktop GUI:** launch `GPU-Swarm`
- **Linux CLI worker:**
  ```bash
  tar xzf gpu-swarm-worker-linux-x86_64-v0.1.1.tar.gz
  cd gpu-swarm-worker-linux-x86_64
  ./start-worker.sh --name worker-1 --auto-layers --total 24
  ```
Peers on the same local network appear in **Swarm & Peers** automatically within seconds.

### Option 2 — Across Firewalls / Different Networks (Recommended: Tailscale Auto-Discovery)
If your machines are on different networks or behind strict firewalls where random TCP ports are blocked:
1. Install and sign into [Tailscale](https://tailscale.com) on each machine.
2. Start **GPU-Swarm** or **`start-worker.sh`** on both machines — **no address copy-pasting needed**:
   - Every node runs `tailscale status --json` on startup and every 30 seconds.
   - It automatically dials every online IPv4 Tailscale peer on port **`41777`**, completes the `libp2p` Noise handshake, and exchanges Kademlia DHT records.
3. Make sure your OS firewall (if enabled) allows TCP port **`41777`** on the `tailscale0` interface.

### Option 3 — Direct Bootstrap (`--dial`) or Public Relay (`--relay-server`)
- **Manual bootstrap:** Copy a peer's listening multiaddr from its logs or **Swarm & Peers** tab and either paste it into **Connect Peer** in the GUI or pass `--dial`:
  ```bash
  ./start-worker.sh --name worker-2 --auto-layers --total 24 \
    --dial /ip4/<PEER_IP>/tcp/41777/p2p/<PEER_ID>
  ```
- **Relay server mode** (for public/internet swarms where neither peer has an open port): run one always-on node on a server with a single open TCP port:
  ```bash
  ./start-worker.sh --name relay --relay-server --port 41777
  ```
  Other peers dial that relay multiaddr to join the Kademlia DHT and use `DCUtR` hole-punching / relay traversal.

---

## Using with Ollama (Zero Extra Model Downloads)

`GPU-Swarm` and `swarm-cli` **reuse your existing Ollama models directly from disk** — you do **not** need to re-download `.gguf` files, and Ollama's HTTP server does **not** need to stay running during inference (freeing up RAM/CPU).

### 1. Pull a model with Ollama
```bash
ollama pull qwen2.5:0.5b       # ~379 MiB, 24 layers
ollama pull llama3.2:latest    # ~1.9 GiB, 28 layers
```

### 2. Automatic Discovery
On startup, `GPU-Swarm` scans both standard Ollama storage paths and parses the manifests automatically:
- `/usr/share/ollama/.ollama/models` (system-wide Ollama service on Linux)
- `~/.ollama/models` (per-user Ollama install)

Each manifest digest is validated strictly (`<algo>:<64-hex-chars>`) before opening its blob file.

### 3. Select the model
- **Desktop GUI:** Open the **Swarm Chat** tab and pick any discovered Ollama model from the dropdown menu (it applies immediately).
  - *Tip:* In `GPU-Swarm`, the IPC layer allowlists only models discovered from Ollama so arbitrary filesystem paths cannot be passed.
- **CLI worker:** Use `--total` matching the model's transformer layer count:
  - `qwen2.5:0.5b` → `--total 24`
  - `llama3.2:latest` → `--total 28`
  ```bash
  ./start-worker.sh --name worker-1 --auto-layers --total 24
  ```

### 4. Notes & Permissions
- **Linux permissions:** Make sure your user can read `/usr/share/ollama/.ollama/models/blobs/` (default on Ubuntu/Linux Mint).
- **Stopping Ollama to save RAM:** Once a model is pulled, you can stop the Ollama service (`sudo systemctl stop ollama`) when running GPU-Swarm on CPU-only machines so they don't compete for memory.
- **Auto layer assignment (`--auto-layers`):** waits briefly for DHT discovery, then claims the least-replicated contiguous slice that fits the node's `max_memory_mib` budget and queues BLAKE3-verified shard sync from connected peers.

### Common `swarm-cli` Flags
| Flag | Description |
| :--- | :--- |
| `--name <NAME>` | Display nickname in **Swarm & Peers** |
| `--port <PORT>` | Listen TCP port (default: `41777`) |
| `--layers <START-END>` | Host a specific inclusive layer range (e.g. `0-13`) |
| `--auto-layers` | Automatically claim the least-covered layer range |
| `--total <N>` | Total layers in the target model |
| `--cpu-only` | Force adaptive CPU-idle mode |
| `--cpu-threads <N>` | Max CPU threads to allocate |
| `--swarm-key <KEY>` | Private swarm invite key (default: `local-dev-swarm`) |
| `--public` | Join the open public swarm *(entry/exit peers see prompts/outputs)* |
| `--relay-server` | Act as a `libp2p` circuit relay server |
| `--dial <MULTIADDR>` | Bootstrap peer address to dial on startup |
| `--prompt "<TEXT>"` | Run a prompt through the pipeline after discovery |
| `--install-service` | Register the node to auto-start in the background on login (forwards node flags) |
| `--uninstall-service` | Remove the background auto-start service |
| `--service-status` | Print whether the background auto-start service is installed |

---

## Background Auto-Start

`swarm-cli` (and the Desktop GUI toggle under **Compute**) can register a per-user background service so your node rejoins the swarm automatically at login — no admin/root privileges required:

```bash
# Install with your preferred worker flags
./swarm-cli --install-service --name my-node --auto-layers --total 24

# Check installation status
./swarm-cli --service-status

# Remove the background service
./swarm-cli --uninstall-service
```

| Platform | Mechanism | Location / Key |
| :--- | :--- | :--- |
| **Linux** | `systemd --user` | `~/.config/systemd/user/gpu-swarm.service` (enabled via `systemctl --user enable --now`) |
| **macOS** | `launchd` LaunchAgent | `~/Library/LaunchAgents/dev.gpuswarm.node.plist` (label `dev.gpuswarm.node`, logs at `~/Library/Logs/gpu-swarm.log`) |
| **Windows** | Registry Run key | `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` value `"GPU-Swarm"` |

---

## Firewall & Troubleshooting Checklist
- **Peers don't see each other:**
  - Verify both nodes use the **same swarm mode and key** (Private `local-dev-swarm` vs. Public).
  - Verify TCP port **`41777`** is reachable (on Tailscale: `tailscale ping <remote-ip>`).
  - Check that `tailscale status` shows both machines online and in the same tailnet.
- **Dead peers / `Connection refused`:** unreachable peers are automatically pruned from `known_peers` and the Kademlia routing table after `Connection refused`, 2 failed dials, or a 45s stale TTL.
- **Ubuntu 20.04 compatibility:** `swarm-cli` is statically linked (`musl`) and runs on Ubuntu 20.04+ and any x86_64 Linux distro. The Desktop `.deb` requires Ubuntu 22.04+ / Linux Mint 21+ (`glibc >= 2.34` and `libwebkit2gtk-4.1-0`).

---

## Architecture
- **`crates/swarm-core`**: `rust-libp2p` networking (Kademlia DHT, Noise, Yamux, mDNS, AutoNAT, Relay, DCUtR), Tailscale auto-discovery, dead-peer pruning, pure-Rust GGUF v2/v3 layer slicer, persistent BLAKE3 shard store, and `llama-layer-split --serve` warm worker integration (`GSL2` FP16 activations + Flash Attention).
- **`bins/swarm-cli`**: Headless P2P worker and relay server CLI.
- **`src-tauri/` + `ui/`**: Zero-build Tauri v2 desktop GUI with Swarm & Peers table, multi-turn Swarm Chat, Model Shards view, and adaptive GPU/CPU-idle sharing sliders.

## Building from Source & Testing

### Prerequisites (Ubuntu 22.04+ / Linux Mint 21+)
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"

sudo apt update && sudo apt install -y \
  build-essential curl wget file pkg-config libssl-dev \
  libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev
```

### Run Tests
```bash
cargo test -p swarm-core -- --test-threads=1
```

### Run the Desktop GUI (Dev)
```bash
cargo install tauri-cli --version "^2"
cargo tauri dev
```
