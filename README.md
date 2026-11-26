# l340-ai-node

Turning an old laptop with a GTX 1050 (3 GB VRAM) into an always-on local LLM node for
[Hermes Agent](https://github.com/NousResearch/hermes-agent), working alongside a main laptop
that runs a bigger model.

The main laptop does the heavy thinking. The old laptop runs a small model 24/7, handles
scheduled overnight jobs and web research, and keeps working when the main laptop is closed.
The two talk over [Tailscale](https://tailscale.com), so it works across different Wi-Fi networks
(including a campus network that blocks direct connections; Tailscale falls back to a relay).

## Hardware

| | Old laptop (node) | Main laptop |
|---|---|---|
| Machine | Lenovo IdeaPad L340-15IRH | (RTX 4070 laptop) |
| GPU | GTX 1050 Mobile, 3 GB, **compute capability 6.1** | RTX 4070 8 GB |
| CPU / RAM | i5-9300HF (4C/8T) / 16 GB | i7-13700HX / 32 GB |
| OS | CachyOS + COSMIC | CachyOS + COSMIC |
| Model | Qwen3.5-4B IQ4_XS (this repo) | 35B MoE, local |

## The two problems this repo solves

**1. The GPU is too old for current CUDA.** CUDA 13.x only targets compute capability 7.5+, so the
distro's CUDA build crashes on a 6.1 card. Vulkan works out of the box (`pacman -S ggml-vulkan`), but
it can't run flash attention on Pascal. CUDA 12.9 still supports 6.1, so this repo builds a
**user-space CUDA 12** in `~/cuda12` (no root except `gcc14`) and compiles llama.cpp for `sm_61`.
Result: about 2x faster prompt reading than Vulkan.

**2. Hermes needs a 64K context window, and 3 GB of VRAM can't hold it.** Hermes refuses models
with less than 64K context. The KV cache for 64K tokens doesn't fit next to the model, so:
- the model weights go on the GPU (as many layers as fit) and the KV cache goes in system RAM
  (`-nkvo`), compressed to q8_0 (`-ctk q8_0 -ctv q8_0`, needs `-fa on`)
- hybrid models like **Qwen3.5** only keep a KV cache in 1 of every 4 layers, which makes long
  context much cheaper than older dense models

## Results (GTX 1050 3 GB, CUDA 12, 64K context, q8_0 KV cache)

Backend progression with Qwen2.5-3B:

| Setup | Short reply | Reading a 12K-token prompt |
|---|---|---|
| CPU only (4K ctx) | 8.7 tok/s | n/a |
| Vulkan, 64K ctx, tuned | 21 tok/s | 138 tok/s (87 s) |
| **CUDA 12, 64K ctx** | 22 tok/s | **267 tok/s (45 s)** |

Model comparison with real Hermes tasks (2 runs each; "hard" = write and run a prime-sum script):

| Model / config | Short reply | Reply after 12K | Easy tasks | Hard tasks | 60K-token check |
|---|---|---|---|---|---|
| Qwen2.5-3B Q4_K_M + YaRN | 22 tok/s | 8.6 tok/s | 6/6 | **0/2** | OK |
| Qwen3.5-2B Q5_K_M, all on GPU, thinking on | 35 | 31.8 | 5/6 | 4/4 | **stuck in a thinking loop** |
| Qwen3.5-2B, thinking off | 35 | 31.8 | 4/6 | 0/4 | OK |
| Qwen3.5-4B Q4_K_M, 20 GPU layers | 9 | 6.1 | 6/6 | 4/4 | OK |
| **Qwen3.5-4B IQ4_XS, 22 GPU layers (chosen)** | **10.2** | **6.8** | **6/6** | **4/4** | **OK** |

A config that looked fastest (q4_0 KV cache fully on the GPU, 14 tok/s at depth) returned gibberish
on the 60K-token check, so it was rejected.

## Setup

```bash
# 0. Prereqs (Arch/CachyOS). NVIDIA driver must support your GPU (Pascal: the 580xx branch).
sudo pacman -S --needed git cmake gcc14 python-huggingface-hub

# 1. User-space CUDA 12 (~1 GB download, checksums verified against NVIDIA's manifest)
./cuda12/get_cuda12.sh          # --dry-run to just list what it would fetch
./cuda12/patch_glibc.sh         # needed on glibc >= 2.41; also runs a tiny GPU smoke test

# 2. Build llama.cpp for compute 6.1 (set CUDA_ARCH for other GPUs)
./build_llamacpp.sh

# 3. Get the model
mkdir -p ~/models && python3 -c "from huggingface_hub import hf_hub_download as d; \
  d(repo_id='unsloth/Qwen3.5-4B-GGUF', filename='Qwen3.5-4B-IQ4_XS.gguf', local_dir='$HOME/models')"

# 4. Run it as a user service (restarts on crash)
mkdir -p ~/.config/systemd/user && cp systemd/llama-server.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now llama-server
sudo loginctl enable-linger "$USER"   # start at boot without logging in
```

Check that it works: `curl -s localhost:46150/health` should print `{"status":"ok"}`.

**Tuning -ngl for your card:** start the server, then read `nvidia-smi`. Leave a few hundred MB
free, because the desktop also uses VRAM (about 400 MB here) and the server's working buffers grow
while it processes long prompts.

## Wiring up Hermes

On the node (local model, no account or API key):
```bash
hermes config set model.provider custom
hermes config set model.base_url http://localhost:46150/v1
hermes config set model.default qwen3.5-4b
hermes gateway install --start-on-login   # scheduled (cron) jobs need the gateway running
```

From the main laptop, as a model alias over Tailscale (then `/model node` in a chat):
```bash
hermes config set model.aliases.node.provider custom
hermes config set model.aliases.node.base_url http://<node-tailscale-name>:46150/v1
hermes config set model.aliases.node.model qwen3.5-4b
```

The Hermes desktop app can also add the node as an **SSH gateway** (Settings > Gateways > Add
connection > SSH), so both agents show up in one window.

## Benchmarks and tests

- `bench/hermes_model_bench.py` compares models/configs with speed tests, real `hermes chat -q`
  tasks with checkable answers, and an optional 60K-token correctness check (`--deep`).
- `bench/uvtest.sh` is a CPU undervolt stability test. It uses deterministic llama.cpp output to
  catch silent calculation errors, not just crashes.

## Scheduled jobs

- [`cron-jobs/kl-events/`](cron-jobs/kl-events/): daily Telegram digest of AI/tech events in
  Kuala Lumpur, built as a script plus the local 4B model (the script does the searching and
  checking; the model only handles one small decision at a time).

## Lessons learned

- **Pick the backend by compute capability, not GPU age.** Check it with
  `nvidia-smi --query-gpu=compute_cap --format=csv`.
- **The KV cache, not the model, is usually what doesn't fit.** Compute it from `config.json`
  before downloading.
- **Test correctness at full context, not just speed.** The fastest config in my benchmarks
  returned nonsense at 58K tokens.
- **Smaller isn't always smarter, and thinking mode can backfire on small models.** The 2B was 3x
  faster but looped with thinking on and failed multi-step tasks with it off.
- **Benchmark with real agent tasks, and read the answers yourself.** One of my lenient checkers
  marked a wrong answer as a pass.
- **Never automate sudo over SSH.** `pam_faillock` locks the account after 3 failed attempts,
  including empty ones from a non-interactive session.
- **Fish as a login shell breaks POSIX one-liners over SSH.** Send scripts with `ssh host bash -s`.
- **Don't give a 4B model a long agent loop.** As a multi-step cron agent it looped on web searches
  and saved nothing. Move the steps into a script and ask the model one narrow question per call.

## Licenses

The scripts in this repo are MIT licensed (see `LICENSE`). They **download** NVIDIA's CUDA components
directly from NVIDIA; nothing from NVIDIA is redistributed here, and those components are covered by
NVIDIA's own license. llama.cpp is MIT; Qwen3.5 models are Apache 2.0.
