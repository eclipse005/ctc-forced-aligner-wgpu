# CTC Forced Aligner wgpu

**omniASR-CTC forced alignment in Rust with wgpu.**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/ctc-forced-aligner-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/ctc-forced-aligner-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/ctc-forced-aligner-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/ctc-forced-aligner-wgpu/network/members) [![License](https://img.shields.io/github/license/eclipse005/ctc-forced-aligner-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTAsMEgxMS4zNzdWMTEuMzcySDBaTTEyLjYyMywwSDI0VjExLjM3MkgxMi42MjNaTTAsMTIuNjIzSDExLjM3N1YyNEgwWm0xMi42MjMsMEgyNFYyNEgxMi42MjMiLz48L3N2Zz4%3D)](#install) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#install) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#install)

**English** · [简体中文](README.zh-CN.md)

A lightweight, cross-platform Rust implementation of CTC forced alignment for [OmniLingual / omniASR-CTC](https://huggingface.co/aadel4/omniASR-CTC-300M-v2) checkpoints, using [wgpu](https://github.com/gfx-rs/wgpu) for GPU acceleration.

The goal is simple: given audio **and** its transcript, produce the start and end time of every token — **locally and natively**, without Python or vendor-specific GPU runtimes. The Viterbi and boundary rules are ported from the Python reference.

### Features

* 🦀 Pure Rust
* 🎮 GPU acceleration with wgpu
* 🌍 Cross-platform GPU support
* 🖥️ Windows / macOS / Linux
* ⚡ CPU fallback
* 📦 Offline local inference
* ⏱️ Per-token and per-sentence start / end timestamps
* 🗣️ Multilingual — whatever the checkpoint's vocabulary covers
* 📄 JSON / SRT / ASS karaoke output
* 🧩 CLI + Rust library

### Install

As a Cargo dependency:

```toml
[dependencies]
ctc-forced-aligner-wgpu = { git = "https://github.com/eclipse005/ctc-forced-aligner-wgpu.git" }
```

Or build the CLI from source:

```bash
git clone https://github.com/eclipse005/ctc-forced-aligner-wgpu.git
cd ctc-forced-aligner-wgpu
cargo build --release        # target/release/align
```

| Feature | Description |
|---------|-------------|
| `alloc-stats` | Counts allocations in `alloc_stats::Stats` and reports a per-chunk live / peak figure. Off by default: the counters are three relaxed atomics per allocation, which a production run does not need. Build with `--features alloc-stats` and set `CTC_ALLOC_STATS=1` |

### Model download

Weights are **not** included in this repository. Download the checkpoint (rights remain with the original authors):

```python
from huggingface_hub import snapshot_download
snapshot_download('aadel4/omniASR-CTC-300M-v2',
                  local_dir='models/omniASR-CTC-300M-v2-hf')
```

Point the CLI at it with `--model`, or set `CTC_MODEL_DIR`.

The default storage format is `f32`; `f16` and `bf16` checkpoints are accepted and widened exactly.

### Quick Start

```bash
align --audio speech.wav --text "hello world" --model models/omniASR-CTC-300M-v2-hf
align --audio speech.wav --text-file transcript.txt --format srt --output out.srt
```

| Option | Description |
|--------|-------------|
| `--audio <file>` | Audio file (WAV) |
| `--text <file/text>` | Transcript: read an existing file, otherwise use the argument as literal text (including slashes). |
| `--text-file <file>` | Require a UTF-8 transcript file; a missing or unreadable file is an error. Use instead of `--text`. |
| `--model <dir>` | Model directory, or the `CTC_MODEL_DIR` environment variable |
| `--device <spec>` | `auto` (default: discrete GPU, then integrated, else CPU), `cpu`, `gpu` (discrete then integrated, error when none opens), `vulkan[:i]`, `dx12[:i]`, `#n`, or a name substring |
| `--window <sec>` | Window size, default `30`. **Not timestamp-neutral**: 60 s on 30 s_zh moved 15/149 token boundaries (up to 60 ms), so keep `30` for reference parity. Capped near 90 s by the single-forward VRAM limit |
| `--context <sec>` | Encoder overlap on each side of a window (default `2`, floor near 1.3 — it must cover the positional conv) |
| `--format <json\|srt\|ass>` | `json` is the full alignment (default); `srt` is subtitles; `ass` is karaoke, one sweep per character |
| `--ass-res <WxH>` | `ass` only: the **video's** resolution (default `1920x1080`) — the aligner sees a waveform and cannot know it |
| `--ass-font <name>` | `ass` only: font family (default `Malgun Gothic`); the size is fixed |
| `--output <path>` | Write here (default: print to stdout) |
| `--list-devices` | List the wgpu adapters usable on this machine |

Only WAV is supported; 16 kHz mono is the model's native rate, and other sample rates are converted automatically. Timestamps land on a 20 ms grid (the model's frame rate). `--window` and `--context` are memory/throughput knobs, but they are not timestamp-neutral (a larger window moved 15/149 boundaries on 30 s_zh), so the defaults are part of the reference parity.

`json` (default) reports three top-level fields: `text` (the transcript as given), `tokens` (each timed unit with `text`, `start`, `end`, `space_before`, `score`, `inferred`), and `segments` (the same timings per sentence). A timed unit is a word where the script uses spaces, and a single character where it does not (Chinese, Japanese), decided per run of characters; punctuation is snapped to the end of the preceding token. `inferred: true` marks a unit whose span was interpolated because the checkpoint has no target for one of its characters, and `score` is `null` when no character in the unit was measured.

### Library

```rust
use ctc_forced_aligner_wgpu::{Aligner, DeviceSelector};

let aligner = Aligner::load_on(std::path::Path::new("model"),
                               DeviceSelector::parse("auto")?)?;
let out = aligner.align(std::path::Path::new("speech.wav"), "hello world", Some(30.0), 2.0, None)?;
for w in &out.words {
    println!("{:.3}s - {:.3}s  {}", w.start, w.end, w.text);
}
```

That is the core of the API: `Aligner` to load and run, `AlignOutput` to read, `DeviceSelector` to pick a device, `list_targets` to list devices. Subtitles are rendered with `views::build_cues` / `render::srt` / `render::ass`. See `cargo doc` for the full API.

### Why wgpu?

Instead of relying on CUDA, ROCm, or other vendor-specific runtimes, this project uses **wgpu** as a unified GPU abstraction.

This makes it possible to build a single Rust-based alignment runtime for different platforms and GPU vendors.

### Project Status

🚧 **Active development**

Performance and hardware compatibility are still being actively optimized and tested across different GPUs.

### Related

* [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) — the model family
* [MahmoudAshraf97/ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner) — the Python reference this was ported from
* [fa-bench](https://github.com/olewave/fa-bench) — a forced-alignment benchmark with published numbers
* [wgpu](https://github.com/gfx-rs/wgpu)
* [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) — speech recognition (transcription)
* [qwen3-aligner-wgpu](https://github.com/eclipse005/qwen3-aligner-wgpu) — forced alignment for Qwen3

### License

Apache-2.0.

The algorithm is a port of [MahmoudAshraf97/ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner), whose code is BSD 2-Clause.

This repository is an **independent Rust inference implementation** for loading and running the officially released omniASR-CTC weights — not an official Meta release, and not affiliated with the original authors. Model weights remain under the terms of their respective owners.
