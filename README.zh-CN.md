# CTC Forced Aligner wgpu

**基于 wgpu 的 omniASR-CTC 强制对齐（Rust 实现）。**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/ctc-forced-aligner-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/ctc-forced-aligner-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/ctc-forced-aligner-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/ctc-forced-aligner-wgpu/network/members) [![License](https://img.shields.io/github/license/eclipse005/ctc-forced-aligner-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTAsMEgxMS4zNzdWMTEuMzcySDBaTTEyLjYyMywwSDI0VjExLjM3MkgxMi42MjNaTTAsMTIuNjIzSDExLjM3N1YyNEgwWm0xMi42MjMsMEgyNFYyNEgxMi42MjMiLz48L3N2Zz4%3D)](#安装) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#安装) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#安装)

[English](README.md) · **简体中文**

[OmniLingual / omniASR-CTC](https://huggingface.co/aadel4/omniASR-CTC-300M-v2) 检查点的轻量级跨平台 Rust 实现，使用 [wgpu](https://github.com/gfx-rs/wgpu) 进行 GPU 加速。

目标很简单：给定一段音频**和**对应的转录文本，给出每个字在音频中的起止时间——**在本地原生运行**，不依赖 Python，也不依赖特定厂商的 GPU 运行时。Viterbi 与边界规则移植自 Python 参考实现。

### 特性

* 🦀 纯 Rust
* 🎮 wgpu GPU 加速
* 🌍 跨平台 GPU 支持
* 🖥️ Windows / macOS / Linux
* ⚡ CPU 回退
* 📦 离线本地推理
* ⏱️ 逐时间单元 / 逐句起止时间戳
* 🗣️ 多语言——取决于检查点词表的覆盖范围
* 📄 JSON / SRT / ASS 卡拉OK 输出
* 🧩 CLI + Rust 库

### 安装

作为 Cargo 依赖：

```toml
[dependencies]
ctc-forced-aligner-wgpu = { git = "https://github.com/eclipse005/ctc-forced-aligner-wgpu.git" }
```

或从源码构建 CLI：

```bash
git clone https://github.com/eclipse005/ctc-forced-aligner-wgpu.git
cd ctc-forced-aligner-wgpu
cargo build --release        # target/release/align
```

| Feature | 说明 |
|---------|------|
| `alloc-stats` | 统计 `alloc_stats::Stats` 的分配，输出每块音频的 live / 峰值。默认关闭：每次分配要三次原子读改写，生产运行并不需要。以 `--features alloc-stats` 构建并设置 `CTC_ALLOC_STATS=1` 启用 |

### 模型下载

权重**不在**本仓库内。请下载检查点（版权归原作者）：

```python
from huggingface_hub import snapshot_download
snapshot_download('aadel4/omniASR-CTC-300M-v2',
                  local_dir='models/omniASR-CTC-300M-v2-hf')
```

用 `--model` 指向它，或设置 `CTC_MODEL_DIR`。

默认存储格式为 `f32`；`f16` 与 `bf16` 检查点同样接受，且为**无损**扩展。

### 快速上手

```bash
align --audio speech.wav --text "hello world" --model models/omniASR-CTC-300M-v2-hf
align --audio speech.wav --text-file transcript.txt --format srt --output out.srt
```

| 选项 | 说明 |
|------|------|
| `--audio <file>` | 音频文件（WAV） |
| `--text <file/text>` | 文稿：若指向已存在的文件则读取，否则按原文处理（可以包含斜杠）。 |
| `--text-file <file>` | 明确读取 UTF-8 文稿文件；文件不存在或不可读时报错。不得与 `--text` 同时使用。 |
| `--model <dir>` | 模型目录，或 `CTC_MODEL_DIR` 环境变量 |
| `--device <spec>` | `auto`（默认：先独显再集显，都打不开才用 CPU）、`cpu`、`gpu`（先独显再集显，没有就报错）、`vulkan[:i]`、`dx12[:i]`、`#n`，或名称子串 |
| `--window <sec>` | 显存与吞吐；**不影响时间戳**（默认 `30`）。上限约 90 s，受单次前向的显存限制 |
| `--context <sec>` | 窗口两侧的编码器重叠（默认 `2`，下限约 1.3，须覆盖位置卷积感受野） |
| `--format <json\|srt\|ass>` | `json` 为完整对齐（默认）；`srt` 为字幕；`ass` 为卡拉OK，逐字扫光 |
| `--ass-res <WxH>` | 仅 `ass`：**视频**的分辨率（默认 `1920x1080`）——对齐器只看到波形，猜不出来 |
| `--ass-font <name>` | 仅 `ass`：字体名（默认 `Malgun Gothic`）；字号固定 |
| `--output <path>` | 写入此路径（默认打印到 stdout） |
| `--list-devices` | 列出本机可用的 wgpu 适配器 |

仅支持 WAV；16 kHz 单声道是模型的原生采样率，其它采样率会自动转换。时间戳落在 20 ms 网格上（模型的帧率）。`--window` 与 `--context` 是显存/吞吐旋钮，改动它们不影响时间戳。

`json`（默认）在顶层报告三样东西：`text`（原文，一字未改）、`tokens`（每个时间单元的 `text`、`start`、`end`、`space_before`、`score`、`inferred`）、`segments`（同样的起止时间，按句子组织）。时间单元在以空格分词的文字里是一个词，在不分词的文字里（中文、日语）是一个字，按字符运行判定；标点被钉在前一个 token 的结束点上。`inferred: true` 表示该单元因检查点词表里没有某个字符、时长是插值出来的；一个字符都没实测到时 `score` 为 `null`。

### 库

```rust
use ctc_forced_aligner_wgpu::{Aligner, DeviceSelector};

let aligner = Aligner::load_on(std::path::Path::new("model"),
                               DeviceSelector::parse("auto")?)?;
let out = aligner.align(std::path::Path::new("speech.wav"), "hello world", Some(30.0), 2.0, None)?;
for t in &out.tokens {
    println!("{:.3}s - {:.3}s  {}", t.start, t.end, t.piece);
}
```

API 的核心就这些：`Aligner` 加载与运行、`AlignOutput` 读结果、`DeviceSelector` 选设备、`list_targets` 列设备。字幕由 `views::build_cues` 经 `render::srt` 或 `render::ass` 渲染。完整 API 见 `cargo doc`。

### 为什么用 wgpu？

不依赖 CUDA、ROCm 或其他特定厂商的运行时，本项目用 **wgpu** 作为统一的 GPU 抽象层。

这样可以为不同平台和不同 GPU 厂商构建同一套 Rust 对齐运行时。

### 项目状态

🚧 **积极开发中**

性能和硬件兼容性仍在针对不同 GPU 持续优化与测试。

### 相关项目

* [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) — 模型家族
* [MahmoudAshraf97/ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner) — 本项目移植所依据的 Python 参考实现
* [fa-bench](https://github.com/olewave/fa-bench) — 有公开数字的强制对齐基准
* [wgpu](https://github.com/gfx-rs/wgpu)
* [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) — 语音识别（转录）
* [qwen3-aligner-wgpu](https://github.com/eclipse005/qwen3-aligner-wgpu) — Qwen3 强制对齐

### 许可

Apache-2.0。

算法移植自 [MahmoudAshraf97/ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner)，其代码为 BSD 2-Clause 许可。

本仓库是加载并运行已公开发布的 omniASR-CTC 权重的**独立 Rust 推理实现**——并非 Meta 官方发布，与原作者无隶属关系。模型权重版权归其各自所有者。
