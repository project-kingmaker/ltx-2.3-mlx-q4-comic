# 🎨 LTX-2.3 MLX Q4 Comic — Comic Illustration Video Diffusion LoRA

[![Hugging Face Models](https://img.shields.io/badge/🤗%20Models-Hugging%20Face%20Hub-orange.svg?style=for-the-badge&logo=huggingface)](https://huggingface.co/models?search=itslenoid%2Fltx-2.3-mlx-q4-comic)
[![Framework: MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%20Native-000000.svg?style=for-the-badge&logo=apple)](https://github.com/ml-explore/mlx)
[![Base Model: LTX-2.3 q4](https://img.shields.io/badge/Base%20Model-LTX--2.3%20q4-blue.svg?style=for-the-badge)](https://huggingface.co/dgrauet/ltx-2.3-mlx-q4)
[![Trained With: visionary](https://img.shields.io/badge/Trained%20With-visionary-purple.svg?style=for-the-badge&logo=github)](https://github.com/project-kingmaker/visionary)
[![Dataset: Comic Illustration](https://img.shields.io/badge/Dataset-86%20Illustrations-yellow.svg?style=for-the-badge&logo=huggingface)](https://huggingface.co/datasets/itslenoid/comic-illustration-dataset)
[![License: LTX-2.3](https://img.shields.io/badge/License-LTX--2.3%20Community-blue.svg?style=for-the-badge)](https://huggingface.co/dgrauet/ltx-2.3-mlx-q4)

> **A domain-specialized comic illustration LoRA and multi-strength fused model series for `LTX-2.3` (4-bit MLX), trained and fused end-to-end on 16 GB Apple Silicon (M1 Pro) using [`visionary`](https://github.com/project-kingmaker/visionary).**

---

## 🎯 Executive Summary

General-purpose video diffusion models routinely drift toward photorealism, smooth 3D shading, or inconsistent linework when prompted for stylized comic art — even when style keywords are repeated in the prompt.

**`ltx-2.3-mlx-q4-comic`** demonstrates end-to-end **stylistic video diffusion fine-tuning and weight fusion on consumer Apple Silicon**:
- **Domain Specialization**: Distills bold monochrome ink linework, high-contrast comic shading, and graphic novel framing from [`itslenoid/comic-illustration-dataset`](https://huggingface.co/datasets/itslenoid/comic-illustration-dataset) (86 curated illustrations) into `dgrauet/ltx-2.3-mlx-q4` via the `COMICS` trigger token.
- **Engineered for 16 GB Unified Memory**: Trained natively on an M1 Pro (16 GB RAM) using [**`visionary`**](https://github.com/project-kingmaker/visionary) with 4-bit Gemma 3 4B text encoding, gradient checkpointing, `LTX2_DIT_EVAL_EVERY=16` Metal sync tuning, and `caffeinate -i` GPU watchdog protection.
- **Multi-Strength Weight Fusion**: Provides both the standalone LoRA adapter (`~321 MB`) and three pre-fused quantized `transformer.safetensors` checkpoints (`1.0×`, `1.5×`, `2.0×`) so users can dial in style intensity with zero runtime adapter overhead.

---

## 📦 Model Family & Artifact Matrix

All model artifacts are open and hosted on the Hugging Face Hub:

| Model Format | Repository | Runtime / Target | Precision / Size | Recommended Use Case |
|---|---|---|---|---|
| **📦 MLX LoRA Adapter** | [`itslenoid/ltx-2.3-mlx-q4-comic-lora`](https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora) | Apple Silicon (`ltx-2-mlx`) | LoRA (`r=16`) / **~321 MB** | **Mac.** Lightweight adapter (`lora_weights_step_00050.safetensors`) when `ltx-2.3-mlx-q4` is already cached. |
| **⚡ Fused 1.0×** | [`itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1x`](https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1x) | Apple Silicon (`ltx-2-mlx`) | 4-bit / **~29 GB** | **Recommended Starting Point.** Balanced 1:1 LoRA blend baked into `transformer.safetensors`. |
| **⚡ Fused 1.5×** | [`itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1.5x`](https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1.5x) | Apple Silicon (`ltx-2-mlx`) | 4-bit / **~29 GB** | **Stronger Stylization.** 50% stronger comic ink & contrast influence while retaining prompt structure. |
| **⚡ Fused 2.0×** | [`itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-2x`](https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-2x) | Apple Silicon (`ltx-2-mlx`) | 4-bit / **~29 GB** | **Maximum Style Saturation.** 2× LoRA delta for heavy graphic-novel linework and stylized motion. |

---

## 🎨 Style & Prompt Transformation: Base vs. Fused Series

Using the trigger token **`COMICS`** activates the learned illustration aesthetic across different fusion strengths:

| Prompt Query | Base `dgrauet/ltx-2.3-mlx-q4` | Fused `1.0×` | Fused `1.5×` | Fused `2.0×` |
|---|---|---|---|---|
| *"COMICS, comic illustration, monochrome ink style, a detective standing under a streetlamp in the rain"* | Renders a semi-realistic or soft cinematic night scene with photographic lighting and minimal ink texture. | **Balanced comic framing.** Introduces crisp ink outlines and graphic-novel contrast while preserving full scene geometry. | **Pronounced ink & hatching.** Stronger monochrome contrast, bolder silhouettes, and stylized rain streaks. | **Maximum comic saturation.** Heavy graphic-novel inkwork and high-contrast chiaroscuro across every frame. |
| *"COMICS, dynamic action pose, bold line art, dramatic shadows"* | Defaults to generic 3D/CGI character shading with smooth gradients. | **Clean 2D comic aesthetic.** Flat graphic fills and clear contour lines without photographic drift. | **High-impact graphic style.** Exaggerated shadow blocks and expressive comic-book line weight. | **Pure stylized illustration.** Strongest adherence to dataset linework; best paired with concise, direct prompts. |

---

## 🛠️ Quick Start

### Prerequisites

- macOS with Apple Silicon (M-series, 16 GB+ unified memory recommended)
- [`ltx-2-mlx`](https://github.com/dgrauet/ltx-2-mlx) installed via `uv`
- `COMICS` trigger word included in your prompt

### Option 1: Pre-Fused Standalone Model (`1.0×` / `1.5×` / `2.0×`)

Download any pre-fused `transformer.safetensors` checkpoint (`-1x`, `-1.5x`, or `-2x`) and generate video directly:

```bash
# 1. Download a pre-fused model (1x, 1.5x, or 2x)
uv run python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1x',  # or -1.5x / -2x
    repo_type='model',
    local_dir='./fused_model',
)
"

# 2. Generate a 25-frame comic-style clip
cd ltx-2-mlx
caffeinate -i LTX2_COMPUTE_DTYPE=float16 uv run ltx-2-mlx generate \
    --prompt "COMICS, comic illustration, monochrome ink style, a lone figure on a rooftop at night" \
    --model ../fused_model/transformer.safetensors \
    -H 480 -W 704 -f 25 --frame-rate 25 \
    -o output.mp4
```

### Option 2: Base Model + Standalone LoRA Adapter

If you already have `dgrauet/ltx-2.3-mlx-q4` cached locally, download only the `~321 MB` LoRA adapter (`lora_weights_step_00050.safetensors`):

```bash
# 1. Download the LoRA adapter
uv run python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'itslenoid/ltx-2.3-mlx-q4-comic-lora',
    repo_type='model',
    local_dir='./comic_lora',
)
"

# 2. Run inference with the LoRA applied to the base model
cd ltx-2-mlx
caffeinate -i LTX2_COMPUTE_DTYPE=float16 uv run ltx-2-mlx generate \
    --prompt "COMICS, comic illustration, monochrome ink style, dramatic close-up portrait" \
    --model ~/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest/transformer.safetensors \
    --lora ../comic_lora/lora_weights_step_00050.safetensors \
    -H 480 -W 704 -f 25 --frame-rate 25 \
    -o output_lora.mp4
```

---

## 🔬 Training Architecture & Hardware Engineering (`visionary`)

The entire preprocessing, LoRA fine-tuning, and multi-strength fusion pipeline was driven by [**`visionary`**](https://github.com/project-kingmaker/visionary), a playbook and toolkit for training `LTX-2.3` LoRAs within **16 GB Apple Silicon** unified memory.

```
┌──────────────────────────────────────┐
│  Comic Illustration Dataset (86 imgs)│
│  ffmpeg → 25-frame MP4s + COMICS txt │
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│      visionary Preprocessing         │
│  - Gemma 3 4B (4-bit) Text Embeddings│
│  - LTX-2.3 VAE Latent Encoding       │
│  - caffeinate -i Watchdog Protection │
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│   16 GB MLX LoRA Training (50 steps) │
│  - Rank 16, Alpha 16 (q/k/v/out.0)   │
│  - Gradient Checkpointing Enabled    │
│  - LTX2_DIT_EVAL_EVERY=16            │
└──────────────────┬───────────────────┘
                   │
        ┌──────────┴──────────────────────┐
        ▼                                 ▼
┌───────────────────────┐   ┌───────────────────────────┐
│   Standalone LoRA     │   │  Multi-Strength Fusion    │
│ lora_weights_step_50  │   │  W_fused = W_base + s·BA  │
│      (~321 MB)        │   │  1.0×  |  1.5×  |  2.0×   │
└───────────────────────┘   └───────────────────────────┘
```

### Technical Hyperparameters & Metrics

| Hyperparameter / Metric | Specification |
|---|---|
| **Training Toolkit** | [`project-kingmaker/visionary`](https://github.com/project-kingmaker/visionary) + [`dgrauet/ltx-2-mlx`](https://github.com/dgrauet/ltx-2-mlx) |
| **Target Hardware** | Apple Silicon M1 Pro (**16 GB Unified Memory**) |
| **Base Model** | `dgrauet/ltx-2.3-mlx-q4` (4-bit quantized) |
| **Text Encoder** | `mlx-community/gemma-3-4b-it-4bit` (4-bit to fit 16 GB RAM) |
| **Dataset & Trigger** | [`itslenoid/comic-illustration-dataset`](https://huggingface.co/datasets/itslenoid/comic-illustration-dataset) (86 images → 25-frame MP4s, trigger: `COMICS`) |
| **Resolution / Frames** | `704 × 480`, 25 frames @ 25 fps |
| **LoRA Rank ($r$) / Alpha ($\alpha$)** | $r = 16$, $\alpha = 16$ (`dropout = 0.0`) |
| **Targeted Projections** | `to_q`, `to_k`, `to_v`, `to_out.0` |
| **Optimizer & Schedule** | Linear decay (`start_factor: 1.0 → end_factor: 0.1`), $\eta = 3.0\times 10^{-4}$, 50 steps |
| **Memory & Watchdog Defenses** | Gradient checkpointing (`true`), `LTX2_DIT_EVAL_EVERY=16`, `caffeinate -i`, validation disabled |
| **Training Throughput** | ~174 seconds/step (~2.4 hours total), initial loss ~0.50 |
| **Fusion Formula** | $\delta W = \text{strength} \times (B \cdot A)$, $W_{\text{fused}} = W_{\text{base}} + \delta W$ at `1.0×`, `1.5×`, `2.0×` |

---

## 💼 Technical Competencies Demonstrated

This project highlights hands-on capabilities across resource-constrained generative video and MLX engineering:

- **16 GB Apple Silicon Video Diffusion Fine-Tuning**: Fitting `LTX-2.3` + `Gemma 3 4B` LoRA training into 16 GB unified memory via 4-bit text encoding, gradient checkpointing, and Metal sync interval tuning (`LTX2_DIT_EVAL_EVERY=16`).
- **macOS GPU Watchdog & Session Resilience**: Preventing silent Metal timeouts and idle-sleep kills during multi-hour training and fusion runs using `caffeinate -i` and resumable preprocessing pipelines.
- **Quantized LoRA Weight Fusion**: Dequantizing 4-bit base transformer weights, baking in scaled LoRA deltas ($1.0\times$, $1.5\times$, $2.0\times$), and re-quantizing into standalone `~29 GB` `transformer.safetensors` artifacts.
- **Dataset Preparation & Trigger Engineering**: Converting still comic illustrations into 25-frame silent video clips and aligning captions around a dedicated `COMICS` trigger token.
- **Multi-Variant Hub Distribution**: Publishing both lightweight modular LoRA weights (`~321 MB`) and ready-to-run fused models across four Hugging Face repositories.

---

## 📚 References & Acknowledgments

- **Training Playbook & Fusion Scripts**: [project-kingmaker/visionary](https://github.com/project-kingmaker/visionary)
- **MLX Video Diffusion Trainer**: [dgrauet/ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx)
- **Base Model**: [dgrauet/ltx-2.3-mlx-q4](https://huggingface.co/dgrauet/ltx-2.3-mlx-q4)
- **Text Encoder**: [mlx-community/gemma-3-4b-it-4bit](https://huggingface.co/mlx-community/gemma-3-4b-it-4bit)
- **Training Dataset**: [itslenoid/comic-illustration-dataset](https://huggingface.co/datasets/itslenoid/comic-illustration-dataset)
- **Apple Silicon Framework**: [Apple Machine Learning Research (MLX)](https://github.com/ml-explore/mlx)

---

## 📄 License

This repository and model series inherit the **LTX-2.3 / Lightricks Community License** from [`dgrauet/ltx-2.3-mlx-q4`](https://huggingface.co/dgrauet/ltx-2.3-mlx-q4).
