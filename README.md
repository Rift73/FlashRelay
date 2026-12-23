# FlashRelay: Fast, High-Fidelity 2× Image Super-Resolution

Rift73 | Technical guide & architecture overview | Updated 24 December 2026

[Typeset paper (PDF)](FlashRelay.pdf) · [Research compendium (PDF)](research.pdf) · [Architecture (`flashrelay_arch.py`)](flashrelay_arch.py) · [TensorRT converter](converter/README.md) · [License](LICENSE)

---

### What is FlashRelay?

**FlashRelay** is a 2× single-image super-resolution Transformer built to recover sharp line art, delicate halftone and screentone patterns, and clean smooth gradients — while running fast enough for real-time use (**~12.1 ms** per `576×576 → 1152×1152` frame on an RTX 5090 in TensorRT, with **8.53M** raw / **8.51M** export-folded parameters).

Super-resolution models usually hit four hard trade-offs:
- Working on every individual pixel is accurate, but painfully slow for attention layers.
- Grouping `2×2` pixels into half-resolution tiles makes attention 4× faster, but introduces subtle grid seams along diagonal edges.
- Small local windows keep speed high, but miss repeating textures across the image.
- Unconstrained RGB output heads learn to paint color from sharp brightness edges — which looks fine on clean edges, but leaks false color onto neutral dark halftone dots overlapping soft color gradients (such as blush over screentone).

FlashRelay solves all four at once with **five clean building blocks** explained below in plain language alongside their exact math and dimensions.

```mermaid
flowchart TB
  X["Input RGB image<br/>B × 3 × H × W"] --> M["Subtract RGB mean + 3×3 full-res stem (16 ch)"]
  M --> P0["Primary grid: Origin (0,0)<br/>2×2 pixel-packed · C=128 · H/2 × W/2"]
  M --> P1["Companion grid: Origin (1,1)<br/>shifted +1 px diagonally · synced at G0, G2, G4"]
  P0 --> TRUNK["Main Trunk: Groups G0–G4 (33 blocks)<br/>Near (8×8) + Far (32×32) Bifocal Attention & 5× Tile-Routed Attention"]
  P1 <-->|"Phase Crossings & Reverse Projections"| TRUNK
  TRUNK --> ATD["Regional Texture Dictionary (Flash-ATD)<br/>64 learned texture slots over 192×192 input-pixel regions"]
  ATD --> G5["Synthesis Stage: Group G5 (13 blocks)<br/>Full-res feature bridge · 4× Tile-Routed Attention · 3-tap readout"]
  G5 --> REF["Serial Refinement Pair (2 blocks)<br/>Joint synthesis state refinement (48 blocks total)"]
  REF --> HEAD["Native-Lattice Contour Head<br/>Affine-locked luma + chroma-anchored opponent transport"]
  X -->|"Native 3×3 & 7×7 color cues + 2× Bicubic base"| HEAD
  HEAD --> OUT["Upscaled RGB image<br/>B × 3 × 2H × 2W"]
```

*Figure 1. End-to-end data flow in FlashRelay: two overlapping half-resolution grids drive a 33-block trunk, a regional 64-slot texture dictionary, a 13-block multi-tap synthesis stage, 2 serial refinement blocks, and a native-lattice contour reconstruction head.*

---

## 1  Overview and Model Spec

Instead of predicting a full output image from scratch, FlashRelay starts from a standard 2× bicubic upscale of the input and focuses all 48 Transformer blocks on predicting the missing high-frequency detail (**residual learning**). Internally, any input `x` of shape `B × 3 × H × W` is reflect-padded to a multiple of 4 (where boundaries allow), mean-shifted by RGB `(0.4488, 0.4371, 0.4040)`, processed by the backbone and native-lattice reconstruction head `R`, and added to the FP32 2× bicubic base:

$$y = \operatorname{Bicubic}_{2\times}(x) + R(x) \tag{1}$$

| Property | Specification |
|---|---|
| Factory / scale | `flashrelay(scale=2, use_check=False)` (2× upscaling, single self-contained `flashrelay_arch.py`) |
| Token grid | Dual-origin `PixelUnshuffle(2)` (`H/2 × W/2`), aligned to `(0, 0)` and `(1, 1)` |
| Width & FFN | `128` channels; `128`-channel `3×3` depthwise spatial-gated FFN |
| Attention heads | `4` heads (`24` content dims + `8` 2D Fourier wave dims = `32` Q/K dims; `32` V dims) |
| Trunk (`G0–G4`) | `5` groups, depths `(7, 6, 7, 6, 7)` — `33` blocks |
| Synthesis (`G5`) | `13` blocks with full-resolution chart bridge and 3-tap difference readout |
| Refinement (`refine`) | `2` serial bifocal blocks operating directly on the joint synthesis state |
| Reconstruction (`finish`) | Single native-lattice `ContourHead` (affine-locked luma + signed chroma-anchored transport) |
| Total depth & size | `48` active blocks · **`8.53M`** raw trainable (`8,527,745`) / **`8.51M`** folded (`8,512,385`) parameters |

---

## 2  How the Five Core Ideas Work

### 2.1  Two Overlapping Pixel Grids (Dual-Origin Packing)

- **Plain-English idea:** Packing every `2×2` block of input pixels into one token (`PixelUnshuffle(2)`) shrinks the image grid by 4× so the Transformer runs at high speed. The catch is that tile borders always fall on even pixel coordinates `(0, 0)`, which can split a thin line or fine dot pattern right down the middle. FlashRelay fixes this by running a **second, companion grid shifted diagonally by 1 pixel** `(1, 1)` — like laying two sheets of graph paper half a square apart so no edge ever falls exclusively on a seam.
- **Exact mechanics:** A `3×3` full-resolution stem extracts `16` channels and concatenates them with the `3` mean-shifted RGB channels (`19` channels total). A shared `3×3` stem convolution packs this into two `128`-channel `H/2 × W/2` streams: the **primary stream** at origin `(0, 0)` and the **companion stream** shifted by `(+1, +1)`. The companion stream stays synchronized with the primary trunk through `PhaseCrossing` modules after groups `G0`, `G2`, and `G4`, refines through a dedicated FFN before `G4` crossing, and injects reverse-projected updates back into the primary trunk at `G2` and `G4`.

### 2.2  Near + Far Vision in Every Block (Bifocal Attention)

- **Plain-English idea:** Restoring an image needs two kinds of sight simultaneously: a magnifying glass for crisp edges and a wide-angle view for repeating textures, shadows, and halftones. Rather than forcing every layer to choose one or pay for both everywhere, each FlashRelay block splits its 4 attention heads into **near-sighted heads** (tiny `8×8` token windows) and **far-sighted heads** (wide `32×32` token windows).
- **Exact mechanics:**
  - Each block normalizes tokens in FP32 and produces `Q`, `K`, `V`, and a sigmoid output gate through one unified linear layer (`448` channels) with per-row weight normalization on `Q`, `K`, and the gate.
  - **Near heads (`8×8` windows = `16×16` input pixels):** capture fine edge geometry, alternating shifts of `0` and `4` tokens across consecutive blocks.
  - **Far heads (`32×32` windows = `64×64` input pixels):** capture broader texture and tone, alternating shifts of `0` and `16` tokens.
  - **Head allocation:** the first block (`G0.0`) uses `(4 near, 0 far)` to lock in clean local edges; most trunk blocks use `(2 near, 2 far)`, shifting to `(1 near, 3 far)` in deep synthesis blocks of `G4` and `G5`.
  - **Bounded Q/K normalization & zero-table 2D position waves:** both near and far heads apply bounded per-head content normalization ($\sqrt{2}\,x / \sqrt{1 + \operatorname{mean}(x^2)}$) before concatenating `8` stationary 2D Fourier channels (`4` learned 2D frequencies per head with bounded cosine and sine amplitudes) onto the `24` content channels of `Q` and `K` [5]. Because standard scaled dot-product attention multiplies those wave lanes directly, the network gets exact 2D relative position awareness without storing or indexing a lookup table.
  - **Smooth-query safeguard (`G1.2` far head `H2`):** on high-contrast halftone screens, per-pixel dot swings can drown out subtle wide-area color washes. On `G1.2`'s far head `H2`, a lightweight spatially gated blend $(1 - \lambda) Q + \lambda \bar{Q}_{W32}$ (where $\lambda = \sigma(\operatorname{Linear}(y))$ and $\bar{Q}_{W32}$ is the `32×32` window mean query) lets smooth regions pool clean wide-area context while sharp edges keep full per-pixel queries.
  - **Spatial-Gated FFN:** each block finishes with a `3×3` depthwise spatial-gated feed-forward network (`128` channels) using FP32 inner gate normalization.

```mermaid
flowchart LR
  subgraph BIFOCAL["1. Bifocal Attention (W8 + W32)"]
    direction TB
    B1["Unified Q/K/V/Gate projection<br/>with row weight norm + bounded Q/K"] --> B2["Near heads: 8×8 windows (16×16 px)<br/>Far heads: 32×32 windows (64×64 px)"]
    B2 --> B3["8 Fourier wave lanes<br/>+ sigmoid gate + DW3×3 FFN"]
  end
  subgraph IET["2. Tile-Routed Attention (Flash-IET · 9 Blocks)"]
    direction TB
    I1["Seed: score 16 nearby/dilated 16×16 tiles<br/>keep self + top-3 donors (1,024 keys)"] --> I2["Reuse: inherit donor IDs<br/>zero search overhead"]
    I1 --> I3["Explore: 2-hop jump via top-2 donors<br/>rerank up to 11 tiles → top-3 + self"]
  end
  subgraph ATD["3. Regional Dictionary (Flash-ATD · G4 Exit)"]
    direction TB
    A1["Soft-match each 32×32 tile<br/>into 64 learned texture slots"] --> A2["Pool across 3×3 tiles<br/>192×192 input-pixel view"]
    A2 --> A3["Gated cosine readout<br/>added back to trunk"]
  end
```

*Figure 2. FlashRelay's three spatial context mechanisms: dense split-head bifocal attention, two-hop tile-routed sparse attention (Flash-IET), and zero-sort regional dictionary pooling (Flash-ATD).*

### 2.3  Smart Long-Distance Lookup (Tile-Routed Attention / Flash-IET)

- **Plain-English idea:** Even a `64×64` pixel window cannot reach a matching patch of hair, fabric, or halftone pattern across the image — yet comparing every pixel against the whole image is too slow. Instead, nine deep blocks group tokens into `16×16` tiles, summarize each tile with a compact fingerprint, and fetch only the **3 most similar donor tiles** (plus self) using a three-step relay: **Seed → Reuse → Explore**.
- **Exact mechanics:** Used in 9 blocks — three in `G2` (`seed`, `reuse`, `explore`), two in `G4` (`seed`, `explore`), and four in `G5` (`seed`, `reuse`, `explore`, `reuse`) [4]:
  1. Tokens are grouped into `16×16` tiles (`256` tokens each) and summarized by L2-normalized mean query and key descriptors.
  2. **Seed** blocks score a fixed 16-neighbor candidate pool (8 immediate neighbors + 8 dilated probes) with a distance penalty and deterministic lexicographic tie-breaking, keeping each tile's self tile plus its top-3 donors (`1,024` keys total) and recording per-tile attention mass.
  3. **Reuse** blocks inherit the upstream donor tile IDs directly at zero routing cost.
  4. **Explore** blocks jump **two hops** by taking the union of the donor lists from the top-2 non-self seed neighbors by attention mass (up to 11 unique candidates) and reranking the top 3 plus self.
  5. **Exact relative position across any tile jump:** because the 8 Fourier lanes are pure cosines and sines, shifting a donor tile by $\Delta = 16(t_k - t_q)$ simply rotates its local wave lanes algebraically with no global bias table:

$$B(u,\, v + \Delta) = \sum_{f=1}^{4} \Big[\, a_f \cos\!\big(\omega_f^\top (u - v - \Delta)\big) + b_f \sin\!\big(\omega_f^\top (u - v - \Delta)\big) \,\Big] \tag{2}$$

### 2.4  Shared Regional Texture Palette (Regional Flash-ATD)

- **Plain-English idea:** Large image areas share recurring building blocks — paper grain, skin tones, foliage, or regular halftone grids. At the end of the main trunk (`G4`), FlashRelay builds a **64-slot texture palette** over wide `192×192` input-pixel regions and blends matching textures back into every token, without expensive sorting operations.
- **Exact mechanics:** `RegionalFlashATD` [3] normalizes tokens inside each `32×32` tile, computes soft cosine affinities against 64 learned dictionary keys (inverse-temperature headroom up to `16.0`, initialized at `4.0`), accumulates weighted token sums and weights over a `3×3` neighborhood of tiles (`96×96` tokens = `192×192` input pixels), adds learned residual dictionary values, and broadcasts the result back through a bounded per-channel gate ($3\tanh(g / 3)$, folded cleanly at export).

### 2.5  Multi-Tap Synthesis, Serial Refinement & Native-Lattice Contour Head

- **Plain-English idea:** Before writing final pixels, FlashRelay pulls full-resolution stem details back into the deep features, takes three intermediate snapshots across a 13-block synthesis stage, runs two serial refinement blocks directly on the joint synthesis state, and decodes through a **single native-lattice contour head** where brightness and color follow strict physical rules:
  - **Clean brightness without grid artifacts:** `AffineConv` lifts half-resolution features to native resolution and predicts direct luminance using an orthonormal 27-basis filter that cancels phase-dependent subpixel bias on smooth slopes, preventing checkerboard/grid shimmer.
  - **Color anchored strictly to real color evidence:** instead of letting mixed brightness features paint arbitrary RGB deltas, `NativeTransport` builds color corrections strictly from signed local input color differences (`R−G`, `B−G`) over an inner `3×3` and outer `7×7` stencil, plus a bounded pixel-axis correction and common subpixel shift (for 4:2:0 chroma realignment). When the input color is constant, every color correction collapses identically to zero — preventing dark halftone dots from inventing false colored spots while still sharpening genuine colored strokes and fine screentones.
- **Exact mechanics:**
  - **Feature-chart bridge & 3-tap synthesis (`G5`):** A bridge combines the pixel-shuffled trunk with the 16-channel full-resolution stem map (`chart_e`, spectral cap $\rho = 8.0$) and repacks to `H/2 × W/2`. Thirteen blocks emit taps at blocks `4, 8, 12, 13` into a 3-tap difference residual (`synth_0`, `synth_1`, `g5_proj13`, `cell2_theta`). Residual convolutions are preceded by affine-free FP32 RMS conditioning ($x / \sqrt{1 + \operatorname{mean}(x^2)}$) and training-time Schatten-8 spectral caps ($\rho = 2.0$ trunk/synthesis, $\rho = 4.0$ `conv_after` and `finish.mix`, $\rho = 6.0$ `finish.commands`).
  - **Serial refinement (`refine`):** `conv_after` combines the conditioned synthesis output with the packed stem skip (`first`), followed by two serial `BifocalBlock` layers (`refine.0` unshifted, `refine.1` shifted).
  - **Native-lattice reconstruction (`finish` = `ContourHead`):**
    1. `AffineConv(128, 32)` lifts the RMS-conditioned refinement state to native LR resolution (`32` ch), concatenated with the `16`-ch full-res stem and `16`-ch native contrast cues (`8` luma + `8` signed opponent-chroma hints) → `64` ch.
    2. A gated `3×3` mixer (`mix`, `64 → 96` ch with non-dying activation $0.75\,\operatorname{GELU}(a) + 0.25\,a$) updates the `32`-ch hidden state and emits a `16`-ch guide, concatenated with the `16`-ch stem (`64` ch).
    3. One unified `136`-channel FP32 command readout (`4` affine-locked direct luma + `64` luma transport + `2` common chroma flow + `2` inner/outer apertures + `56` signed opponent-chroma transport with ink DC attenuation + `8` affine-locked balance turn channels) drives `NativeTransport` in FP32 to produce the exact 2× RGB residual added onto the FP32 2× bicubic base.

---

## 3  Training Stability & Lossless Export Folding

Long super-resolution training runs (especially GAN fine-tuning) fail in two classic ways: tiny structural parameters move too slowly under a shared learning rate, while unbounded normalization gains and convolutions slowly inflate gradients over tens of thousands of steps. FlashRelay addresses both **at training time only**, then folds everything away for deployment:

- **SlowGain ×4:** Low-fan-in structural parameters (`3×3` depthwise convolutions, far Fourier wave amplitudes, and `stem_full`) are stored at `1/4` scale and multiplied by `4` on the fly ($W_{\text{eff}} = 4 W_{\text{opt}}$), letting them learn at the right pace under one uniform AdamW learning rate.
- **Smooth positive gain bounds:** LayerNorm weights and Q/K/Gate weight norms are smoothly bounded inside $(0.1,\, 2.5)$ with $f(1) = 1$ and $f'(1) = 1$, preventing runaway gain growth without hard clipping.
- **Training-time spectral caps & command DC attenuation:** Schatten-8 spectral caps ($\rho = 2.0$ trunk/synthesis, $\rho = 4.0$ tail/mix, $\rho = 6.0$ command readout, $\rho = 8.0$ chart bridge) and ink-command DC attenuation keep reconstruction gains well conditioned throughout training.
- **Zero-cost export folding:** Calling `prepare_for_export()` on a private eval copy collapses every SlowGain factor, smooth gain bound, spectral cap, ink DC attenuation, and row weight norm losslessly into plain static tensors — adding **zero** runtime overhead (`prepare_for_export()` is irreversible; always keep raw unfused checkpoints for training and resuming).

---

## 4  Usage and Deployment

### PyTorch and `traiNNer`

[flashrelay_arch.py](flashrelay_arch.py) is a single self-contained file requiring only PyTorch, and automatically registers `flashrelay` in `traiNNer`'s `ARCH_REGISTRY` when placed in `traiNNer/archs/` (`network_g: { type: flashrelay, scale: 2, use_check: true }`):

```python
import copy
import torch
from flashrelay_arch import flashrelay

model = flashrelay(scale=2)                         # Training (SlowGain x4 & bounds active)
model_lowmem = flashrelay(scale=2, use_check=True)  # Selective checkpointing (recommended for large patches)

# Fold SlowGain, bounds, spectral caps, and weight norms on a private eval copy before inference/export:
deploy = copy.deepcopy(model).eval()
deploy.prepare_for_export()
with torch.inference_mode():
    sr = deploy(torch.rand(1, 3, 256, 256))
```

Keep the raw unfused model and checkpoint for training and resuming; fold only private inference/export copies.

### CUDA Training Kernels & Selective Checkpointing

Optional portable CUDA training ops and kernels follow `traiNNer`'s directory layout ([traiNNer/ops/](traiNNer/ops/) and [traiNNer/csrc/flashrelay/](traiNNer/csrc/flashrelay/)), accelerating mixed-precision training (BF16 on RTX 30/40/50 and FP16 + `GradScaler` on RTX 20/30/40/50) with zero local-memory register spills across `sm_75, sm_80, sm_86, sm_89, sm_120 + PTX`.

To install in `traiNNer-redux` / `traiNNer-GUI`: copy `flashrelay_arch.py` into `traiNNer/archs/`, and copy `traiNNer/ops/` and `traiNNer/csrc/flashrelay/` into your `traiNNer/` folder (no `__init__.py` files are included, so existing files are not overwritten). Prebuild the 5-SM binary once, or let `flashrelay_ops.py` JIT-compile on first CUDA training run:

```bash
python traiNNer/csrc/flashrelay/build.py --audit
```

`FlashRelay` dispatches to the compiled kernels automatically during CUDA BF16 training and falls back cleanly to pure PyTorch otherwise (CPU, FP32 eval, ONNX/TensorRT export, or environments without `nvcc`). Setting `use_check=True` enables non-reentrant selective activation checkpointing across all 48 blocks (recomputing SDPA inside backward for exact compiled consistency, with zero graph breaks under `torch.compile(..., mode="default", fullgraph=True)`):

| Training mode (`4 × 192×192 → 384×384`, RTX 5090) | Peak allocated VRAM | Gradient rel-L2 vs FP32 | Cosine vs FP32 |
|---|---:|---:|---:|
| Pure PyTorch FP32 (`use_check=False`) | `22.21 GiB` | *(reference)* | `1.000000` |
| Compiled BF16 (`mode="default"`, `use_check=False`) | `10.27 GiB` | `0.0034` | `0.999994` |
| Compiled BF16 (`mode="default"`, `use_check=True`) | **`1.60 GiB`** | `0.0039` | `0.999993` |

### TensorRT Deployment

The [TensorRT converter](converter/README.md) (`flashrelay-convert`) exports any raw trained FlashRelay checkpoint into a self-contained `.engine` file with FlashRelay's bundled 5-SM CUDA plugin library (`SM75, SM80, SM86, SM89, SM120 + PTX`; 16 registered `FR_*` plugins, with `fr_contour.cu` compiled without `--use_fast_math` for exact FP32 transport precision) embedded directly inside the engine — so any application on the same TensorRT version loads it with **no external DLL or `.so`**:

```text
flashrelay-convert model.safetensors --size 576x576
flashrelay-convert model.safetensors --size 576x576 --test photo.png
```

Verified RTX 5090 FP32-I/O solo CUDA-graph replay performance (TensorRT 11.4, all 48 blocks + native FP32 contour epilogue fused):

| Build / Platform | Input → Output | Median Latency | Min / Mean / p95 | Constant-Ink Exactness (8-bit levels) | Replay Determinism |
|---|---|---:|---:|---:|---|
| Fixed `576×576` (WSL2 TRT 11.4, RTX 5090) | `576×576 → 1152×1152` | **`12.08 ms`** | `11.41 / 12.11 / 12.57 ms` | `0.000030` (`<= 0.002`) | Bit-exact across sessions |

---

## 5  Plain-English Glossary

| Term | Plain-English Meaning |
|---|---|
| **PixelUnshuffle-2 (`PU2`)** | Groups each `2×2` square of input pixels into a single half-resolution token, cutting token count by 4×. |
| **Dual-origin `(0,0)` / `(1,1)`** | Two overlapping `PU2` grids offset by 1 pixel diagonally so edges never get stranded on tile seams. |
| **Bifocal Attention (`W8 + W32`)** | Splits attention heads in every block between small `8×8` local windows (sharp edges) and wide `32×32` windows (textures and shading). |
| **Fourier wave lanes** | Eight extra cosine/sine channels appended to `Q` and `K` so FlashAttention knows exact 2D pixel offsets without a lookup table. |
| **Flash-IET (Tile-Routed Attention)** | Groups tokens into `16×16` tiles and attends only to self + the top-3 most similar tiles using *Seed → Reuse → Explore* two-hop search. |
| **Regional Flash-ATD** | A 64-slot learned texture palette pooled across `3×3` neighborhoods of `32×32` tiles (`192×192` input pixels), with zero token sorting. |
| **SlowGain** | A training-only 4× weight scaling trick that helps small structural layers train smoothly, then folds away losslessly before inference. |
| **Native-lattice Contour Head** | Decodes directly on the input pixel grid with an affine-locked brightness branch (no grid shimmer on smooth ramps) and a signed opponent-color transport branch anchored strictly to local input color differences (cannot invent false color on neutral dark dots). |

---

## References

[1] J. Liang, J. Cao, G. Sun, K. Zhang, L. Van Gool, and R. Timofte. SwinIR: Image Restoration Using Swin Transformer. *ICCV Workshops*, 2021. [arXiv:2108.10257](https://arxiv.org/abs/2108.10257).

[2] X. Chen, X. Wang, J. Zhou, Y. Qiao, and C. Dong. Activating More Pixels in Image Super-Resolution Transformer (HAT). *CVPR*, 2023. [arXiv:2205.04437](https://arxiv.org/abs/2205.04437).

[3] L. Zhang, Y. Li, X. Zhou, X. Zhao, and S. Gu. Transcending the Limit of Local Window: Advanced Super-Resolution Transformer with Adaptive Token Dictionary (ATD). *CVPR*, 2024. [arXiv:2401.08209](https://arxiv.org/abs/2401.08209).

[4] C. Meng, W. Long, and S. Gu. From Local Windows to Adaptive Candidates via Individualized Exploratory: Rethinking Attention for Image Super-Resolution (IET). 2026. [arXiv:2601.08341](https://arxiv.org/abs/2601.08341).

[5] D. Lee, S. Yun, J. Im, and Y. Ro. Rank-Factorized Implicit Neural Bias: Scaling Super-Resolution Transformer with FlashAttention. 2026. [arXiv:2603.06738](https://arxiv.org/abs/2603.06738).

[6] T. Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. *ICLR*, 2024. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).
