# FlashRelay: Fast, High-Fidelity 2× Image Super-Resolution

Rift73 | Technical guide & architecture overview | Updated 20 December 2026

[Typeset paper (PDF)](FlashRelay.pdf) · [Research compendium (PDF)](research.pdf) · [Architecture (`flashrelay_arch.py`)](flashrelay_arch.py) · [TensorRT converter](converter/README.md) · [License](LICENSE)

---

### What is FlashRelay?

**FlashRelay** is a 2× single-image super-resolution Transformer built to recover sharp line art, delicate halftone and screentone patterns, and clean smooth gradients — while running fast enough for real-time use (**~12.6 ms** per `576×576 → 1152×1152` frame on an RTX 5090 in TensorRT, with **8.76M** parameters).

Super-resolution models usually hit a hard trade-off:
- Working on every individual pixel is accurate, but painfully slow for attention layers.
- Grouping `2×2` pixels into half-resolution tiles makes attention 4× faster, but introduces subtle grid seams along diagonal edges.
- Small local windows keep speed high, but miss repeating textures across the image.

FlashRelay solves all three at once with **five clean building blocks** explained below in plain language alongside their exact math and dimensions.

```mermaid
flowchart TB
  X["Input RGB image<br/>B × 3 × H × W"] --> M["Subtract RGB mean + 3×3 full-res stem (16 ch)"]
  M --> P0["Primary grid: Origin (0,0)<br/>2×2 pixel-packed · C=128 · H/2 × W/2"]
  M --> P1["Companion grid: Origin (1,1)<br/>shifted +1 px diagonally · synced at G0, G2, G4, G5"]
  P0 --> TRUNK["Main Trunk: Groups G0–G4 (33 blocks)<br/>Near (8×8) + Far (32×32) Bifocal Attention & 5× Tile-Routed Attention"]
  P1 <-->|"Phase Crossings & Reverse Projections"| TRUNK
  TRUNK --> ATD["Regional Texture Dictionary (Flash-ATD)<br/>64 learned texture slots over 192×192 input-pixel regions"]
  ATD --> G5["Synthesis Stage: Group G5 (13 blocks)<br/>Full-res feature bridge · 4× Tile-Routed Attention · 3-tap readout"]
  G5 --> TAIL["Dual-Origin Tail Fusion<br/>unpack & blend (0,0) + (1,1) grids with non-dying activation"]
  P1 --> TAIL
  TAIL --> EXIT["Exit Refinement Tower (2 blocks)<br/>2×2 Haar wavelet feedback → Luma/Chroma detail head"]
  X -->|"2× Bicubic base image"| SUM["Add predicted detail & crop"]
  EXIT --> SUM
  SUM --> OUT["Upscaled RGB image<br/>B × 3 × 2H × 2W"]
```

*Figure 1. End-to-end data flow in FlashRelay: two overlapping half-resolution grids drive a 33-block trunk, a regional 64-slot texture dictionary, a 13-block multi-tap synthesis stage, and a 2-block Haar detail refinement tail.*

---

## 1  Overview and Model Spec

Instead of predicting a full output image from scratch, FlashRelay starts from a standard 2× bicubic upscale of the input and focuses all 48 Transformer blocks on predicting the missing high-frequency detail (**residual learning**). Internally, any input `x` of shape `B × 3 × H × W` is reflect-padded to a multiple of 4 (where boundaries allow), mean-shifted by RGB `(0.4488, 0.4371, 0.4040)`, processed by the backbone `R`, added to the bicubic base, and cropped back to `2H × 2W`:

$$y = \operatorname{crop}_{2H,2W}\!\left[\, R(x - \mu) + \operatorname{Bicubic}_{2\times}(x) \,\right] \tag{1}$$

| Property | Specification |
|---|---|
| Factory / scale | `flashrelay(scale=2)` (2× upscaling) |
| Token grid | Dual-origin `PixelUnshuffle(2)` (`H/2 × W/2`), aligned to `(0, 0)` and `(1, 1)` |
| Width & FFN | `128` channels; `128`-channel `3×3` depthwise spatial-gated FFN |
| Attention heads | `4` heads (`24` content dims + `8` 2D Fourier wave dims = `32` Q/K dims; `32` V dims) |
| Trunk (`G0–G4`) | `5` groups, depths `(7, 6, 7, 6, 7)` — `33` blocks |
| Synthesis (`G5`) | `13` blocks with full-resolution chart bridge and 3-tap difference readout |
| Exit tower | `2` refinement blocks + luma/chroma-separated Haar detail head |
| Total depth & size | `48` active blocks · **`8.763M`** folded parameters (`8.765M` legacy) |

---

## 2  How the Five Core Ideas Work

### 2.1  Two Overlapping Pixel Grids (Dual-Origin Packing)

- **Plain-English idea:** Packing every `2×2` block of input pixels into one token (`PixelUnshuffle(2)`) shrinks the image grid by 4× so the Transformer runs at high speed. The catch is that tile borders always fall on even pixel coordinates `(0, 0)`, which can split a thin line or fine dot pattern right down the middle. FlashRelay fixes this by running a **second, companion grid shifted diagonally by 1 pixel** `(1, 1)` — like laying two sheets of graph paper half a square apart so no edge ever falls exclusively on a seam.
- **Exact mechanics:** A `3×3` full-resolution stem extracts `16` channels and concatenates them with the `3` mean-shifted RGB channels (`19` channels total). A shared `3×3` stem convolution packs this into two `128`-channel `H/2 × W/2` streams: the **primary stream** at origin `(0, 0)` and the **auxiliary stream** shifted by `(+1, +1)`. The auxiliary stream stays synchronized with the primary trunk through `PhaseCrossing` modules after groups `G0`, `G2`, `G4`, and `G5`, injects reverse-projected updates back into the primary trunk at `G2` and `G4`, and averages with the primary stream during tail reconstruction.

### 2.2  Near + Far Vision in Every Block (Bifocal Attention)

- **Plain-English idea:** Restoring an image needs two kinds of sight simultaneously: a magnifying glass for crisp edges and a wide-angle view for repeating textures, shadows, and halftones. Rather than forcing every layer to choose one or pay for both everywhere, each FlashRelay block splits its 4 attention heads into **near-sighted heads** (tiny `8×8` token windows) and **far-sighted heads** (wide `32×32` token windows).
- **Exact mechanics:**
  - Each block normalizes tokens in FP32 and produces `Q`, `K`, `V`, and a sigmoid output gate through one unified linear layer (`448` channels) with per-row weight normalization on `Q`, `K`, and the gate.
  - **Near heads (`8×8` windows = `16×16` input pixels):** capture fine edge geometry, alternating shifts of `0` and `4` tokens across consecutive blocks.
  - **Far heads (`32×32` windows = `64×64` input pixels):** capture broader texture and tone, alternating shifts of `0` and `16` tokens.
  - **Head allocation:** the first block (`G0.0`) uses `(4 near, 0 far)` to lock in clean local edges; most trunk blocks use `(2 near, 2 far)`, shifting to `(1 near, 3 far)` in deep synthesis blocks of `G4` and `G5`.
  - **Bounded Q/K normalization & zero-table 2D position waves:** both near and far heads apply bounded per-head content normalization ($\sqrt{2}\,x / \sqrt{1 + \operatorname{mean}(x^2)}$) before concatenating `8` stationary 2D Fourier channels (`4` learned 2D frequencies per head with bounded cosine and sine amplitudes) onto the `24` content channels of `Q` and `K` [5]. Because standard scaled dot-product attention multiplies those wave lanes directly, the network gets exact 2D relative position awareness without storing or indexing a lookup table.
  - **Smooth-query safeguard (`G1.2` far head `H2`):** on high-contrast halftone screens, per-pixel dot swings can drown out subtle wide-area color washes (such as soft blush printed over screentones). On `G1.2`'s far head `H2`, a lightweight spatially gated blend $(1 - \lambda) Q + \lambda \bar{Q}_{W32}$ (where $\lambda = \sigma(\operatorname{Linear}(y))$ and $\bar{Q}_{W32}$ is the `32×32` window mean query) lets smooth regions pool clean color context while sharp edges keep full per-pixel queries.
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
- **Exact mechanics:** `RegionalFlashATD` [3] normalizes tokens inside each `32×32` tile, computes soft cosine affinities against 64 learned dictionary keys (inverse-temperature headroom up to `16.0`, initialized at `4.0`), accumulates weighted token sums and weights over a `3×3` neighborhood of tiles (`96×96` tokens = `192×192` input pixels), adds learned residual dictionary values, and broadcasts the result back through a zero-initialized bounded per-channel gate ($3\tanh(g / 3)$, folded cleanly at export).

### 2.5  Multi-Tap Synthesis & Luma/Chroma Detail Tail

- **Plain-English idea:** Before drawing final pixels, FlashRelay pulls full-resolution stem details back into the deep features, takes three intermediate snapshots across a 13-block synthesis stage so fine and coarse details reinforce one another, merges both `(0, 0)` and `(1, 1)` grids through an activation that can never permanently die at zero, and finishes with a color-safe detail head that keeps brightness edges and subtle color washes cleanly separated.
- **Exact mechanics:**
  - **Feature-chart bridge & 3-tap synthesis (`G5`):** A bridge combines the pixel-shuffled trunk with the 16-channel full-resolution stem map (`chart_e`, training-time Schatten-8 spectral cap $\rho = 8.0$) and repacks to `H/2 × W/2`. Thirteen blocks process this state in three segments, emitting taps at blocks `4, 8, 12, 13` into a 3-tap difference residual with a learnable blending scalar. Residual and bridge convolutions are preceded by affine-free FP32 RMS conditioning ($x / \sqrt{1 + \operatorname{mean}(x^2)}$) and training-time Schatten-8 spectral caps ($\rho = 2.0$ on trunk/synthesis convs, $\rho = 4.0$ on tail convs).
  - **Dual-origin tail with non-dying activation:** Both `(0, 0)` and `(1, 1)` streams unpack to full LR resolution, concatenate with the stem map, pass through a shared `3×3` mixer with per-origin bias (`tail_origin_bias`) and the non-dying activation $0.75\,\operatorname{GELU}(z) + 0.25\,z$ (global minimum slope $> 0.153$, preventing dead negative units), and average.
  - **Haar exit refinement & Luma/Chroma detail head:** A `2×2` Haar wavelet transform summarizes the averaged tail, mid-trunk side taps, and stem map into a feedback tensor for two dedicated exit blocks (`priv_block`, `priv_block_2`). Their residual feeds `SideTappedPhaseHead`, which splits its `48` hidden channels into three algebraically foldable branches:
    1. **32 brightness-detail channels** (luminance Haar AC, learned `3×3` depthwise gate),
    2. **8 smooth color-base channels** (zero-luma chroma DC, binomial-smoothed),
    3. **8 smooth color-detail channels** (zero-luma chroma Haar AC, binomial-smoothed depthwise gate),
    with both chroma branches projected through a fixed BT.601 zero-luma chroma basis so color predictions never leak false brightness stripes. At export, all three branches collapse mathematically into one `(12, 48, 3, 3)` convolution merged into `tail_last` at **zero extra TensorRT latency**, followed by `PixelShuffle(2)` and the 2× bicubic skip.

---

## 3  Training Stability & Lossless Export Folding

Long super-resolution training runs (especially GAN fine-tuning) fail in two classic ways: tiny structural parameters move too slowly under a shared learning rate, while unbounded normalization gains and convolutions slowly inflate gradients over tens of thousands of steps. FlashRelay addresses both **at training time only**, then folds everything away for deployment:

- **SlowGain ×4:** Low-fan-in parameters (`3×3` depthwise convolutions, far Fourier wave amplitudes, and `stem_full`) are stored at `1/4` scale and multiplied by `4` on the fly ($W_{\text{eff}} = 4 W_{\text{opt}}$, initialized at $W^{(0)} / 4$), letting them learn at the right pace under one uniform AdamW learning rate.
- **Smooth positive gain bounds:** LayerNorm weights and Q/K/Gate weight norms are smoothly bounded inside $(0.1,\, 2.5)$ with $f(1) = 1$ and $f'(1) = 1$, preventing runaway gain growth without hard clipping.
- **Training-time spectral caps:** Schatten-8 spectral caps ($\rho = 2.0$ trunk/synthesis, $\rho = 4.0$ tail, $\rho = 8.0$ chart bridge) keep convolution gains bounded during training.
- **Zero-cost export folding:** Calling `prepare_for_export()` on an eval copy collapses every SlowGain factor, smooth gain bound, spectral cap, and row weight norm losslessly into ordinary static tensors — adding **zero** runtime overhead (ONNX/TensorRT export additionally materializes the detail-head branches into static `3×3` conv kernels).
- **Backward compatibility & legacy migration:** Every newly saved FlashRelay checkpoint records its schema and fold state in a persistent metadata marker, so `FlashRelay.from_state_dict()` and `load_state_dict()` (both directly and inside parent modules) restore the exact model automatically. For older unmarked legacy checkpoints, `FlashRelay` respects explicitly prepared destination models, accepts an explicit `legacy_fold_state` (`"raw"`, `"slow_gains"`, `"weight_norms"`, `"fully_folded"`) when an unmarked file is ambiguous, and otherwise infers the fold state across five independent weight families. To upgrade an original legacy checkpoint into the current bounded parameterization before further fine-tuning, use `migrate_legacy_checkpoint()` (which preflights representability, verifies step-0 FP32 parity, ramps constraints via `step_legacy_bridge()`, and strips temporary buffers with `finalize_legacy_bridge()`).

---

## 4  Usage and Deployment

### PyTorch and `traiNNer`

[flashrelay_arch.py](flashrelay_arch.py) requires only PyTorch and automatically registers `flashrelay` in `traiNNer`'s `ARCH_REGISTRY` when placed in `traiNNer/archs/` (`network_g: { type: flashrelay, scale: 2, use_check: false }`):

```python
import copy
import torch
from flashrelay_arch import flashrelay

model = flashrelay(scale=2)                         # Training (SlowGain x4 active)
model_lowmem = flashrelay(scale=2, use_check=True)  # Selective checkpointing (~3.1 GiB at B=16)

# Fold SlowGain, bounds, spectral caps, and weight norms on an eval copy before inference/export:
deploy = copy.deepcopy(model).eval()
deploy.prepare_for_export()
with torch.inference_mode():
    sr = deploy(torch.rand(1, 3, 256, 256))
```

Keep the unfolded model and checkpoint for resuming training; fold only inference and export copies.

### CUDA Training Kernels & Selective Checkpointing

Optional portable CUDA training ops and kernels follow `traiNNer`'s directory layout ([traiNNer/ops/](traiNNer/ops/) and [traiNNer/csrc/flashrelay/](traiNNer/csrc/flashrelay/)), accelerating mixed-precision training (BF16 on RTX 30/40/50 and FP16 + `GradScaler` on RTX 20/30/40/50) with zero local-memory register spills across `sm_75, sm_80, sm_86, sm_89, sm_120 + PTX`.

To install in `traiNNer-redux`: copy `flashrelay_arch.py` into `traiNNer/archs/`, and copy `traiNNer/ops/` and `traiNNer/csrc/flashrelay/` into your `traiNNer/` folder (no `__init__.py` files are included, so existing files are not overwritten). Prebuild the 5-SM binary once, or let `flashrelay_ops.py` JIT-compile on first CUDA training run:

```bash
python traiNNer/csrc/flashrelay/build.py --audit
```

`FlashRelay` dispatches to the compiled kernels automatically during CUDA BF16/FP16 training and falls back to pure PyTorch otherwise (CPU, FP32 eval, ONNX/TensorRT export, or environments without `nvcc`). Setting `use_check=True` enables non-reentrant selective activation checkpointing across all 48 blocks (recomputing SDPA inside backward for exact compiled `Q/K/V/O/LSE` consistency), cutting peak activation VRAM by **~78%** (`13.89 → 3.09 GiB` at `B=16`, `6.14 GiB` at `B=32`) for **~13–15%** compute overhead.

| Scenario (`128×128 → 256×256`, BF16, RTX 5090) | `eager` + graph (`~3s` startup) | `default` + graph | `max-autotune-no-cudagraphs` + graph | `max-autotune` (native) |
|---|---:|---:|---:|---:|
| `b16a1` (`use_check=False`, `13.9 GiB`) | `91.90 ms` (`174.1/s`) | `87.58 ms` (`182.7/s`) | **`80.09 ms`** (`199.8/s`) | `80.99 ms` (`197.6/s`) |
| `b16a2` (`use_check=False`, `13.9 GiB`) | `191.50 ms` (`167.1/s`) | `174.96 ms` (`182.9/s`) | **`160.43 ms`** (`199.5/s`) | `177.98 ms` (`179.8/s`) |
| `b8a4` (`use_check=False`, `7.1 GiB`) | `213.58 ms` (`149.8/s`) | `190.60 ms` (`167.9/s`) | **`179.70 ms`** (`178.1/s`) | `211.63 ms` (`151.2/s`) |
| `b4a8` (`use_check=False`, `3.6 GiB`) | `256.28 ms` (`124.9/s`) | `222.61 ms` (`143.7/s`) | **`213.80 ms`** (`149.7/s`) | `275.15 ms` (`116.3/s`) |
| `b16a1` (`use_check=True`, `3.1 GiB` default) | `113.28 ms` (`3.5 GiB`) | **`99.97 ms`** (`3.1 GiB`) | `93.81 ms` (`8.4 GiB`) | `93.55 ms` (`8.4 GiB`) |
| `b32a1` (`use_check=True`, `6.1 GiB` default) | `233.27 ms` (`7.0 GiB`) | **`211.25 ms`** (`6.1 GiB`) | `197.07 ms` (`16.7 GiB`) | `195.87 ms` (`16.7 GiB`) |

| Scenario (`128×128 → 256×256`, BF16, RTX 4080 16 GB) | `eager` + graph | `default` + graph | `max-autotune-no-cudagraphs` + graph | Peak alloc VRAM |
|---|---:|---:|---:|---:|
| `b8a4` (`use_check=False`) | `325.47 ms` (`98.3/s`) | `295.20 ms` (`108.4/s`) | **`278.07 ms`** (`115.1/s`) | `7.21 GiB` |
| `b4a8` (`use_check=False`) | `329.00 ms` (`97.3/s`) | **`295.37 ms`** (`108.3/s`) | — | `3.84 GiB` |
| `b16a1` (`use_check=False`) | `178.54 ms` (`89.6/s`) | `165.59 ms` (`96.6/s`) | **`161.12 ms`** (`99.3/s`) | `13.87 GiB` |
| `b16a2` (`use_check=False`) | `356.95 ms` (`89.6/s`) | `330.60 ms` (`96.8/s`) | **`323.08 ms`** (`99.1/s`) | `13.88 GiB` |
| `b16a1` (`use_check=True`) | `216.13 ms` (`74.0/s`) | **`208.90 ms`** (`76.6/s`) | — | `3.48 GiB` |
| `b16a2` (`use_check=True`) | `432.20 ms` (`74.0/s`) | **`419.08 ms`** (`76.4/s`) | — | `3.52 GiB` |
| `b32a1` (`use_check=True`) | `496.44 ms` (`64.5/s`) | **`480.23 ms`** (`66.6/s`) | — | `6.81 GiB` |

| Scenario (`128×128 → 256×256`, BF16, RTX 3080 10 GB) | `eager` + graph | `default` + graph | Peak alloc VRAM |
|---|---:|---:|---:|
| `b8a4` (`use_check=False`) | **`575.0 ms`** (`55.7/s`) | — | `7.50 GiB` |
| `b4a8` (`use_check=False`) | **`630.6 ms`** (`50.7/s`) | — | `3.90 GiB` |
| `b16a1` (`use_check=True`) | `323.9 ms` (`49.4/s`) | **`309.3 ms`** (`51.7/s`) | `3.59 GiB` |
| `b16a2` (`use_check=True`) | **`649.5 ms`** (`49.3/s`) | — | `3.68 GiB` |
| `b32a1` (`use_check=True`) | `623.6 ms` (`51.3/s`) | **`596.7 ms`** (`53.6/s`) | `7.11 GiB` |

*Recommended pairing:* use `max-autotune-no-cudagraphs` + external CUDA Graph (with decoupled `_foreach` gradient accumulation for `accum > 1`) for maximum unchecked speed on 16+ GB GPUs (on 16 GB Ada/RTX 4080, `b8a4` fits inside the 64 MiB L2 cache and beats `b16a1`/`b16a2` at half the VRAM); use `default` + external CUDA Graph for lowest VRAM and fastest checkpointed throughput with `use_check=True` (including 10 GB GPUs at `B=16/32`); use `eager` + custom graph for instant startup. Avoid nesting `mode="max-autotune"` inside an external CUDA Graph.

### TensorRT Deployment

The [TensorRT converter](converter/README.md) (`flashrelay-convert`) exports any trained FlashRelay checkpoint (current or legacy) into a self-contained `.engine` file with FlashRelay's 5-SM zero-spill CUDA plugin library (`SM75, SM80, SM86, SM89, SM120 + PTX`; `915` audited kernel entries, `0` spills, `0` `LDL`/`STL`, `0` PTX `.local`) embedded directly inside the engine — so any application on the same TensorRT version loads it with **no external DLL or `.so`**:

```text
flashrelay-convert model.safetensors --size 576x576
flashrelay-convert model.safetensors --min 256x256 --opt 576x576 --max 1280x720
flashrelay-convert model.safetensors --size 576x576 --test photo.png
```

Verified RTX 5090 FP32-I/O CUDA-graph replay performance (all 48 blocks fused):

| Build / Platform | Input → Output | Latency | PSNR vs PyTorch FP32 | Relative L2 |
|---|---|---:|---:|---:|
| Fixed `576×576` (Windows TRT 10.15) | `576×576 → 1152×1152` | **`12.58 ms`** median | `79.76 dB` | `0.00022` |
| Fixed `576×576` (WSL2 TRT 11.4) | `576×576 → 1152×1152` | **`12.48 ms`** `p10` (`13.00 ms` sustained 588 W) | `72.07 dB` | `0.00045` |
| Fixed `720×540` unaligned (WSL2 TRT 11.4) | `720×540 → 1440×1080` | `18.76 ms` (dynamic: `16.84 ms`) | `72.20 dB` | `0.00044` |
| Legacy `800K` fixed (WSL2 TRT 11.4) | `576×576 → 1152×1152` | `12.28 ms` `p10` | `65.41 dB` | `0.00114` |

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
| **Haar detail head** | Uses `2×2` Haar wavelets to split final upscaling detail into separate brightness-edge and smooth zero-luma color channels before folding into a single `3×3` conv. |

---

## References

[1] J. Liang, J. Cao, G. Sun, K. Zhang, L. Van Gool, and R. Timofte. SwinIR: Image Restoration Using Swin Transformer. *ICCV Workshops*, 2021. [arXiv:2108.10257](https://arxiv.org/abs/2108.10257).

[2] X. Chen, X. Wang, J. Zhou, Y. Qiao, and C. Dong. Activating More Pixels in Image Super-Resolution Transformer (HAT). *CVPR*, 2023. [arXiv:2205.04437](https://arxiv.org/abs/2205.04437).

[3] L. Zhang, Y. Li, X. Zhou, X. Zhao, and S. Gu. Transcending the Limit of Local Window: Advanced Super-Resolution Transformer with Adaptive Token Dictionary (ATD). *CVPR*, 2024. [arXiv:2401.08209](https://arxiv.org/abs/2401.08209).

[4] C. Meng, W. Long, and S. Gu. From Local Windows to Adaptive Candidates via Individualized Exploratory: Rethinking Attention for Image Super-Resolution (IET). 2026. [arXiv:2601.08341](https://arxiv.org/abs/2601.08341).

[5] D. Lee, S. Yun, J. Im, and Y. Ro. Rank-Factorized Implicit Neural Bias: Scaling Super-Resolution Transformer with FlashAttention. 2026. [arXiv:2603.06738](https://arxiv.org/abs/2603.06738).

[6] T. Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. *ICLR*, 2024. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).
