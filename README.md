# FlashRelay: Fast, High-Fidelity 2× Image Super-Resolution

Rift73 | Technical guide & architecture overview | Updated 26 December 2026

[Typeset paper (PDF)](FlashRelay.pdf) · [Research compendium (PDF)](research.pdf) · [Architecture (`flashrelay_arch.py`)](flashrelay_arch.py) · [TensorRT converter](converter/README.md) · [License](LICENSE)

---

### What is FlashRelay?

**FlashRelay** is a 2× single-image super-resolution Transformer architecture organized into **two specialized model families** sharing the same 46-block dual-origin PixelUnshuffle-2 (`PU2`) backbone, W8+W32 bifocal attention, 9 tile-routed Flash-IET blocks, 64-slot regional Flash-ATD dictionary, and 13-block G5 multi-tap synthesis stage — all inside one self-contained [`flashrelay_arch.py`](flashrelay_arch.py):

- **`flashrelay_details`** (`FlashRelayDetails`, schema `[312, 0, 0]`, **8.81M** trainable / **8.80M** folded params): adds a paired dual-origin tail, 2 private exit refinement blocks, a 48-channel gated Haar luma detail head, and primary-origin chroma-anchored opponent color transport (**12.22 ms** median per `576×576 → 1152×1152` frame on RTX 5090 in TensorRT 11.4).
- **`flashrelay_denoise`** (`FlashRelayDenoise`, schema `[12, 0, 0]`, **8.53M** trainable / **8.51M** folded params): adds 2 joint synthesis refinement blocks feeding a single native-lattice contour decoder (`ContourHead`) with direct affine-locked luminance and signed opponent-chroma transport tailored for clean denoising and artifact suppression.

Super-resolution models usually run into four hard trade-offs:
- Running attention on every individual pixel is accurate, but far too slow.
- Packing `2×2` pixels into half-resolution tokens makes attention 4× faster, but leaves subtle grid seams along diagonal edges.
- Small local windows keep speed high, but miss repeating textures across the image.
- Unconstrained RGB output heads can learn to infer missing color from sharp brightness edges — which looks fine on clean objects, but can bleed false color onto neutral dark halftone dots sitting over soft color gradients.

FlashRelay addresses all four with **five clean building blocks**, explained below in plain language alongside their exact math and dimensions.

```mermaid
flowchart TB
  X["Input RGB image<br/>B × 3 × H × W"] --> M["Subtract RGB mean + 3×3 full-res stem (16 ch)"]
  M --> P0["Primary grid: Origin (0,0)<br/>2×2 pixel-packed · C=128 · H/2 × W/2"]
  M --> P1["Companion grid: Origin (1,1)<br/>shifted +1 px diagonally · synced at G0, G2, G4, G5"]
  P0 --> TRUNK["Main Trunk: Groups G0–G4 (33 blocks)<br/>Near (8×8) + Far (32×32) Bifocal Attention & 5× Tile-Routed Attention"]
  P1 <-->|"Phase Crossings & Reverse Projections"| TRUNK
  TRUNK --> ATD["Regional Texture Dictionary (Flash-ATD)<br/>64 learned texture slots over 192×192 input-pixel regions"]
  ATD --> G5["Synthesis Stage: Group G5 (13 blocks)<br/>Full-res feature bridge · 4× Tile-Routed Attention · 3-tap readout"]
  G5 --> TAIL["Paired Dual-Origin Tail + 2-Block Exit Refinement Tower<br/>Haar feedback into 2 private bifocal blocks (48 blocks total)"]
  TAIL --> LUMA["Gated Haar Luma Head<br/>Direct dual-origin tail + 48-ch gated Haar sub-pixel luma"]
  TAIL --> CHROMA["Primary-Origin Chroma-Anchored Color Transport<br/>Signed opponent transport driven by local input color differences"]
  X -->|"Native 3×3 & 7×7 color cues + 2× Bicubic base"| CHROMA
  LUMA --> OUT["Upscaled RGB image<br/>B × 3 × 2H × 2W"]
  CHROMA --> OUT
```

*Figure 1. End-to-end data flow in FlashRelay: two overlapping half-resolution grids drive a 33-block trunk, a regional 64-slot texture dictionary, a 13-block multi-tap synthesis stage, a paired dual-origin tail with a 2-block private exit refinement tower, a gated Haar brightness head, and a primary-origin chroma-anchored color transport branch.*

---

## 1  Overview and Model Spec

Instead of predicting an entire upscaled image from scratch, FlashRelay starts from a standard FP32 2× bicubic upscale of the input and dedicates all 48 Transformer blocks to predicting the missing high-frequency detail (**residual learning**). Internally, any input `x` of shape `B × 3 × H × W` is padded to a multiple of 4 (`reflect` when boundaries allow, else `replicate`), mean-shifted by RGB `(0.4488, 0.4371, 0.4040)`, processed by the backbone and separated brightness/color reconstruction heads `R`, and added to the FP32 2× bicubic base:

$$y = \operatorname{Bicubic}_{2\times}(x) + R(x) \tag{1}$$

| Property | `flashrelay_details` | `flashrelay_denoise` |
|---|---|---|
| Factory / scale | `flashrelay_details(scale=2, use_check=False)` | `flashrelay_denoise(scale=2, use_check=False)` |
| Checkpoint schema | `[312, 0, 0]` (raw) / `[312, 1, 1]` (folded) | `[12, 0, 0]` (raw) / `[12, 1, 1]` (folded) |
| Shared backbone | Dual-origin `PU2` (`C=128`, 4 heads), 33-block trunk (`G0–G4`), 64-slot Flash-ATD, 13-block synthesis (`G5`) | Same 46-block shared backbone |
| Exit refinement (2 blocks) | Private exit tower (`priv_block`, `priv_block_2`) on Haar-packed tail/tap/stem feedback | Joint synthesis refinement (`refine.0`, `refine.1`) on `conv_after` |
| Reconstruction head | Paired dual-origin tail (`tail_y`) + 48-ch gated Haar luma head (`phase_head`) + primary-origin chroma transport (`InkRead` + `NativeTransport`) | Single native-lattice `ContourHead` (affine-locked direct luma + signed opponent-chroma transport) |
| Total depth & size | `48` active blocks · **`8.81M`** raw (`8,813,327`) / **`8.80M`** folded (`8,799,815`) | `48` active blocks · **`8.53M`** raw (`8,527,745`) / **`8.51M`** folded (`8,512,385`) |

---

## 2  How the Five Core Ideas Work

### 2.1  Two Overlapping Pixel Grids (Dual-Origin Packing)

- **Plain-English idea:** Packing every `2×2` block of input pixels into one token (`PixelUnshuffle(2)`) shrinks the image grid by 4× so the Transformer runs at high speed. The catch is that tile borders always fall on even pixel coordinates `(0, 0)`, which can split a thin line or fine dot pattern right down the middle. FlashRelay solves this by running a **second, companion grid shifted diagonally by 1 pixel** `(1, 1)` — like laying two sheets of graph paper half a square apart so no edge ever falls exclusively on a seam.
- **Exact mechanics:** A `3×3` full-resolution stem extracts `16` channels and concatenates them with the `3` mean-shifted RGB channels (`19` channels total). A shared `3×3` stem convolution packs this into two `128`-channel `H/2 × W/2` streams: the **primary stream** at origin `(0, 0)` and the **companion stream** shifted by `(+1, +1)`. The companion stream stays synchronized with the primary trunk through `PhaseCrossing` modules after groups `G0`, `G2`, `G4`, and synthesis `G5`, refines through a dedicated FFN (`side_norm_g4` + `side_ffn_g4`) before `G4` crossing, and injects reverse-projected updates back into the primary trunk at `G2` and `G4`.

### 2.2  Near + Far Vision in Every Block (Bifocal Attention)

- **Plain-English idea:** Restoring an image needs two kinds of sight at once: a magnifying glass for crisp edges and a wide-angle view for repeating textures, shading, and halftones. Rather than forcing every layer to choose one or pay for both everywhere, each FlashRelay block splits its 4 attention heads into **near-sighted heads** (tiny `8×8` token windows) and **far-sighted heads** (wide `32×32` token windows).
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

### 2.5  Paired Dual-Origin Luma Head & Chroma-Anchored Color Transport

- **Plain-English idea:** At the exit of the network, FlashRelay deliberately separates **brightness** from **color** so each follows the physical rules that suit it best:
  - **Sharp, seam-free brightness:** Both the primary `(0,0)` and companion `(1,1)` streams unpack back to full input resolution and blend into a paired tail feature map. A compact Haar summary of that tail, the `G2` side taps, and the stem feeds two private refinement blocks before a 48-channel gated Haar head predicts all four sub-pixel brightness details per input pixel.
  - **Color anchored strictly to real color evidence:** Instead of letting unrestricted RGB convolutions invent color out of brightness edges, `NativeTransport` and `InkRead` construct every color correction from signed local opponent-color differences (`R−G`, `B−G`) over an inner `3×3` and outer `7×7` stencil, plus a bounded pixel-axis shift (for subsampled chroma alignment) and affine-locked color-turn terms. When the input has constant or neutral grayscale color, all color differences are zero and the predicted opponent color correction collapses **identically to zero** — preventing neutral luminance patterns alone from synthesizing false color.
- **Exact mechanics:**
  - **Feature-chart bridge & 3-tap synthesis (`G5`):** A bridge merges the pixel-shuffled trunk with the `16`-ch full-resolution stem map (`chart_d` + `chart_e`, spectral cap $\rho = 8.0$) and repacks to `H/2 × W/2`. Thirteen blocks emit taps at blocks `4, 8, 12, 13` into a 3-tap difference residual (`synth_0`, `synth_1`, `g5_proj13`, `cell2_theta`), followed by `cross_g5`. Residual convolutions are preceded by affine-free FP32 RMS conditioning ($x / \sqrt{1 + \operatorname{mean}(x^2)}$) and training-time Schatten-8 spectral caps ($\rho = 2.0$ trunk/synthesis, $\rho = 4.0$ `conv_after`/`tail_unpack`/`tail_mix`, $\rho = 6.0$ `ink.read`).
  - **Paired dual-origin tail & 2-block exit tower:** `tail_unpack` (`(0,0)`) and `side_unpack` (`(1,1)`) unpack to `32` channels, pass through shared `tail_mix` with per-origin biases and non-dying activation ($0.75\,\operatorname{GELU}(a) + 0.25\,a$) to produce `t0` (primary) and `t = 0.5 * (t0 + t1)` (paired average). A `32`-ch slice (`t[:16]`, averaged `G2` side tap `p[:8]`, `full[:8]`) is Haar-packed to `128` ch, normalized, signed-permuted, and blended ($\sqrt{7/8}\,g + \sqrt{1/8}\,\hat{h}$) into two serial `BifocalBlock` layers (`priv_block`, `priv_block_2`), whose projection adds `0.125 * PixelShuffle(dv)` to `t` (`prime`).
  - **Gated Haar brightness head:** `SideTappedPhaseHead` processes `concat(prime, full, p)` into `48` value and `48` normalized/depthwise-gated channels (`32` learned `3×3` luma gates + `16` smooth binomial gates), emitting `3` Haar AC channels lifted by the inverse Haar transform and added to the `4`-channel direct tail readout (`tail_y(t)`). At export, `tail_y` and the lifted Haar head merge losslessly into one `80 → 4` convolution.
  - **Primary-origin chroma-anchored color transport:** `NativeTransport` analyzes each input pixel's local luminance and opponent color (`R−G`, `B−G`) on an orthonormal `16`-site (`3×3` + `7×7`) slope/curvature basis in FP32. `InkRead` takes `concat(t0, full, geometry)` (`32 + 16 + 16 = 64` ch — `8` absolute luma cues + `8` signed chroma-only orientation hints) and produces `67` FP32 transport commands (`2` common chroma flow + `1` outer aperture + `56` signed inner/outer opponent-chroma transport with ink DC attenuation + `8` affine-locked `BalanceRead` turn channels). Finally, luma and opponent color residuals recombine into RGB and add to the FP32 2× bicubic base.

---

## 3  Training Stability, Built-In Triton Speedups & Export Folding

Long super-resolution training runs (especially GAN fine-tuning) fail in two classic ways: low-fan-in structural parameters move too slowly under a shared learning rate, while unbounded normalization gains and convolutions slowly inflate gradients over tens of thousands of steps. FlashRelay handles both **at training time only**, then folds everything away losslessly for deployment:

- **SlowGain ×4:** Low-fan-in structural parameters (`3×3` depthwise convolutions, far Fourier wave amplitudes, and `stem_full`) are stored at `1/4` scale and multiplied by `4` on the fly ($W_{\text{eff}} = 4 W_{\text{opt}}$), letting them train cleanly under one uniform AdamW learning rate.
- **Smooth positive gain bounds & spectral caps:** LayerNorm weights and Q/K/Gate weight norms are smoothly bounded inside $(0.1,\, 2.5)$ with $f(1) = 1$ and $f'(1) = 1$, alongside training-time Schatten-8 spectral caps ($\rho = 2.0 / 4.0 / 6.0 / 8.0$) and ink-command DC attenuation.
- **Built-in CUDA BF16 training accelerations & deterministic fallback:** On Ampere+ CUDA GPUs during BF16 training, FlashRelay automatically accelerates centered W8 attention, online-LSE tile-mass routing, single-pass `LayerNorm32` backward, coalesced four-donor tile-gather backward, and exact compact shifted W32 attention inside the single self-contained file — cutting compiled CUDA-graph step time by **~22–23%** (`B8A2` / `B8A1`, `LQ=128`, `max-autotune-no-cudagraphs`) while lowering reserved VRAM and preserving exact `[312, 0, 0]` checkpoint keys. Under `deterministic=True`, it automatically falls back to the exact reference paths (retaining the word-exact deterministic Triton tile-gather reduction `flashrelay_train::tile_vjp` on calibrated tile shapes); on CPU, FP32 eval, or systems without Triton, it falls back seamlessly to PyTorch.
- **Non-mutating lossless export folding:** Calling `deploy = model.eval().prepare_for_export()` on a CPU FP32 eval model returns a fresh deep-copied, frozen FP32 inference copy (`FoldedFlashRelay`) with every SlowGain factor, gain bound, spectral cap, ATD gain, Q/K/Gate row norm, merged luma head, and materialized color-command kernel folded into plain static tensors. Keep raw unfused checkpoints for training and resuming; folded weights are rejected if loaded back into a trainable model.

---

## 4  Usage and Deployment

### PyTorch and `traiNNer`

[flashrelay_arch.py](flashrelay_arch.py) is a **single self-contained file** requiring only PyTorch (plus optional Triton on CUDA for accelerated BF16 training). Placing it in `traiNNer/archs/` automatically registers **`flashrelay_details`** and **`flashrelay_denoise`** in `traiNNer`'s `ARCH_REGISTRY` (`network_g: { type: flashrelay_details, scale: 2, use_check: false }` or `type: flashrelay_denoise`):

```python
import torch
from flashrelay_arch import flashrelay_details, flashrelay_denoise

model_details = flashrelay_details(scale=2)                     # Training (schema [312, 0, 0])
model_denoise = flashrelay_denoise(scale=2)                     # Training (schema [12, 0, 0])
model_lowmem  = flashrelay_details(scale=2, use_check=True)     # Selective checkpointing across all 48 blocks

# Non-mutating lossless folding on a CPU FP32 eval model before inference/export:
deploy = model_details.eval().prepare_for_export()
with torch.inference_mode():
    sr = deploy(torch.rand(1, 3, 256, 256))
```

Keep the raw unfused model and checkpoint for training and resuming. Both families and both `use_check=False` / `use_check=True` compile cleanly with zero graph breaks under `torch.compile(..., fullgraph=True, dynamic=False)`.

### TensorRT Deployment

The [TensorRT converter](converter/README.md) (`flashrelay-convert`) automatically detects whether a checkpoint belongs to **`flashrelay_details`** (`[312, 0, 0]`) or **`flashrelay_denoise`** (`[12, 0, 0]`) and exports it into a self-contained `.engine` file with the matching bundled CUDA plugin library embedded directly inside the engine (`34` plugins for `flashrelay_details`, `16` plugins for `flashrelay_denoise`) — so any application on the same TensorRT version loads it with **no external `.dll` or `.so`**:

```text
flashrelay-convert model.safetensors --size 576x576
flashrelay-convert model.safetensors --size 576x576 --test photo.png
```

Verified RTX 5090 FP32-I/O solo CUDA-graph replay performance (WSL2 Linux, TensorRT `11.4.0.106`, `1,000` unprofiled frames after `100` warm-up frames; the bundled Windows `.dll` is prebuilt with MSVC 2022 + CUDA 13.4 + TensorRT `11.4.0.106` headers and verified to export all 34 plugin creators):

| Build / Platform | Input → Output | Median / Mean Latency | Min / p95 (`>13 ms` share) | Accuracy vs CPU FP32 | Neutral-Grayscale Opponent Error | Replay Determinism |
|---|---|---:|---:|---:|---:|---|
| Fixed `576×576` (WSL2 TRT 11.4, RTX 5090) | `576×576 → 1152×1152` | **`12.22 / 12.19 ms`** | `10.73 / 13.37 ms` (`10.7%`) | **`83.42 dB`** (`rel-L2 0.00014`) | **`0.0`** (constant fields exact) | Bit-exact across sessions |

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
| **Gated Haar Luma Head** | Predicts all four sub-pixel brightness details per input pixel by combining a paired dual-origin tail with a 48-channel gated Haar detail branch fed by a 2-block private exit refinement tower. |
| **Chroma-Anchored Color Transport** | Reconstructs color exclusively from signed local opponent-color differences (`R−G`, `B−G`) on `3×3` and `7×7` stencils, guaranteeing zero opponent color shift on constant or neutral grayscale inputs. |

---

## References

[1] J. Liang, J. Cao, G. Sun, K. Zhang, L. Van Gool, and R. Timofte. SwinIR: Image Restoration Using Swin Transformer. *ICCV Workshops*, 2021. [arXiv:2108.10257](https://arxiv.org/abs/2108.10257).

[2] X. Chen, X. Wang, J. Zhou, Y. Qiao, and C. Dong. Activating More Pixels in Image Super-Resolution Transformer (HAT). *CVPR*, 2023. [arXiv:2205.04437](https://arxiv.org/abs/2205.04437).

[3] L. Zhang, Y. Li, X. Zhou, X. Zhao, and S. Gu. Transcending the Limit of Local Window: Advanced Super-Resolution Transformer with Adaptive Token Dictionary (ATD). *CVPR*, 2024. [arXiv:2401.08209](https://arxiv.org/abs/2401.08209).

[4] C. Meng, W. Long, and S. Gu. From Local Windows to Adaptive Candidates via Individualized Exploratory: Rethinking Attention for Image Super-Resolution (IET). 2026. [arXiv:2601.08341](https://arxiv.org/abs/2601.08341).

[5] D. Lee, S. Yun, J. Im, and Y. Ro. Rank-Factorized Implicit Neural Bias: Scaling Super-Resolution Transformer with FlashAttention. 2026. [arXiv:2603.06738](https://arxiv.org/abs/2603.06738).

[6] T. Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. *ICLR*, 2024. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).
