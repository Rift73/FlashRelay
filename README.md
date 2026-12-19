# FlashRelay: Dual-Origin Bifocal Attention and Tile-Routed Context for Image Super-Resolution

Rift73 | Technical report | Updated 20 December 2026

[Typeset paper (PDF)](FlashRelay.pdf) · [Research compendium (PDF)](research.pdf) · [Architecture](flashrelay_arch.py) · [TensorRT converter](converter/README.md) · [License](LICENSE)

Diagrams are embedded below; the PDF contains the typeset figures.

### Abstract

FlashRelay is a ×2 single-image super-resolution Transformer operating on half-resolution PixelUnshuffle-2 (PU2) token grids at two shifted origins, (0, 0) and (1, 1). Each trunk block applies split-head bifocal window attention—pairing local 8 × 8 windows with wide 32 × 32 windows—using stationary 2D relative Fourier bias factorized directly into query and key channels. Nine deeper blocks replace dense wide-window attention with tile-coarsened sparse routing (**Flash-IET**), which chains deterministic two-hop candidate selection (*Seed → Reuse → Explore*) with exact algebraic Fourier phase rotation across tile displacements. At the trunk exit, a zero-sort regional adaptive token dictionary (**Flash-ATD**) aggregates 64 soft-clustered atoms across 3 × 3 neighborhoods of 32 × 32 tiles. Trunk features pass through a 13-block multi-tap synthesis stage, merge with the (1, 1) auxiliary stream, and conclude with a two-block Haar-fed exit refinement tower and bicubic image skip. Low-fan-in structural parameters use inference-folded scale reparameterization (**SlowGain**) during training and fold losslessly into plain tensors at export. This report describes the architecture, training conditioning, and deployment workflow.

```mermaid
flowchart TB
  X["RGB input (B x 3 x H x W)"] --> M["Mean shift + 3x3 LR stem (16 ch)"]
  M --> P0["Origin (0,0) PU2 trunk<br/>C=128, H/2 x W/2"]
  M --> P1["Origin (1,1) PU2 auxiliary stream<br/>phase crossings at G0, G2, G4, G5"]
  P0 --> TRUNK["Residual trunk G0 - G4 (33 blocks)<br/>Bifocal W8 + W32 and 5x Flash-IET"]
  P1 <-->|"phase crossings and reverse projections"| TRUNK
  TRUNK --> ATD["Regional Flash-ATD<br/>64 atoms over 3x3 of 32x32 tiles"]
  ATD --> G5["Synthesis stage G5 (13 blocks)<br/>LR feature-chart bridge, 4x Flash-IET, 3-tap readout"]
  G5 --> TAIL["Dual-origin tail fusion<br/>origin (0,0) and (1,1) averaging"]
  P1 --> TAIL
  TAIL --> EXIT["Exit refinement tower (2 blocks)<br/>Haar feedback -> side-tapped Haar detail head"]
  X -->|"2x bicubic image skip"| SUM["Sum and crop"]
  EXIT --> SUM
  SUM --> OUT["Restored RGB (B x 3 x 2H x 2W)"]
```

*Figure 1. FlashRelay data flow. Dual-origin PU2 tokenization drives a 33-block trunk with regional Flash-ATD, a 13-block multi-tap synthesis stage, and a two-block Haar exit refinement tower.*

## 1  Overview and geometry

For RGB input x of shape B × 3 × H × W, FlashRelay pads the input to a multiple of 4 (reflecting boundaries where valid), subtracts the RGB mean (0.4488, 0.4371, 0.4040), predicts a ×2 residual through a 48-block backbone, and adds a ×2 bicubic skip before cropping back to 2H × 2W:

y = crop<sub>2H,2W</sub> [ R(x − μ) + Bicubic<sub>2×</sub>(x) ].   (1)

| Property | Value |
|---|---|
| Factory / scale | `flashrelay(scale=2)` (×2) |
| Token grid | Dual-origin PU2 (`H/2 × W/2`), origins `(0, 0)` and `(1, 1)` |
| Channel width / FFN | 128 channels / 128-channel spatial-gated FFN |
| Attention heads | 4 heads (`d_qk = 24` + 8 Fourier lanes, `d_v = 32`) |
| Trunk groups (`G0–G4`) | 5 groups, depths `(7, 6, 7, 6, 7)` — 33 blocks |
| Synthesis stage (`G5`) | 13 blocks with 3-tap residual readout |
| Exit tower | 2 refinement blocks + luma/chroma-separated side-tapped Haar detail head |
| Total depth / parameters | 48 active blocks / 8.763M folded parameters (`8.765M` legacy v1) |

*Table 1. FlashRelay architectural summary.*

### Dual-origin packing

A single `PixelUnshuffle(2)` grid fixes 2 × 2 cell boundaries on even input coordinates. To preserve sub-pixel alignment across boundaries, FlashRelay extracts a 16-channel full-resolution feature map, concatenates it with the mean-shifted RGB input (19 channels), and packs two half-resolution streams through a shared 3 × 3 stem convolution: a primary stream at origin `(0, 0)` and an auxiliary stream shifted by `(+1, +1)` pixels. The auxiliary stream exchanges information with the primary trunk through `PhaseCrossing` modules after groups 0, 2, 4, and 5, injects reverse-projected updates back into the primary trunk at groups 2 and 4, and averages with the primary stream during tail reconstruction.

## 2  Bifocal attention and Flash-IET

### 2.1  Bifocal W8 + W32 blocks

Every block normalizes tokens in FP32, projects `Q`, `K`, `V`, and a sigmoid output gate through a unified linear layer with per-row weight normalization on `Q`, `K`, and the gate, and splits its four attention heads between two spatial scales:

- **Near heads (`8 × 8` windows, `16 × 16` input pixels):** capture fine edge structure, alternating shifts of `0` and `4` tokens across consecutive blocks.
- **Far heads (`32 × 32` windows, `64 × 64` input pixels):** capture medium-range texture and structure, alternating shifts of `0` and `16` tokens.

The first block (`G0.0`) allocates all four heads to near windows `(4, 0)`. Subsequent trunk blocks use `(2, 2)` splits, shifting to `(1, 3)` far-heavy splits in parts of `G4` and `G5`. Both scales apply bounded per-head Q/K content normalization (`√2 · x / √(1 + mean(x²))`) before concatenating stationary 2D Fourier factors (four learned 2D frequencies per head with bounded cosine and sine amplitudes) as 8 extra lanes onto the 24 content channels of `Q` and `K` [5]. On `G1.2`, far head `H2` applies a lightweight spatially gated smooth-query blend (`(1 − λ) Q + λ Q̄_W32` with `λ = σ(Linear(y))`) so fine halftone/grid contrast does not corrupt wide-window color aggregation. Following attention, a 3 × 3 depthwise spatial-gated FFN with FP32 inner gate normalization updates each token.

```mermaid
flowchart LR
  subgraph BIFOCAL["Bifocal Attention (W8 + W32)"]
    direction TB
    B1["Unified QKVG projection<br/>with row weight norm"] --> B2["Near heads: 8x8 windows<br/>Far heads: 32x32 windows"]
    B2 --> B3["Stationary 2D Fourier lanes<br/>+ sigmoid gate + DW3x3 FFN"]
  end
  subgraph IET["Flash-IET (9 Blocks in G2, G4, G5)"]
    direction TB
    I1["Seed: 16x16 tile descriptors<br/>top-3 of 16 neighbors + self"] --> I2["Reuse: inherit tile IDs<br/>zero routing overhead"]
    I1 --> I3["Explore: 2-hop expansion via<br/>top-2 attention-mass donors"]
  end
  subgraph ATD["Regional Flash-ATD (G4 Exit)"]
    direction TB
    A1["Soft-cluster 32x32 tiles<br/>into 64 dictionary slots"] --> A2["3x3 tile neighborhood sum<br/>192x192 input-pixel context"]
    A2 --> A3["Gated cosine readout<br/>residual broadcast"]
  end
```

*Figure 2. FlashRelay's three spatial context mechanisms: dense split-head bifocal attention, two-hop tile-routed Flash-IET, and regional 64-atom Flash-ATD.*

### 2.2  Tile-coarsened sparse routing (Flash-IET)

Nine blocks—three in `G2` (`seed`, `reuse`, `explore`), two in `G4` (`seed`, `explore`), and four in `G5` (`seed`, `reuse`, `explore`, `reuse`)—replace fixed `32 × 32` far windows with **Flash-IET** [4]:

1. Tokens are partitioned into `16 × 16` tiles (`256` tokens per tile) and summarized by L2-normalized mean query and key descriptors.
2. **Seed** blocks score a fixed 16-neighbor candidate pool (8 immediate and 8 dilated probes) with a distance penalty and deterministic lexicographic tie-breaking, retaining each query tile's self tile plus its top-3 donors (`1,024` keys total) and recording per-tile attention mass.
3. **Reuse** blocks inherit the upstream donor tile IDs directly.
4. **Explore** blocks expand two hops by unioning the donor lists of the top-2 non-self seed neighbors by attention mass (up to 11 unique candidates) and reranking the top 3 plus self.

Relative position across arbitrary tile displacements Δ = 16(t<sub>k</sub> − t<sub>q</sub>) is preserved without a global bias table by rotating each tile's local Fourier key factors algebraically:

B(u, v + Δ) = Σ<sub>f</sub> [ a<sub>f</sub> cos(ω<sub>f</sub><sup>T</sup>(u − v − Δ)) + b<sub>f</sub> sin(ω<sub>f</sub><sup>T</sup>(u − v − Δ)) ].   (2)

## 3  Regional Flash-ATD, synthesis, and exit tower

### 3.1  Regional Flash-ATD

At the end of `G4`, `RegionalFlashATD` refines the trunk with a 64-atom adaptive token dictionary [3] without token sorting. Normalized tokens in each `32 × 32` tile compute soft cosine affinities against 64 learned dictionary keys (with inverse-temperature headroom up to `16.0`, initialized at `4.0`), accumulate weighted token sums and weights over a `3 × 3` neighborhood of tiles (`96 × 96` tokens, spanning `192 × 192` input pixels), add learned residual dictionary values, and broadcast the result back through a zero-initialized bounded per-channel gate (`3 tanh(g / 3)`, folded on export).

### 3.2  Multi-tap synthesis and Haar exit tower

Before `G5`, a feature-chart bridge combines the pixel-shuffled trunk state with the full-resolution stem map (`chart_e`, Schatten-8 spectrally capped at `ρ = 8.0`) and repacks it to the PU2 grid. Thirteen blocks process this state in three segments, emitting taps at blocks 4, 8, 12, and 13 that combine into a three-tap difference residual with a learnable blending scalar. Residual and bridge convolutions are preceded by affine-free FP32 RMS conditioning (`x / √(1 + mean(x²))`) and training-time Schatten-8 spectral caps (`ρ = 2.0` on trunk/synthesis convs, `ρ = 4.0` on tail convs).

In the reconstruction tail, the `(0, 0)` and `(1, 1)` streams unpack to full LR resolution, concatenate with the stem map, pass through a shared 3 × 3 mixer with per-origin bias (`tail_origin_bias`) and non-dying activation `0.75 · GELU(z) + 0.25 · z` (global minimum slope `> 0.153`, preventing origin-`(0, 0)` unit starvation), and average. A 2 × 2 Haar transform summarizes the averaged tail, mid-trunk dual-origin side taps, and stem map into a signed-permuted feedback tensor that drives two dedicated exit blocks (`priv_block`, `priv_block_2`). Their residual feeds `SideTappedPhaseHead`, which partitions its 48 hidden channels into three algebraically foldable branches—32 luminance Haar AC channels (learned 3 × 3 depthwise gate), 8 binomial-smoothed zero-luma chroma DC channels, and 8 smooth-gated zero-luma chroma Haar AC channels (both mapped through a fixed BT.601 zero-luma chroma basis and binomial-smoothed depthwise gates). At export, all three branches fold losslessly into a single `(12, 48, 3, 3)` output convolution merged with `tail_last` at zero extra TensorRT latency before `PixelShuffle(2)` and the bicubic skip.

## 4  Training conditioning, folding, and backward compatibility

Under a uniform AdamW learning rate, low-fan-in structural parameters evolve more slowly than bulk linear projections, while unbounded normalization gains and spectral norms can amplify gradient variance over long training runs. FlashRelay pairs safe `SlowGain ×4` reparameterization (`W_eff = 4 · W_opt`, `W_opt^(0) = W^(0) / 4`) on 3 × 3 depthwise convolutions, far Fourier amplitudes, and `stem_full` with strictly positive smooth gain bounds in `(0.1, 2.5)` (`f(1) = 1`, `f'(1) = 1`) on LayerNorm weights and Q/K/Gate weight norms, plus training-time Schatten-8 spectral caps on residual/bridge/tail projections. Calling `prepare_for_export()` folds all gain factors, smooth bounds, spectral caps, and per-row weight norms losslessly into plain tensors with zero inference overhead.

**Strict backward compatibility:** The public factory remains `flashrelay(scale=2)` (new models default to internal schema `v3`). Loading any released legacy `v1` checkpoint (raw, SlowGain-folded, weight-norm-folded, or fully folded) or `v2` checkpoint via `flashrelay().load_state_dict(..., strict=True)`, `flashrelay(arch_version=1).load_state_dict(...)`, or `FlashRelay.from_state_dict(...)` automatically aligns module structure and fold state with `0.0` bit-identical FP32 output parity.

## 5  Usage and deployment

### PyTorch and `traiNNer`

[flashrelay_arch.py](flashrelay_arch.py) requires only PyTorch and registers `flashrelay` in `traiNNer`'s `ARCH_REGISTRY` when placed in `traiNNer/archs/` (`network_g: { type: flashrelay, scale: 2, use_check: false }`):

```python
import copy
import torch
from flashrelay_arch import flashrelay

model = flashrelay(scale=2)                  # Training (SlowGain x4 active)
model_lowmem = flashrelay(scale=2, use_check=True)  # Selective checkpointing (~3.1 GiB at B=16)

# Fold SlowGain and weight norms on an eval copy before inference or export:
deploy = copy.deepcopy(model).eval()
deploy.prepare_for_export()
with torch.inference_mode():
    sr = deploy(torch.rand(1, 3, 256, 256))
```

Keep the unfolded model and checkpoint for training resumption; folding is intended for inference and export copies only.

### CUDA training kernels and selective checkpointing

Optional portable CUDA training ops and kernels follow `traiNNer`'s directory layout ([traiNNer/ops/](traiNNer/ops/) and [traiNNer/csrc/flashrelay/](traiNNer/csrc/flashrelay/)), accelerating mixed-precision training (BF16 on RTX 30/40/50 and FP16 + `GradScaler` on RTX 20/30/40/50) with zero local-memory register spills across `sm_75, sm_80, sm_86, sm_89, sm_120 + PTX`.

To use in `traiNNer-redux`: copy `flashrelay_arch.py` into `traiNNer/archs/`, and copy `traiNNer/ops/` and `traiNNer/csrc/flashrelay/` into your `traiNNer/` folder (no `__init__.py` files are included, so existing files are not overwritten). Prebuild the 5-SM fatbin once—or let `flashrelay_ops.py` JIT-compile on first CUDA training run:

```bash
python traiNNer/csrc/flashrelay/build.py --audit
```

When available, `FlashRelay` dispatches to the compiled kernels automatically during CUDA BF16/FP16 training and falls back to pure PyTorch otherwise (CPU, FP32 eval, ONNX/TensorRT export, or environments without `nvcc`). Setting `use_check=True` enables non-reentrant selective activation checkpointing across all 48 blocks (recomputing SDPA inside backward for exact compiled `Q/K/V/O/LSE` consistency), cutting peak activation VRAM by **~78%** (`13.89 → 3.09 GiB` at `B=16`, `6.14 GiB` at `B=32`) for **~13–15%** compute overhead.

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

*Recommended pairing:* use `max-autotune-no-cudagraphs` + external CUDA Graph (with decoupled `_foreach` gradient accumulation for `accum > 1`) for maximum unchecked speed on 16+ GB GPUs (on 16 GB Ada/RTX 4080, `b8a4` fits inside the 64 MiB L2 cache and outperforms `b16a1`/`b16a2` at half the VRAM); use `default` + external CUDA Graph for lowest VRAM and highest checkpointed throughput with `use_check=True` (including 10 GB GPUs at `B=16/32`); use `eager` + custom graph for instant startup. Avoid nesting `mode="max-autotune"` inside an external CUDA Graph.

### TensorRT deployment

The [TensorRT converter](converter/README.md) (`flashrelay-convert`) exports trained checkpoints (current `v3`, `v2`, and legacy `v1`) into self-contained `.engine` files with FlashRelay's 5-SM zero-spill CUDA plugins (`SM75, SM80, SM86, SM89, SM120 + PTX`; `985` audited kernel entries, `0` spills, `0` `LDL`/`STL`, `0` PTX `.local`) embedded directly inside the engine, so any application using the same TensorRT version can load the engine with no external plugin library:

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
| Legacy `v1 800K` fixed (WSL2 TRT 11.4) | `576×576 → 1152×1152` | `12.28 ms` `p10` | `65.41 dB` | `0.00114` |

## 6  Terminology

| Term | Meaning |
|---|---|
| PU2 | PixelUnshuffle by 2: packs `2 × 2` input neighborhoods into half-resolution tokens. |
| Dual-origin `(0,0)` / `(1,1)` | Parallel PU2 streams aligned to even and shifted odd input coordinates. |
| Bifocal `W8 + W32` | Split-head attention pairing `8 × 8` near windows and `32 × 32` far windows. |
| Flash-IET | `16 × 16` tile-routed sparse far attention with two-hop *Seed → Reuse → Explore* chaining. |
| Regional Flash-ATD | Zero-sort 64-atom adaptive dictionary aggregated across `3 × 3` of `32 × 32` tiles. |
| SlowGain | Training-time `g = 4` scale reparameterization folded losslessly prior to export. |

## References

[1] J. Liang, J. Cao, G. Sun, K. Zhang, L. Van Gool, and R. Timofte. SwinIR: Image Restoration Using Swin Transformer. *ICCV Workshops*, 2021. [arXiv:2108.10257](https://arxiv.org/abs/2108.10257).

[2] X. Chen, X. Wang, J. Zhou, Y. Qiao, and C. Dong. Activating More Pixels in Image Super-Resolution Transformer (HAT). *CVPR*, 2023. [arXiv:2205.04437](https://arxiv.org/abs/2205.04437).

[3] L. Zhang, Y. Li, X. Zhou, X. Zhao, and S. Gu. Transcending the Limit of Local Window: Advanced Super-Resolution Transformer with Adaptive Token Dictionary (ATD). *CVPR*, 2024. [arXiv:2401.08209](https://arxiv.org/abs/2401.08209).

[4] C. Meng, W. Long, and S. Gu. From Local Windows to Adaptive Candidates via Individualized Exploratory: Rethinking Attention for Image Super-Resolution (IET). 2026. [arXiv:2601.08341](https://arxiv.org/abs/2601.08341).

[5] D. Lee, S. Yun, J. Im, and Y. Ro. Rank-Factorized Implicit Neural Bias: Scaling Super-Resolution Transformer with FlashAttention. 2026. [arXiv:2603.06738](https://arxiv.org/abs/2603.06738).

[6] T. Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. *ICLR*, 2024. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).
