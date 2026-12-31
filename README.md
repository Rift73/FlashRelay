# FlashRelay: Fast, High-Fidelity 2× Image Super-Resolution

[Typeset paper (PDF)](FlashRelay.pdf) · [Research compendium (PDF)](research.pdf) · [Architecture (`flashrelay_arch.py`)](flashrelay_arch.py) · [TensorRT converter](converter/README.md) · [License](LICENSE)

FlashRelay has two models for RGB single-image super-resolution. Both take NCHW tensors in [0, 1] and produce a 2× image. Select the model that matches your training checkpoint.

- **`flashrelay_details`** uses the W8 Six backbone without overlapping cross-attention (OCAB). It keeps the dense edge-enhanced exits, six early local paths, dual-origin RGB tail and parallel high-resolution reconstruction.
- **`flashrelay_denoise`** uses the same W8 reconstruction and adds a brightness correction for repeating grids and excess grain. It keeps the RGB differences predicted by the backbone.

The PDFs describe earlier experiments. The source, checkpoint markers and deployment notes below describe the current models.

## 1  Overview and Model Spec

Both models predict a residual over a bicubic 2× base. The main trunk processes packed grids at half the input height and width. Given a `576×576` input, this produces a `288×288` trunk and `1152×1152` output. Arbitrary positive spatial sizes in PyTorch are padded and cropped at the boundary. The TensorRT build has a fixed shape.

$$y = \operatorname{Bicubic}_{2\times}(x) + R(x) \tag{1}$$

| Property | `flashrelay_details` | `flashrelay_denoise` |
|---|---|---|
| Factory / scale | `flashrelay_details(scale=2, use_check=False)` | `flashrelay_denoise(scale=2, use_check=False)` |
| Checkpoint schema | `[-6, 4, 8, 0, 0, 128, 12]` (raw) | `[-6, 5, 8, 0, 0, 128, 12]` (raw) |
| Backbone layout | Dual-origin PU2 (128 channels), 33 blocks in G0–G4, regional Flash-ATD, 13 blocks in G5 | Same W8 backbone and exits |
| Exit refinement (2 blocks) | Private exit tower (`priv_block`, `priv_block_2`) on Haar-packed tail/tap/stem feedback | Same private exit tower |
| Reconstruction | RGB and phase residuals, HR convolution and parallel 32-channel upsampling path | Same reconstruction, followed by `LumaGuard` |
| Parameters | 14,247,966 trainable / 9,714,302 folded | 14,247,968 trainable / 9,714,304 folded |

The 48 bifocal blocks include two exit-refinement blocks. The families share a layout, not a state dictionary.

## 2  How the models work

### 2.1  Two Overlapping Pixel Grids (Dual-Origin Packing)

- **Plain-English idea:** Packing every `2×2` block of input pixels into one token (`PixelUnshuffle(2)`) shrinks the image grid by 4× so the Transformer runs at high speed. The catch is that tile borders always fall on even pixel coordinates `(0, 0)`, which can split a thin line or fine dot pattern right down the middle. FlashRelay solves this by running a **second, companion grid shifted diagonally by 1 pixel** `(1, 1)` — like laying two sheets of graph paper half a square apart so no edge ever falls exclusively on a seam.
- **Exact mechanics:** A `3×3` full-resolution stem extracts `16` channels and concatenates them with the `3` mean-shifted RGB channels (`19` channels total). A shared `3×3` stem convolution packs this into two `128`-channel `H/2 × W/2` streams: the **primary stream** at origin `(0, 0)` and the **companion stream** shifted by `(+1, +1)`. The companion stream stays synchronized with the primary trunk through `PhaseCrossing` modules after groups `G0`, `G2`, `G4`, and synthesis `G5`, refines through a dedicated FFN (`side_norm_g4` + `side_ffn_g4`) before `G4` crossing, and injects reverse-projected updates back into the primary trunk at `G2` and `G4`.

### 2.2  Near + Far Vision (Bifocal Attention)


- **Exact mechanics:**
  - Each bifocal block normalizes tokens in FP32 and produces `Q`, `K`, `V`, and a sigmoid output gate through one unified linear layer (`448` channels).
  - **Near heads (`8×8` windows = `16×16` input pixels):** capture fine edge geometry, alternating shifts of `0` and `4` tokens across consecutive blocks.
  - **Far heads (`32×32` windows = `64×64` input pixels):** capture broader texture and tone, alternating shifts of `0` and `16` tokens.
  - **Head allocation:** the first block (`G0.0`) uses `(4 near, 0 far)` to lock in clean local edges; most trunk blocks use `(2 near, 2 far)`, shifting to `(1 near, 3 far)` in deep synthesis blocks of `G4` and `G5`.
  - **Position:** each query and key uses 24 content channels and 8 Fourier channels [5].
  - **Spatial-Gated FFN:** each block finishes with a `3×3` depthwise spatial-gated feed-forward network (`128` channels) using FP32 inner gate normalization.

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
- **Mechanics:** 64 slots pool information over a 3×3 neighborhood of 32×32 tiles. Pool and read temperatures start at 4; the upper bound is 8 in both families.

### 2.5  Different paths to RGB

**Details.** Each G0–G4 exit adds a learned projection of all block outputs to the final block, then applies a channel-gated edge convolution as a residual. In G0 and G1, blocks 0, 2 and 4 each add a local branch from the block input before the history tap. The final readout combines two packed origins, a G2 tap and private refinement. In parallel, a 32-channel path uses two successive 2× PixelShuffle stages with pixel attention. A separate LR feature projection supplies 16 HR channels. In the TensorRT graph, the 11-channel HR correction and the 48-channel parallel correction become one 59-channel projection. This model can predict RGB detail directly; it has no hard constraint preventing a color change on neutral input.

**Denoise.** The same reconstruction runs first. `LumaGuard` estimates a repeating brightness error from the residual over bicubic at each subpixel position. It reduces this correction near edges and regular input patterns, then smooths weak, dense, non-repeating texture. This can soften grain already present in the input. Choose Details to retain it. Both corrections are active at initialization. Two learned parameters scale the local grid correction (0.875–1.125) and grain blend (0.68–1.00); they cannot turn these operations off. The same correction is applied to R, G and B. Brightening stops when the highest channel reaches 1; darkening stops when the lowest reaches 0. Pixels already at or outside either limit are left unchanged. It cannot recover color missed by the backbone, remove every grid or guarantee unchanged color after additional training.

## 3  Training and export

- **Training parameters.** Both families retain SlowGain and the same edge branches. The branches form the effective convolution kernel during training; export folds them into fixed weights. Denoise adds two scalar parameters.
- **Training acceleration.** The model file includes optional Triton implementations. The separate [training attention sources](flashrelay_training/) target compiled, non-deterministic single-GPU training on the supported Linux/CUDA stack. They are not TensorRT plugins and are not needed to load a checkpoint. See the build instructions below.
- **Export.** Call `prepare_for_export()` on a CPU FP32 model in evaluation mode. It returns a separate frozen model. Keep the unfused training checkpoint; the converter reads raw weights.

## 4  Usage and Deployment

### PyTorch and `traiNNer`

[flashrelay_arch.py](flashrelay_arch.py) is a **single self-contained file** requiring only PyTorch (plus optional Triton on CUDA for accelerated BF16 training). Placing it in `traiNNer/archs/` automatically registers **`flashrelay_details`** and **`flashrelay_denoise`** in `traiNNer`'s `ARCH_REGISTRY` (`network_g: { type: flashrelay_details, scale: 2, use_check: false }` or `type: flashrelay_denoise`):

```python
import torch
from flashrelay_arch import flashrelay_details, flashrelay_denoise

model_details = flashrelay_details(scale=2)                     # Training (W8, no OCAB)
model_denoise = flashrelay_denoise(scale=2)                     # Training (W8, luma guard)
model_lowmem  = flashrelay_details(scale=2, use_check=True)     # Activation checkpointing

# Non-mutating lossless folding on a CPU FP32 eval model before inference/export:
deploy = model_details.eval().prepare_for_export()
with torch.inference_mode():
    sr = deploy(torch.rand(1, 3, 256, 256))
```

For raw FP32 checkpoints, use `FlashRelayDetails.from_state_dict(state)` or `FlashRelayDenoise.from_state_dict(state)`. Details requires the W8 marker above, all six local branches and both HR paths. Six revisions 1–3 contain OCAB and are incompatible. The W16 experiment (`[-6, 4, 16, 0, 0, 128, 12]`) can have the same parameter shapes but uses different windows and shifts. Do not relabel either checkpoint or reuse its optimizer state. Legacy v4 Denoise (`[12, 0, 0]`) needs the earlier code and converter.

To initialize the new Denoise model, use `FlashRelayDenoise.from_details(state)` or the converter from the repository root:

```sh
python -m converter.flashrelay_convert.init_denoise details.safetensors denoise_init.safetensors
```

Use unfused W8 Details weights. The destination must be new. Convert the live generator and its EMA separately if you have both. This is a weight transfer, not an optimizer resume or a trained Denoise checkpoint. Do not edit the marker by hand.

### Optional training attention kernels

For a trainer that consumes `get_compile_post_grad_pass`, place `flashrelay_training/` alongside `flashrelay_arch.py`. Build before starting the worker:

```sh
python flashrelay_training/build.py dry-run
python flashrelay_training/build.py build
python flashrelay_training/build.py verify
python flashrelay_training/build.py enable
```

The optional pack specializes the compiled generator, including the generator in GAN training. It covers unmasked FP32 W32 (two heads, 1,024 queries) and tile-routed attention (one head, 256 queries), both with 1,024 keys, plus their gradients. Other cases, including BF16 attention, use native PyTorch. It matches actual static tensor geometry; there is no recipe whitelist for batch, gradient accumulation or crop. It does not replace every attention operation. The trainer must pass the model's compiler hook to Inductor; calling vanilla `torch.compile` by itself does not install the hook.

This source build targets Linux x86-64, SM 12.0, PyTorch CUDA 13.4 commit `45a70b7c0d318efced057e4c1adb33b936c52523` and nvcc 13.4.92. It checks headers from PyTorch and the CUTLASS copy in the TensorFlow wheel against `headers.sha256`. Header patches are applied in a private build directory, not to installed packages. Build products and active manifests are machine-local. Rebuild and re-enable after changing kernel sources. The raw PyTorch models do not require this stack.

### TensorRT Deployment

The [TensorRT converter](converter/README.md) identifies both families by the raw schemas above. Regenerate ONNX and engine files from a matching checkpoint. The bundled Details (32 creators, SM 12.0 + PTX) and Denoise (33 creators, adding `Six_LumaGuard`) libraries specialize the `576×576` FP16 graph, while the multi-arch `flashrelay_any` library (14 `FR_Any*` creators, SM 8.0/8.6/8.9/12.0 + PTX) adds arbitrary fixed resolutions (`--size WxH`, multiples of 4 `>= 32×32`), Ampere/Ada support for `flashrelay_details`, and overflow-safe BF16 residual-trunk builds (`--precision auto|bf16`). Each engine embeds its matching CUDA library, so a compatible TensorRT runtime can load a trusted engine without an external plugin file:

```text
flashrelay-convert model.safetensors --size 576x576
flashrelay-convert model.safetensors --size 720x540
flashrelay-convert model.safetensors --size 576x576 --test photo.png
```


TensorRT and PyTorch do not have the same precision contract. A converter build runs its own accuracy check unless explicitly skipped. Measure replay latency on the actual target GPU; measurements from other architectures are not interchangeable.

## 5  Plain-English Glossary

| Term | Plain-English Meaning |
|---|---|
| **PixelUnshuffle-2 (`PU2`)** | Groups each `2×2` square of input pixels into a single half-resolution token, cutting token count by 4×. |
| **Dual-origin `(0,0)` / `(1,1)`** | Two overlapping `PU2` grids offset by 1 pixel diagonally so edges never get stranded on tile seams. |
| **Bifocal Attention (`W8 + W32`)** | Splits attention heads in most blocks between small `8×8` local windows (sharp edges) and wide `32×32` windows (textures and shading). |
| **Fourier wave lanes** | Eight extra cosine/sine channels appended to `Q` and `K` so FlashAttention knows exact 2D pixel offsets without a lookup table. |
| **Flash-IET (Tile-Routed Attention)** | Groups tokens into `16×16` tiles and attends only to self + the top-3 most similar tiles using *Seed → Reuse → Explore* two-hop search. |
| **Regional Flash-ATD** | A 64-slot learned texture palette pooled across `3×3` neighborhoods of `32×32` tiles (`192×192` input pixels), with zero token sorting. |
| **SlowGain** | A training parameterization that scales selected weights by four and folds the factor into the export weights. |
| **High-resolution correction** | A spatial convolution mixes neighboring output pixels after the unpacking steps. |
| **LumaGuard** | Denoise adjusts brightness equally in all three channels, preserving the color differences predicted by W8 before final rounding. |

---

## References

[1] J. Liang, J. Cao, G. Sun, K. Zhang, L. Van Gool, and R. Timofte. SwinIR: Image Restoration Using Swin Transformer. *ICCV Workshops*, 2021. [arXiv:2108.10257](https://arxiv.org/abs/2108.10257).

[2] X. Chen, X. Wang, J. Zhou, Y. Qiao, and C. Dong. Activating More Pixels in Image Super-Resolution Transformer (HAT). *CVPR*, 2023. [arXiv:2205.04437](https://arxiv.org/abs/2205.04437).

[3] L. Zhang, Y. Li, X. Zhou, X. Zhao, and S. Gu. Transcending the Limit of Local Window: Advanced Super-Resolution Transformer with Adaptive Token Dictionary (ATD). *CVPR*, 2024. [arXiv:2401.08209](https://arxiv.org/abs/2401.08209).

[4] C. Meng, W. Long, and S. Gu. From Local Windows to Adaptive Candidates via Individualized Exploratory: Rethinking Attention for Image Super-Resolution (IET). 2026. [arXiv:2601.08341](https://arxiv.org/abs/2601.08341).

[5] D. Lee, S. Yun, J. Im, and Y. Ro. Rank-Factorized Implicit Neural Bias: Scaling Super-Resolution Transformer with FlashAttention. 2026. [arXiv:2603.06738](https://arxiv.org/abs/2603.06738).

[6] T. Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. *ICLR*, 2024. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).
