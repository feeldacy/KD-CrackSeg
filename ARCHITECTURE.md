# Architecture of the LACTNet teacher/student pair

This document explains what the two networks in this repository actually are and
how they work, in enough detail to reimplement them or to defend their design
in a paper. Everything here is read off the source code; the shapes and the
parameter counts were measured, not estimated.

---

## 1. What the model does

Both networks perform **binary segmentation of surface defects** on 256×256 RGB
tiles. The decoder ends at the second LAM; its logits are the model prediction.

| Output | Shape | Meaning |
| --- | --- | --- |
| `logits` | (B, 1, 256, 256) | raw defect-vs-background logits |
| `auxiliary_loss` | scalar | LAM3 deep-supervision loss when targets are passed |

The model has one output tensor. These are **logits, not probabilities**; the
sigmoid is applied by the loss wrapper and during evaluation.

---

## 2. The two networks at a glance

| | Teacher | Student |
| --- | --- | --- |
| File | `teacher_lactnet.py` | `student_lactnet.py` |
| Class | `LACTNet` | `LACTNet` |
| Encoder | Swin Transformer branch **+** Conv branch | Conv branch only |
| Skip connections | AFFM-fused features | raw Conv features |
| Decoder | DUC ×3, ending at LAM2 | DUC ×3, ending at LAM2 |
| Parameters | 24.673 M | 14.556 M |
| FLOPs @256² | 18.449 G | 13.594 G |

The student is a separately defined convolutional model. The teacher adds a
Swin Transformer encoder and AFFM feature fusion; both use the same LAM output
and can participate in single-output knowledge distillation.

---

## 3. Data flow

### 3.1 Teacher

```
input (B,3,256,256)
│
├─ SWIN BRANCH ─────────────────────────────────┐
│  patch_embed  Conv2d(3→64, k=4, s=4) + LN      │  (B,64,64,64)
│  pos_embed    learned absolute position        │
│  swin1        W-MSA + SW-MSA                   │  (B,64,64,64)
│  swin_down1   Conv2d(64→128, k=2, s=2)         │
│  swin2        W-MSA + SW-MSA                   │  (B,32,32,128)
│  swin_down2   Conv2d(128→256, k=2, s=2)        │
│  swin3        W-MSA + SW-MSA                   │  (B,16,16,256)
│  swin_down3   Conv2d(256→512, k=2, s=2)        │
│  swin4        W-MSA + SW-MSA                   │  (B, 8, 8,512)
│                                                 │
└─ CONV BRANCH ──────────────────────────────────┤
   conv1  ConvBlock(3→32)                         │  (B, 32,128,128)
   conv2  ConvBlock(32→64)                        │  (B, 64, 64, 64)
   conv3  ConvBlock(64→128)                       │  (B,128, 32, 32)
   conv4  ConvBlock(128→256)                      │  (B,256, 16, 16)
   conv5  ConvBlock(256→512)                      │  (B,512,  8,  8)
                                                 │
   AFFM FUSION (per scale, Swin_i ⊕ Conv_{i+1}) ───┤
   affm1(s1, c2)   → (B, 64, 64, 64)              │
   affm2(s2, c3)   → (B,128, 32, 32)              │
   affm3(s3, c4)   → (B,256, 16, 16)              │
   affm4(s4, c5)   → (B,512,  8,  8)              │
                                                 │
   DECODER (DUC: pixel-shuffle upsample + skip + dilated residual)
   d1(f4, f3)  → (B,256, 16, 16)                 │
   d2(d1, f2)  → (B,128, 32, 32)                 │
   lam3(d2)    → (B,128, 32, 32) + aux logits l3  │
   d3(d2, f1)  → (B, 64, 64, 64)                 │
   lam2(d3)    → logits l2 (B,1,64,64)             │
   interpolate l2 to input size → logits (B,1,256,256)
```

### 3.2 Student

Identical from the Conv branch down. The differences:

- no `patch_embed`, `pos_embed`, `swin1..4`, `swin_down1..3`
- no `affm1..4`; the skip features are the raw Conv outputs
  (`d1(c5,c4)`, `d2(d1,c3)`, `d3(d2,c2)`)

The output is the upsampled LAM2 logits in both models.

---

## 4. The building blocks

### 4.1 Patch embedding and position embedding

`modules/patch_embedding.py` — a strided 4×4 convolution turns the RGB image
into 64×64 tokens of 64 channels, followed by LayerNorm. It asserts the input
is divisible by 4.

`modules/position_embedding.py` — learned absolute position embeddings of
shape (1, 4096, 64), added to the token sequence.

> **The input resolution is locked to 256×256.** The position embedding table is
> sized for `img_size=256`, so feeding a different resolution either fails or
> silently truncates the table. This is also why the Concrete dataset's masks
> are rasterised at 256×256 rather than downsampled from 1280×1280.

### 4.2 Swin Transformer blocks

`modules/swin_transformer.py`. Each `SwinBlock` is two `SwinTransformerBlock`s:

1. **W-MSA** — window multi-head self attention inside non-overlapping 7×7 windows
2. **SW-MSA** — the same, but with the feature map cyclically shifted by 3 pixels
   so that information crosses window borders

Each block is pre-norm (`LayerNorm` → attention → residual, `LayerNorm` → MLP →
residual) with a 4-head MLP expansion of 4×. Window attention uses a learned
relative-position bias table.

The window size is fixed at 7 while the stage resolutions are 64, 32, 16 and 8,
so the 8×8 stage is effectively fully attended.

**Cost:** the Swin branch is 9.356 M parameters, 37.7 % of the teacher.

### 4.3 Conv blocks

`modules/conv_block.py`. Each block is:

```
5×5 Conv (stride 1) → BN → GELU
3×3 Depthwise Conv (stride 1) → 1×1 Pointwise Conv → BN → GELU
3×3 Depthwise Conv (stride 2) → 1×1 Pointwise Conv → BN → GELU
```

The 5×5 kernel gives a wide receptive field cheaply; the depthwise/pointwise
pair keeps the parameter count low; the final stride-2 depthwise convolution
does the downsampling. Every block halves the spatial resolution, so
`conv1..conv5` walk 256 → 128 → 64 → 32 → 16 → 8.

**Cost:** the Conv branch is 5.077 M parameters, 20.5 % of the teacher.

### 4.4 AFFM — asymmetric feature fusion

`modules/affm.py`. Each AFFM takes the Swin feature and the Conv feature at
the same scale and fuses them:

```
Swin  → 3×3 Depthwise Conv → 1×1 Conv → BN → ReLU  ─┐
Conv  → 1×1 Conv → BN → ReLU                       ─┴─ concat → 3×3 Depthwise → 1×1 → BN → ReLU
                                                                  │
                                                          ChannelAttention (SE) → multiply
```

The channel attention is the classic squeeze-and-excite: global average pool →
1×1 → ReLU → 1×1 → sigmoid, giving a per-channel weight. The result is
re-weighted so that channels which matter for the fused representation survive.

Each branch contributes half of the output channels (`out_channels // 2`).

Note the pairing: AFFM *i* fuses Swin stage *i* with Conv stage *i+1*, because
both sit at the same spatial resolution (Swin's stride-4 patching means Swin
stage 1 is at 64×64, which is Conv stage 2).

### 4.5 DUC — decoder unit

`modules/duc.py`, with `modules/psu_module.py` and `modules/residual_block.py`.

**PSU** (pixel-shuffle upsampling): a 3×3 convolution expands the channels by
4× and `nn.PixelShuffle` rearranges them into a 2× larger map. This is
sub-pixel convolution, which avoids the checkerboard artefacts that plain
transposed convolution produces — important when the target is a thin crack.

**ResidualBlock**: three dilated 3×3 convolutions with dilation 1, 2 and 5,
each followed by BN and ReLU, then squeeze-and-excite weighting, then a 1×1
shortcut addition and a final ReLU. The three dilation rates let one block
aggregate context at several scales without extra pooling.

A DUC unit is `PSU → concat with the skip → ResidualBlock`.

**Cost:** the three DUC units total 9.480 M parameters, 38.4 % of the teacher
and 65.1 % of the student. The decoder is the single largest cost in the
network, and it is the part the student keeps in full.

### 4.6 LAM — label-aware module

`modules/lam.py`. It is four lines of code and it does something important:

```python
logits = self.proj(U)          # 1×1 conv → (B,1,h,w) coarse mask prediction
mask   = torch.sigmoid(logits)
U_bar  = U * mask               # gate the feature map with the predicted mask
return U_bar, logits
```

The decoder feature is gated by the network's own current belief about where
the defect is. Only the channels inside a predicted defect region survive to
the next stage. This focuses the network's capacity on the target and
suppresses background clutter — and it returns the logits so the coarse mask
can be supervised directly.

The LAM2 output `l2` (1/4 resolution, 64×64) is upsampled and used as the
primary prediction. LAM3's `l3` (1/8 resolution, 32×32) is used for auxiliary
deep supervision (see §6).

### 4.7 Prediction

The network ends at LAM2. Its 1×1 projection produces `l2`, which is bilinearly
upsampled to the input resolution and returned as `logits`. There are no
separate main, side, semantic, boundary, or fusion heads.

---

## 5. Why two encoders

Cracks, pitting and spalling are thin, elongated, low-contrast structures
embedded in large, texture-rich backgrounds.

- The **Conv branch** has a strong local inductive bias and high spatial
  resolution early on — it resolves fine detail, but its receptive field grows
  slowly.
- The **Swin branch** provides long-range context and global structure at
  every scale — it can tell a crack from a joint between two concrete slabs,
  which is a decision that depends on context far from the crack itself.

The AFFM modules let the network decide, per scale and per channel, how much
to trust each view. The teacher is therefore not "a transformer plus a CNN" but
an explicitly adaptive fusion of a local-detail and a global-context
representation.

The student keeps only the Conv branch, which is why it is smaller but also
why distillation is needed to recover some of the teacher's context awareness.

---

## 6. How a training step works

`train.py`. One batch of `(image, mask)` goes through:

```
loss =   L(logits, mask)                                 # dice+bce or focal+dice
      + 0.5 · L_aux(l3, mask)                            # LAM3 deep supervision
      +  kd_w · L_KD(student, teacher)                   # distillation only
```

- **Deep supervision** compares LAM3's `l3` (32×32) against the mask downsampled
  to its resolution with nearest-neighbour interpolation, using binary
  cross-entropy. The primary loss supervises LAM2's upsampled logits.
- **Loss weights** `--aux_w` (0.5) and `--kd_w` (1.0) are
  command-line arguments. The available losses are `dice_bce`, `dice_focal` and
  `tversky_focal` (`modules/total_loss.py`), all binary.

---

## 7. Knowledge distillation

`train.py --mode distill` trains the student against a frozen teacher.

```python
def distillation_loss(student_logits, teacher_logits, temperature):
    student_logits = student_logits / T
    teacher_probs  = sigmoid(teacher_logits / T)
    # Bernoulli KL over [1-p, p], summed over the channel, averaged over pixels
    return KL(student || teacher) · T²
```

The student and teacher's single `logits` output is distilled.

Three things to keep in mind:

1. **The KD loss is Bernoulli**, matching the binary formulation. It would have
   to be rewritten as a softmax KL for a multi-class model.
2. **The teacher must be trained on the same dataset.** The KD term matches
   logit distributions, so a teacher trained on DeepCrack hairlines is a poor
   supervisor for a Concrete model whose foreground is large pitting regions.
3. The `T²` factor keeps the gradient magnitudes comparable as the temperature
   changes.

---

## 8. Evaluation

`evaluate.py` computes metrics over the whole test split with
`modules/metrics.py`:

| Metric | How it is aggregated |
| --- | --- |
| `acc`, `precision`, `recall`, `f1`, `iou` | over pooled TP/FP/FN/TN of the entire split |
| `dice`, `iou_img` | mean of the per-image scores |

Note that `dice` is a **mean of per-image Dice**, which is not the same number
as `f1` computed from pooled counts. The two columns in the manuscript tables
have to be read with that in mind.

---

## 9. Parameter breakdown

Measured on the actual models with
`python model_complexity.py --model all --device cpu --warmup 0 --iterations 1`:

**Teacher — 24.673 M**

| Component | Parameters | Share |
| --- | ---: | ---: |
| Encoder (Swin + Conv branches) | 14.433 M | 58.5 % |
| Decoder (3 × DUC) | 9.480 M | 38.4 % |
| AFFM ×4 | 0.761 M | 3.1 % |
| LAM ×2 | <0.001 M | <0.1 % |

**Student — 14.556 M**

| Component | Parameters | Share |
| --- | ---: | ---: |
| Decoder (3 × DUC) | 9.480 M | 65.1 % |
| Conv encoder | 5.077 M | 34.9 % |
| LAM ×2 | <0.001 M | <0.1 % |

The teacher's Swin branch and AFFMs account for the difference between the
teacher and student parameter counts.

---

## 10. File map

| File | Contains |
| --- | --- |
| `teacher_lactnet.py` | Teacher `LACTNet` |
| `student_lactnet.py` | Student `LACTNet` |
| `arch_registry.py` | architecture registry; maps a checkpoint to the right class |
| `modules/patch_embedding.py` | `PatchEmbedding` |
| `modules/position_embedding.py` | `PositionEmbedding` |
| `modules/swin_transformer.py` | `WindowAttention`, `SwinTransformerBlock`, `SwinBlock` |
| `modules/conv_block.py` | `ConvBlock` |
| `modules/affm.py` | `ChannelAttention`, `AFFM` |
| `modules/duc.py` | `DUC` |
| `modules/psu_module.py` | `PSU` (pixel-shuffle upsampling) |
| `modules/residual_block.py` | `SEBlock`, `ResidualBlock` |
| `modules/lam.py` | `LAM` (label-aware module) |
| `modules/total_loss.py` | Dice / Focal / Tversky losses, `build_loss` |
| `modules/metrics.py` | `EvalMetrics` |
| `train.py` | training loop and single-output distillation loss |
| `evaluate.py` | test-split evaluation and visualisation |
| `model_complexity.py` | parameter / FLOP / FPS measurement |
| `dataset.py` | `SegDataset` — image + mask pairs at 256×256 |
| `data/registry.py` | dataset lookup, pair matching, on-demand mask conversion |
| `data/prepare.py` | COCO-polygon → mask PNG conversion |

---

## 11. Limitations worth knowing before you extend this

1. **The pipeline is binary.** The losses (Dice/Focal/Tversky), deep
   supervision (binary cross-entropy), distillation loss (Bernoulli KL) and
   `EvalMetrics` assume a single foreground channel. Moving to multiple defect
   classes means updating all of them together.
2. **The input resolution is fixed at 256×256** by the position embedding and
   the window sizes. Any larger-resolution experiment needs the position
   embedding interpolated and the Swin window scheme revisited.
3. **The FLOPs figure excludes elementwise operations, normalisation and
   interpolation.** It is a conv-and-matmul count and therefore understates
   actual runtime cost.
4. **The window size is hard-coded to 7** in `SwinTransformerBlock`, while the
   stage resolutions are 64, 32, 16 and 8. The finest stage is effectively
   global attention; the coarsest is heavily padded.
