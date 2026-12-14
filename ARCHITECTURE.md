# KD-CrackSeg Architecture

This document describes the architecture and executable pipeline in the current
`dev-cy-v2` working tree. It is derived from the source files, configuration,
tests, and measured values in this repository, rather than from the manuscript
or historical run descriptions.

The repository implements a teacher/student pair for dense defect
segmentation:

- `teacher_lactnet.py` defines `LACTNet` with a Swin Transformer branch, a
  convolutional branch, and adaptive feature fusion.
- `student_lactnet.py` defines a separate, smaller `LACTNet` with only a
  depthwise/separable convolution encoder.
- `train.py` trains the teacher, trains the student directly, or distills a
  frozen teacher into the student.
- `evaluate.py` evaluates a checkpoint and can produce per-sample overlays and
  contact sheets.
- `dataset.py` and `data/registry.py` provide data pairing, loading,
  augmentation, and dataset preparation.

The implementation is driven by one of the two modes declared in
`datasets.yaml`:

- Legacy binary mode for datasets without a `classes` list.
- Multi-class mode for datasets with an ordered `classes` list.

For a current multi-class dataset, `C = len(classes) + 1`, with class ID `0`
reserved for background and class IDs `1..len(classes)` assigned in YAML
order.

---

## 1. Repository layout

| Path | Responsibility |
| --- | --- |
| `teacher_lactnet.py` | Teacher model: Swin + convolution encoder, AFFM fusion, DUC decoder, LAM heads |
| `student_lactnet.py` | Student model: separable-convolution encoder, lightweight DUC decoder, LAM heads |
| `arch_registry.py` | Architecture-family lookup and checkpoint metadata/key compatibility |
| `train.py` | CLI training loop, supervised loss, deep supervision, distillation, validation, checkpoint saving |
| `evaluate.py` | Test-split evaluation, metric reporting, JSON/CSV reports, and visualizations |
| `dataset.py` | Image/mask loading, resizing, normalization, flips, and binary/multi-class label conversion |
| `datasets.yaml` | Dataset roots, split layout, thresholds, classes, and COCO preparation settings |
| `data/registry.py` | Dataset configuration lookup, pair discovery, split hold-out, and on-demand preparation |
| `data/prepare.py` | COCO polygon-to-binary-mask and per-class-label-map conversion |
| `modules/patch_embedding.py` | Non-overlapping 4x4 image patch projection |
| `modules/position_embedding.py` | Learned absolute position table for the 256x256 layout |
| `modules/swin_transformer.py` | Window attention, shifted-window attention, and Swin blocks |
| `modules/conv_block.py` | Teacher convolutional encoder blocks |
| `modules/dwsep_conv.py` | Student depthwise/separable convolution primitive |
| `modules/affm.py` | Asymmetric feature fusion and channel attention |
| `modules/duc.py` | Teacher and student decoder units |
| `modules/psu_module.py` | Pixel-shuffle upsampling for teacher and student |
| `modules/residual_block.py` | Dilated residual/SE block and student residual/SE block |
| `modules/lam.py` | Label-aware binary or multi-class feature gating |
| `modules/total_loss.py` | Binary and multi-class supervised losses |
| `modules/metrics.py` | Pooled binary metrics and multi-class per-class/confusion-matrix metrics |
| `model_complexity.py` | Parameter, estimated FLOP, and FPS measurement |
| `tests/test_multiclass.py` | Focused tests for LAM, multi-class metrics, validation, and checkpoint inference |
| `output/` | Saved evaluation JSONs and generated reports |
| `runs/` | Training checkpoints and validation file lists |

The `deform_conv_block.py` module is present, but neither the teacher nor
student model imports or instantiates it. It is not part of the current
architecture.

---

## 2. Dataset and split architecture

### 2.1 Dataset registry

`datasets.yaml` is the source of dataset configuration. Its three built-in
entries are:

| Dataset | Classes | Train/validation discovery | Test discovery |
| --- | --- | --- | --- |
| `DeepCrack` | `["crack"]` | `train.txt` equivalent through folder scan in `train_img`/`train_lab` | `test_img`/`test_lab` |
| `Crack500` | `["crack"]` | Three list files: `train.txt`, `val.txt`, `test.txt` | List file `test.txt` |
| `Concrete` | `["crack", "hole", "honeycomb", "pitting", "spalling"]` | Folder scan in `images/train`, `images/valid`, and label preparation | Folder scan in `images/test` |

All three datasets declare a `classes` list and therefore use multi-class
configuration in the current source. There is no legacy entry in
`datasets.yaml`, but `SegDataset` and the model still support a legacy
single-mask path for external or older datasets.

Dataset roots may be absolute or relative:

- Absolute roots in `datasets.yaml` are used directly.
- Relative roots require `--data_root` or `DATA_ROOT`.
- List strategy entries (`lists`) join each two-column path in the list to the
  dataset base.
- Folder strategy entries match an image stem to
  `<mask_dir>/<stem><mask_ext>`.

`split_pairs()` creates a deterministic held-out validation set for datasets
without a `val` split. It uses `random.Random(seed).shuffle(...)` and takes
`int(len(train_pairs) * val_ratio)` samples.

### 2.2 Common sample transformation

`SegDataset` receives `(image_path, mask_path)` pairs and performs:

1. Open RGB image and grayscale mask.
2. Resize image to `(256, 256)` with bilinear interpolation.
3. Resize mask to `(256, 256)` with nearest-neighbor interpolation.
4. In training mode, apply the same random horizontal or vertical flip to both
   image and mask.
5. Convert image to a float tensor and normalize with ImageNet mean
   `[0.485, 0.456, 0.406]` and standard deviation
   `[0.229, 0.224, 0.225]`.

Legacy masks become a binary float tensor using `mask_threshold / 255.0`.
Multi-class masks are converted to integer class IDs. The Concrete
`mask_value_map` maps source grayscale values to class names and then to IDs.

### 2.3 COCO polygon preparation

Concrete is a Roboflow COCO-segmentation export:

```text
E:/concrete-v8/
  images/
    train/    *.jpg, _annotations.coco.json
    valid/    *.jpg, _annotations.coco.json
    test/     *.jpg, _annotations.coco.json
  masks/      train/ val/ test/
  labels/     train/ val/ test/
```

`data.registry.ensure_prepared()` is called lazily from `get_pairs()` when a
`prepare` block exists. It:

- Reads `_annotations.coco.json`.
- Creates 256x256 binary masks.
- Creates 256x256 class-label PNGs.
- Skips annotation-negative images by default.
- Writes a `.version.txt` signature for the class and category configuration.
- Refreshes stale or incomplete label caches, while raising instead of silently
  mixing a stale cache.

Polygon rasterization uses supersampling by a factor of `4`. It:

- Scales polygon coordinates from source image dimensions to a `1024x1024`
  intermediate canvas.
- Rasterizes each polygon in a 255-valued grayscale canvas.
- Downsamples with PIL BOX resampling.
- Converts pixels to foreground only when coverage reaches the configured
  `25%` threshold.

Label rasterization assigns class IDs to polygons and sorts polygons by source
`area`, drawing smaller annotations last. Overlaps therefore favor the smaller,
later-drawn class regions. The default label layout is:

| Pixel ID | Class |
| ---: | --- |
| 0 | background |
| 1 | crack |
| 2 | hole |
| 3 | honeycomb |
| 4 | pitting |
| 5 | spalling |

The direct preparation command is:

```powershell
python -m data.prepare --src E:/concrete-v8
```

---

## 3. Shared model interface

Both teacher and student classes expose `LACTNet(in_ch=3, num_classes=1)` and
return a dictionary:

```python
{
    "logits": logits,
    "l3": l3,
    "auxiliary_loss": logits.new_zeros(()),
}
```

| Key | Binary shape | Multi-class shape | Meaning |
| --- | --- | --- | --- |
| `logits` | `(B, 1, 256, 256)` | `(B, C, 256, 256)` | Full-resolution raw logits |
| `l3` | `(B, 1, 32, 32)` | `(B, C, 32, 32)` | Auxiliary LAM3 logits |
| `auxiliary_loss` | scalar | scalar | Placeholder; training computes auxiliary loss externally |

The model does not apply sigmoid or softmax to `logits`; the caller interprets
raw logits:

- Binary: sigmoid probability, then threshold.
- Multi-class: argmax at full resolution.

At 256x256 input, neither model has separate boundary, semantic, or fusion
heads. LAM2 is the only full-resolution prediction head.

---

## 4. Teacher architecture

### 4.1 Input tensors

The teacher expects an RGB tensor with shape `(B, 3, 256, 256)`.

The network processes two encoders in parallel:

```text
RGB input (B,3,256,256)
│
├── Swin branch ────────────────────────────────┐
│                                               │
└── Convolution branch ─────────────────────────┤
                                                ▼
                                        AFFM fusion stages
                                                │
                                                ▼
                                  DUC decoder / LAM heads
                                                │
                                                ▼
                                  Full-resolution logits
```

### 4.2 Patch embedding

`PatchEmbedding` applies:

```text
Conv2d(3, 64, kernel_size=4, stride=4)
→ BCHW (B,64,64,64)
→ BHWC (B,64,64,64)
→ LayerNorm(64)
```

It asserts that both spatial dimensions are divisible by `4`. The patch grid
is therefore `(64, 64)`.

`PositionEmbedding` stores one learned table of shape `(1, 4096, 64)`. It
adds the first `H*W` entries to the patch tokens. This implementation can
partially truncate the table for a smaller resolution, but it is configured
and trained for 256x256.

### 4.3 Swin branch

At each Swin stage:

| Module | Input feature layout | Channels | Resolution |
| --- | --- | ---: | ---: |
| Patch embedding | `(B,64,64,64)` BHWC | 64 | 64x64 |
| `swin1` | `(B,64,64,64)` BHWC | 64 | 64x64 |
| `swin_down1` | `(B,64,64,64)` BCHW | 128 | 32x32 |
| `swin2` | `(B,32,32,128)` BHWC | 128 | 32x32 |
| `swin_down2` | `(B,128,32,32)` BCHW | 256 | 16x16 |
| `swin3` | `(B,16,16,256)` BHWC | 256 | 16x16 |
| `swin_down3` | `(B,256,16,16)` BCHW | 512 | 8x8 |
| `swin4` | `(B,8,8,512)` BHWC | 512 | 8x8 |

Stage downsampling uses strided 2x2 convolution. Swin stages retain BHWC
layout internally and switch to BCHW for downsampling and fusion.

Each `SwinBlock` consists of:

1. An unshifted window block with `shift_size=0`.
2. A shifted window block with `shift_size=3`.

Each `SwinTransformerBlock` follows a pre-normalized structure:

```text
x ← x + WindowAttention(LayerNorm(x))
x ← x + MLP(LayerNorm(x))
```

The MLP is `Linear(C, 4C) → GELU → LayerNorm(4C) → Linear(4C, C)`.
`WindowAttention` uses four heads, learned relative-position biases, and
window size `7x7`.

Padding and an attention mask support resolutions that are not exact multiples
of seven. The 64x64 and 32x32 stages form 9x9 and 5x5 window grids,
respectively. The 16x16 stage forms 3x3 grids, and 8x8 is a 2x2 window grid.

### 4.4 Teacher convolution branch

The teacher convolution stages are `ConvBlock` instances:

| Stage | Transform | Output shape |
| --- | --- | --- |
| `conv1` | 3 -> 32, downsample by 2 | `(B,32,128,128)` |
| `conv2` | 32 -> 64, downsample by 2 | `(B,64,64,64)` |
| `conv3` | 64 -> 128, downsample by 2 | `(B,128,32,32)` |
| `conv4` | 128 -> 256, downsample by 2 | `(B,256,16,16)` |
| `conv5` | 256 -> 512, downsample by 2 | `(B,512,8,8)` |

Every `ConvBlock` performs:

```text
5x5 convolution -> BatchNorm -> GELU
3x3 depthwise convolution -> 1x1 pointwise convolution -> BatchNorm -> GELU
3x3 depthwise convolution, stride 2 -> 1x1 pointwise convolution
→ BatchNorm -> GELU
```

The branch provides early fine-detail features and strong local inductive bias.

### 4.5 AFFM fusion

The fusion pairing is based on spatial resolution:

| AFFM | Swin feature | Conv feature | Output |
| --- | --- | --- | --- |
| `affm1` | `s1`, 64x64 | `c2`, 64x64 | 64 channels |
| `affm2` | `s2`, 32x32 | `c3`, 32x32 | 128 channels |
| `affm3` | `s3`, 16x16 | `c4`, 16x16 | 256 channels |
| `affm4` | `s4`, 8x8 | `c5`, 8x8 | 512 channels |

For each scale:

```text
Swin -> depthwise 3x3 -> 1x1 -> BN -> ReLU ─┐
                                             ├─ concat
Conv -> 1x1 -> BN -> ReLU ----------------───┘
        │
        ▼
3x3 depthwise -> 1x1 -> BN -> ReLU
        │
        ▼
SE/channel attention weights
        │
        ▼
fused feature * attention
```

Each branch contributes half of the output channel count. Channel attention
uses global average pooling, a reduction to `C/16`, ReLU, expansion to `C`,
and sigmoid.

### 4.6 Teacher decoder

The decoder is:

```text
d1(f4, f3) → (B,256,16,16)
d2(d1, f2) → (B,128,32,32)
LAM3(d2)  → gated features + l3 (B,C,32,32)
d3(d2_lam, f1) → (B,64,64,64)
LAM2(d3)  → gated features + l2 (B,C,64,64)
bilinear interpolate l2 → logits (B,C,256,256)
```

Every DUC unit is:

```text
PixelShuffle/PSU upsample 2x
→ concatenate encoder skip
→ teacher ResidualBlock
```

The teacher residual block has three regular convolutions with dilation rates
`1`, `2`, and `5`, plus batch normalization and ReLU. It then applies squeeze-
and-excite weights, adds a 1x1 shortcut, and applies a final ReLU.

---

## 5. Student architecture

The student has a convolution-only encoder and a lightweight student decoder.
It is intentionally structurally similar at the decoder side, but uses
`DWSep` and `StuDUC` rather than the teacher's full convolution and residual
blocks.

### 5.1 Student encoder

```text
input (B,3,256,256)
conv1 DWSep(3,32,stride=2)   → (B,32,128,128)
conv2 DWSep(32,64,stride=2)  → (B,64,64,64)
conv3 DWSep(64,128,stride=2) → (B,128,32,32)
conv4 DWSep(128,256,stride=2)→ (B,256,16,16)
conv5 DWSep(256,512,stride=2)→ (B,512,8,8)
```

`DWSep` is:

```text
3x3 depthwise convolution, stride configurable
→ BatchNorm
→ ReLU6
→ 1x1 pointwise convolution
→ BatchNorm
→ ReLU6
```

Bias is omitted from both convolution stages. There are no Swin stages,
position embeddings, or AFFM modules in the student.

### 5.2 Student skip connections and decoder

The student decoder directly skips its convolution stages:

```text
d1(c5,c4) -> (B,256,16,16)
d2(d1,c3) -> (B,128,32,32)
LAM3(d2)   -> l3
d3(d2_lam,c2) -> (B,64,64,64)
LAM2(d3)   -> l2
bilinear interpolate l2 -> full-resolution logits
```

`StuPSU` uses `DWSep` before pixel shuffle. `StuResidualBlock` uses three
`DWSep` blocks, batch normalization, ReLU, squeeze-and-excite channel
attention, and a DWSep-based shortcut.

The student residual blocks do not use the teacher's explicit dilation
configuration: `DWSep` currently uses fixed 3x3 padding and stride `1`.

---

## 6. LAM and prediction

`LAM(in_channels, num_classes)` applies a 1x1 class projection:

```text
U → Conv2d(in_channels, num_classes, 1x1) → logits
U_bar = U * mask
```

### Binary mode (`num_classes == 1`)

```python
mask = sigmoid(logits)
```

### Multi-class mode (`num_classes > 1`)

```python
prob = softmax(logits, dim=1)
mask = 1.0 - prob[:, :1]
```

The gate uses foreground confidence as `1 - background_probability`, while
`logits` remains C-channel class logits for cross-entropy, Dice, argmax
prediction, and per-class metrics.

LAM3 performs deep supervision at 32x32. LAM2 produces the final 64x64 logits,
which are bilinearly interpolated to the original image height and width.

---

## 7. Training pipeline

### 7.1 Modes

`train.py --mode` has three modes:

| Mode | Trainable model | Teacher | Purpose |
| --- | --- | --- | --- |
| `standard` | Teacher | Not loaded | Supervised teacher training |
| `student` | Student | Not loaded | Supervised student training |
| `distill` | Student | Teacher, frozen | Supervised student training plus KD |

The teacher checkpoint in distillation mode must match:

- `num_classes`
- the ordered `classes` list
- the model implementation and compatible key shapes

The script rejects mismatched class metadata.

### 7.2 Optimizer and scheduling

All modes use:

- AdamW
- Learning rate `1e-4` by default
- Weight decay `1e-4`
- Cosine annealing to zero over `--epochs`
- Gradient norm clipping to `1.0`
- CUDA AMP GradScaler when CUDA is available
- Fixed seed for Python, NumPy, and PyTorch

DataLoader settings are currently:

- Training: batch size `--bs`, shuffle on, 8 workers, pinned memory on CUDA,
  `drop_last=True`.
- Validation: batch size `--bs`, shuffle off, 4 workers.

### 7.3 Supervised losses

CLI choices:

| Name | Binary/multi-class | Formula |
| --- | --- | --- |
| `dice_bce` | Binary only | BCE on sigmoid probabilities + Dice |
| `dice_focal` | Binary only | Focal + Dice |
| `tversky_focal` | Binary only | Focal + Tversky |
| `ce_dice` | Multi-class only | Weighted/optionally weighted cross-entropy + per-present-class softmax Dice |

Binary losses convert raw logits to sigmoid probabilities inside
`LogitsLoss` and perform probabilistic calculations in float32, even under
CUDA autocast.

Multi-class cross-entropy/Dice loss:

```text
CE(logits, target, class_weights)
+ Dice-weighted mean over foreground classes present in the valid target
```

The dataset can provide optional class weights:

- `--class_weights 1.0,2.0,...`
- `--class_weights auto`

Automatic weights are inverse of training-mask pixel frequency, normalized
by their mean. The weights include the background slot.

### 7.4 Auxiliary/deep-supervision loss

For every batch:

```text
main_loss = segmentation_loss(full-resolution logits, target)
aux_loss  = BCE/lAM3 vs. target downsampled to 32x32     # binary
          or cross_entropy(l3, target downsized to 32x32) # multi-class

supervised_loss = main_loss + aux_w * aux_loss
```

The default `--aux_w` is `0.5`. LAM3 targets use nearest-neighbor
interpolation. In binary mode, the 32x32 mask is treated as a single channel.
In multi-class mode, ignore ID `255` is accepted.

### 7.5 Knowledge distillation

In `distill` mode, the teacher is moved to its device and set to `eval()` with
no gradient propagation.

For binary logits:

```text
student logits = student_logits / T
teacher probs = sigmoid(teacher_logits / T)
KL(Bernoulli(student || teacher)) summed over class channels
× T^2
```

The Bernoulli probability vectors are `[1-p, p]`. The teacher probability
and complementary probability are clamped away from exact zero and one.

For multi-class logits:

```text
KL(Categorical student_softmax / softmax teacher)
summed over classes and averaged over pixels
× T^2
```

Both implementations compute `KL(student || teacher)`, not
`KL(teacher || student)`. In binary mode the implementation is
`F.kl_div(logsigmoid([-s/T, s/T]), [1-p(t/T), p(t/T)])` summed over
foreground/background channels. In multi-class mode it is
`F.kl_div(log_softmax(s/T), softmax(t/T))` summed over classes.
The effective KD scale is `T² * --kd_w`.

The complete step is:

```text
loss = supervised_loss + kd_w * kd_loss
```

Defaults are `kd_w=1.0` and `kd_temperature=2.0`.

### 7.6 Validation and checkpoints

After each epoch, the script runs `EvalMetrics` on the validation loader.

- Binary mode selects `--threshold 0.5`.
- Multi-class mode reports foreground mean IoU and foreground mean precision,
  recall, and F1 in the printed validation summary.

Every epoch writes `last.pth`:

```text
model        model.state_dict()
opt          optimizer state
epoch        zero-based epoch index
model_type   teacher or student
mode         standard, student, or distill
arch         lactnet
num_classes  C
classes      ordered class names or null
```

When validation F1 improves, `best.pth` is written with the model metadata.
The `best.pth` format excludes optimizer state to reduce size.

The script writes `<out>/val_files.txt` containing validation image filenames.

### 7.7 Initialization and compatibility

`--init_from` loads only compatible weight tensors:

- Key must exist in the destination state dictionary.
- Tensor shape must match exactly.
- Mismatched/missing keys are printed and skipped.

`arch_registry.load_compatible_checkpoint()` is used by evaluation and
distillation. It performs the same shape-guarded, non-strict load.

Checkpoint metadata is recovered from:

1. `num_classes` in a checkpoint dictionary.
2. `lam2.proj.weight.shape[0]` if metadata is absent.
3. Legacy bare state dicts default to `num_classes=1`.

Role detection checks for teacher keys (`affm`, `patch_embed`, `swin`) or
student `conv1` keys. `detect_arch()` also recognizes explicit `arch`,
`model_type`, or `role` metadata.

### 7.8 Reporting and optional training controls

The following defaults preserve the original behavior:

| Flag | Default | Effect |
| --- | --- | --- |
| `--class_weights` | `None` | Accepts `auto`, `auto_log`, or comma-separated weights |
| `--class_weight_max_ratio R` | no clipping | Clips max/min class-weight ratio to at most `R` |
| `--aux_mode` | `nearest` | `upsample` upsamples multi-class `l3` to full resolution; binary mode rejects it |
| `--dice_mode` | `present` | `all` includes every foreground class in Dice |
| `--aug` | `basic` | `extended` adds 90-degree rotation, scale/crop, and image-only brightness/contrast jitter |
| `--include_negatives FRAC` | `0.0` | Adds deterministic COCO-negative training images for Concrete |
| `--arch` | `lactnet` | Selects `lactnet_hr` for the explicit high-resolution variant |
| `--window_size` | `7` | Teacher-only Swin window size; `8` uses shift 4 |
| `--resume` | `None` | Restores model, optimizer, scheduler, scaler, epoch, and RNG state |

---

## 8. Evaluation pipeline

`evaluate.py` loads a test split and constructs `SegDataset(..., train=False)`.
The model architecture is selected by `--model teacher|student`.

The checkpoint and dataset must agree on:

- `num_classes`
- ordered `classes`, when both sides provide it

Evaluation uses `torch.inference_mode()`, batch size `--batch_size`, and
`--threshold` for binary sigmoid predictions.

### 8.1 Binary metrics

Binary metric accumulation pools true positive, false positive, false
negative, and true negative counts across the entire test split:

| Metric | Formula |
| --- | --- |
| Accuracy | `(TP+TN)/(TP+TN+FP+FN)` |
| Precision | `TP/(TP+FP)` |
| Recall | `TP/(TP+FN)` |
| F1 | `2*precision*recall/(precision+recall)` |
| IoU | `TP/(TP+FP+FN)` |

It additionally keeps per-image Dice and per-image IoU sums:

| Metric | Meaning |
| --- | --- |
| `dice` | Mean of per-image binary Dice scores |
| `iou_img` | Mean of per-image binary IoU scores |

The pooled F1 and mean per-image Dice are intentionally not equal.

### 8.2 Multi-class metrics

Multi-class evaluation:

1. Argmax logits to class ID.
2. Flatten valid targets; target ID `255` is excluded.
3. Accumulate a `(C,C)` row=true / column=predicted confusion matrix.
4. Calculate per-class IoU, precision, recall, and F1.
5. Calculate foreground mean IoU.
6. Calculate mean IoU with background.
7. Calculate accuracy.

Absent classes receive zero rather than being treated as perfect predictions.
For a class with no ground-truth pixels:

- `iou`, `precision`, `recall`, and `f1` are `NaN` in code.
- JSON reports emit `"n/a"`; CSV reports emit `n/a`.
- The class is excluded from foreground mean IoU and foreground mean F1.
- `n_classes_in_mean` reports the number of foreground GT-present classes.
- If a missing-GT class is predicted, the report prints a
  `predicted but absent: <class>, <pixels>` warning.

Validation selects `best.pth` using foreground macro-F1 over GT-present
foreground classes. It does not use accuracy or a background-inclusive average.

The evaluator prints the common metrics and writes:

- Optional JSON report via `--output`.
- `<dataset>_confusion_matrix.csv` for multi-class runs.
- `<dataset>_per_class.csv` for multi-class runs.

### 8.3 Visualizations

The evaluator can select test samples by:

- `--vis_index` (one or more zero-based indices)
- `--vis_count N`
- `--vis_all`

Binary visualizations create a three-panel image:

```text
Input | ground truth in green | prediction in red
```

Multi-class visualizations add a class-color legend and use separate colors
for every foreground class.

`--vis_sheet` combines all selected canvases into `contact_sheet.png`.

With `--eval_original_res`, evaluation additionally upsampled logits
bilinearly to each original image size and compares against the original mask.
It does not resize the original mask. COCO masks are rasterized at original
resolution using the repository's supersampling and coverage implementation.
Separate `_origres` JSON and CSV files are written.

---

## 9. Model complexity

Complexity values measured from the current source with:

```powershell
python model_complexity.py --model all --device cpu --batch-size 1 --warmup 0 --iterations 1
```

at a 256x256 input with `num_classes=1`:

| Model | Parameters | FLOPs | CPU FPS |
| --- | ---: | ---: | ---: |
| Teacher | 24.673 M | 18.449 G | 13.35 |
| Student | 1.450 M | 0.935 G | 85.03 |

Teacher parameter breakdown:

| Component | Parameters | Share |
| --- | ---: | ---: |
| Convolution encoder | 5.077 M | 20.6% |
| Swin encoder and position embeddings | 9.356 M | 37.9% |
| AFFM fusion x4 | 0.761 M | 3.1% |
| DUC decoder x3 | 9.480 M | 38.4% |
| LAM x2 | 0.000194 M | <0.01% |
| **Total** | **24.673 M** | **100%** |

Student parameter breakdown:

| Component | Parameters | Share |
| --- | ---: | ---: |
| DWSep encoder | 0.181 M | 12.5% |
| StuDUC decoder x3 | 1.269 M | 87.5% |
| LAM x2 | 0.000194 M | 0.013% |
| **Total** | **1.450 M** | **100%** |

The FLOP counter hooks all `Conv2d`, linear layers, and `WindowAttention`
matrix products. It excludes normalization, activation, pixel shuffle,
interpolation, and elementwise operations. The printed FLOPs are therefore
estimated compute, not a complete end-to-end wall-clock cost.

FPS is host/device dependent and depends on batch size, warmup, precision,
threading, and CUDA backend.

Using `--num_classes 6 --per-dataset` also reports current counts for all YAML
datasets. Current CPU estimates:

| Variant | Num classes | Teacher params | Teacher FLOPs | Student params | Student FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lactnet`, window 7 | 1 | 24.673 M | 18.449 G | 1.450 M | 0.935 G |
| `lactnet_hr`, window 7 | 1 | 24.787 M | 20.329 G | 1.469 M | 1.266 G |
| `lactnet`, window 8 | 6 | 24.676 M | 17.583 G | 1.451 M | 0.939 G |

`lactnet_hr` is a separate checkpoint architecture. It adds a fourth decoder
stage at 128x128 and a third LAM; existing `lactnet` parameter shapes are
unchanged.

### Historical-checkpoint caveat

The source student is much smaller than the saved historical student
checkpoints. Legacy `runs/*/student*/*.pth` artifacts contain about 14.70 M
values and are from a different, broader student implementation. The current
`load_compatible_checkpoint()` mechanism skips shape/key mismatches, so loading
one into the current student will not automatically yield a valid historical
student inference and may silently reuse only compatible weights.

For reproducible current results, train a new student with the source in this
working tree or rebuild/checkpoint the intended historical architecture under
an explicit versioned model name.

---

## 10. Checkpoint compatibility

Checkpoint dictionaries are accepted by:

```text
checkpoint["model"]
```

or, for legacy bare state dicts, the dict itself.

For a load:

- Only keys present in both source and destination are considered.
- Tensor shapes must match.
- `load_state_dict(..., strict=False)` is used after filtering.
- Skipped keys and missing destination keys are reported.

The repository does not perform automatic architecture conversion or automatic
interpolation of position embeddings. A teacher checkpoint must not be loaded
into the student unless the common keys are semantically valid.

---

## 11. End-to-end execution flows

### Teacher training

```text
datasets.yaml
  → get_pairs(train/test/val)
  → ensure_prepared(Concrete)
  → SegDataset
  → DataLoader
  → TeacherLACTNet
  → supervised loss
  → auxiliary LAM3 loss
  → AdamW + cosine schedule
  → validate
  → last.pth / best.pth
```

### Student training

```text
datasets.yaml
  → student DataLoader
  → StudentLACTNet
  → supervised loss
  → auxiliary LAM3 loss
  → AdamW
  → validate
  → last.pth / best.pth
```

### Distillation

```text
StudentLACTNet trainable
  + teacher checkpoint → TeacherLACTNet frozen
  + same input
  → student logits / teacher logits
  → supervised loss
  + KD loss
  → student update only
```

### Evaluation

```text
checkpoint metadata
  → validate num_classes/classes
  → teacher or student model
  → test DataLoader
  → logits
  → sigmoid/threshold or argmax
  → pooled/per-class metrics
  → optional JSON/CSV
  → optional visualizations
```

---

## 12. Limitations and extension constraints

1. **Model fixed at 256x256 for Swin.** The patch grid and learned position
   table are configured for 256x256; changing input size can affect position
   layout and window/padding behavior.
2. **Historical student mismatch.** The current student has 1.450 M parameters
   and is not shape-compatible as a whole with old 14.70 M student checkpoints.
3. **Deformable convolution is unused.** `DeformableConv2d` exists only in
   `modules/deform_conv_block.py` and is disconnected from both current
   forward paths.
4. **Class configuration must agree everywhere.** Dataset classes, LAM heads,
   losses, checkpoint metadata, metrics, and visualizations all depend on
   `num_classes`; mismatches are blocked by validation or shape-compatible
   loading.
5. **Binary and multi-class losses differ.** Binary loss choices are rejected
   for multi-class datasets, and `ce_dice` is rejected for legacy datasets.
6. **KD temperature must be positive.** The CLI rejects non-positive
   temperatures and negative KD weights.
7. **Distillation requires an explicit teacher.** No teacher is inferred from
   `--mode distill`; `--teacher_checkpoint` is mandatory and validated.
8. **DataLoader worker and dropout assumptions are fixed.** Training uses eight
   workers and validation uses four; `drop_last=True` is enabled for training.
9. **Seed does not guarantee cross-platform determinism.** It seeds NumPy,
   Python, and PyTorch but does not enable all CUDA deterministic-algorithm
   settings.
10. **No checkpoint training-config parser exists.** Epoch metadata and model
    metadata are saved, but KD hyperparameters, exact command line, seed, and
    historical loss settings are not.
11. **Per-class Dice behavior differs in multi-class mode.** It averages across
    present foreground classes and includes a batch effect; it is not identical
    to pooled binary F1.
12. **FLOPs are incomplete.** Elementwise operations, softmax, sigmoid,
    normalization, interpolation, pixel shuffle internals, and deformable
    sampling are omitted or approximated.
13. **The direct prepare tool does not enforce the YAML source root.**
    `python -m data.prepare --src` is a direct export conversion tool; regular
    dataset access is controlled by `datasets.yaml` and `get_pairs()`.
