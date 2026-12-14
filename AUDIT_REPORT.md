# Phase A Audit and Phase B Changelog

## Phase A audit table

| Check | Status | Evidence and reproduction |
| --- | --- | --- |
| A1 Absent-class handling | **NOT AN ISSUE / fixed in B1** | `EvalMetrics.compute()` previously included every foreground channel in the mean at `modules/metrics.py:102-105`; now absent GT classes are NaN and excluded by presence in the confusion matrix. Reproduction: 4-class target containing only class 1 reported `n_classes_in_mean=1`, class 1 mean=1.0, absent classes NaN. `train.py` now uses foreground macro-F1 for `best.pth`. |
| A2 Auto class weights | **CONFIRMED** | Formula: `weights = (1/freq)/mean(1/freq)`, with slot 0 background, `train.py:242-252`. Training split ratios: DeepCrack 32.767 ratio; Crack500 14.788; Concrete 1341.971. Concrete weights `[0.003669,0.226620,4.924249,0.240485,0.017402,0.587573]`. |
| A3 256 evaluation | **CONFIRMED / addressed** | `evaluate.py:254-265` resizes/loads test data through `SegDataset(..., train=False)`, which forces 256 masks at `dataset.py:54-55`. Original test sizes: DeepCrack 190x (384,544) and 47x (544,384); Crack500 1105x (360,640) and 19x (640,360); Concrete 126x (1280,1280). |
| A4 Auxiliary l3 target | **CONFIRMED** | Multi-class nearest target is built at `train.py:292-298`; binary target is built at `train.py:283-288`. One-batch 256 samples: DeepCrack containing 70 vs 23 downsampled cells; Crack500 111 vs 62; Concrete first sample had class 3 containing 191 vs 151 and classes 1/2/4/5 absent. |
| A5 KD direction | **CONFIRMED** | Binary uses `F.kl_div(student_log_probs, teacher_probs)` at `train.py:28-33`: KL(student, teacher). Multi-class uses `F.kl_div(student_probs.log(), teacher_probs)` at `train.py:45-49`: KL(student, teacher). Both student==teacher losses measured 0.0. One small-batch example measured ratio KD/supervised 0.0903 binary and 0.0918 multi-class with T=2, kd_w=1. |
| A6 Concrete negatives | **CONFIRMED** | `prepare.skip_negatives=true` and `prepare_split` skips at `data/prepare.py:176-177`. Kept/dropped: train 2465/103, val 246/5, test 126/1. |
| A7 Decoder resolution | **CONFIRMED** | `d3→LAM2` at 64x64 then bilinear interpolation at `teacher_lactnet.py:76-80` and `student_lactnet.py:40-44`. `c1`/RGB are not used by the decoder: teacher uses c2/c3/c4/c5 and s1/s2/s3/s4 fusion, while student uses c2/c3/c4/c5. |
| A8 Swin padding | **CONFIRMED** | Default window=7, grid stages 64/32/16/8: padded sizes 70/35/21/8; padded-token fractions 490/4096, 175/1024, 98/256, 0. Shift-region masking is separate and occurs at `modules/swin_transformer.py:108-130`; spatial padding at `136-139` is not attention-key masking. |
| A9 Training hygiene | **CONFIRMED** | `scaler.unscale_(opt)` precedes `clip_grad_norm_` at `train.py:320-321`; teacher is `eval()` and uses `torch.no_grad()` at `train.py:239-240,305-306`. Last checkpoint now stores scheduler, scaler, RNG and epoch state. |
| A10 Label rasterization | **CONFIRMED / fixed** | Previous label rasterization was direct 256x256 overlap painting at `data/prepare.py:94-114`; binary used 4x BOX plus 25% threshold at `51-90`. 50-sample disagreement before fix: 10,792 XOR pixels, 611,578 vs 622,360 foreground pixels. Reprepared labels now agree exactly: 0 XOR pixels. |
| A11 Dice absent handling | **CONFIRMED** | `modules/total_loss.py:149-164` calculates Dice only over GT-present foreground classes in `present` mode. False positives of an absent class remain absent from Dice's class mean and are not directly penalized; `dice_mode=all` is now available. |
| A12 Documentation mismatches | **CONFIRMED / fixed** | `auxiliary_loss` was always zero/dead and is now documented deprecated. Dataset root uses `images/valid` but generated masks use `masks/val`/labels `val`; class inference is metadata first, then `lam2.proj.weight`, then bare legacy default 1. Architecture typos and loss descriptions were reconciled. |

## Phase B changes

| File | Tag | Change |
| --- | --- | --- |
| `modules/metrics.py` | `[bug fix]` | Per-class absent-GT values are NaN and foreground means exclude absent GT classes. |
| `train.py` | `[bug fix]` | Validation and `best.pth` use foreground macro-F1; startup warns for absent validation classes. |
| `train.py` | `[reporting]` | Always prints named class weights and ratio warnings. |
| `train.py` | `[option]` | Added `--class_weights auto_log`, `--class_weight_max_ratio`, `--aux_mode`, `--dice_mode`, `--aug`, `--include_negatives`, `--arch`, `--window_size`, and `--resume`. |
| `modules/total_loss.py` | `[option]` | Added `dice_mode=present|all`. |
| `evaluate.py` | `[option]` | Added original-resolution evaluation and negative-test reporting. |
| `evaluate.py` | `[reporting]` | NaN JSON values become `"n/a"` and CSV values become `n/a`. |
| `data/prepare.py` | `[bug fix]` | Label maps now use per-class 4x supersampling and 25% coverage; cache signature includes coverage/rasterizer version. |
| `dataset.py` | `[option]` | Added basic/extended augmentation and None-mask negative training support. |
| `student_lactnet.py` | `[option]` | Added `lactnet_hr` fourth decoder stage and third LAM. |
| `teacher_lactnet.py` | `[option]` | Added `lactnet_hr` and configurable teacher Swin window size. |
| `modules/swin_transformer.py` | `[option]` | Parameterized window size and shifted-window size. |
| `arch_registry.py` | `[option]` | Recognizes `lactnet_hr` and checkpoint metadata. |
| `model_complexity.py` | `[reporting]` | Supports `--num_classes`, `--per-dataset`, `--arch`, and `--window_size`. |
| `ARCHITECTURE.md` | `[docs]` | Reconciled metrics, losses, KD, checkpoint, rasterization, variants, windows, and flags. |
| `tests/test_multiclass.py`, `tests/test_audit_fixes.py` | `[bug fix]` | Added absent-class, KD, weight, window/HR, gradient-flow, and resume-schema tests. |

## Test output

```text
13 passed in 4.37s
```

## Ablation commands

These commands use Concrete and are not executed as real training runs.

```powershell
# aux loss mode
python train.py --dataset Concrete --mode standard --arch lactnet --aux_mode nearest --epochs 3 --bs 8 --seed 0
python train.py --dataset Concrete --mode standard --arch lactnet --aux_mode upsample --epochs 3 --bs 8 --seed 0

# class weights
python train.py --dataset Concrete --mode standard --class_weights auto --epochs 3 --bs 8 --seed 0
python train.py --dataset Concrete --mode standard --class_weights auto_log --epochs 3 --bs 8 --seed 0
python train.py --dataset Concrete --mode standard --class_weights auto_log --class_weight_max_ratio 10 --epochs 3 --bs 8 --seed 0

# negative training
python train.py --dataset Concrete --mode standard --include_negatives 0.0 --epochs 3 --bs 8 --seed 0
python train.py --dataset Concrete --mode standard --include_negatives 0.3 --epochs 3 --bs 8 --seed 0

# augmentation
python train.py --dataset Concrete --mode standard --aug basic --epochs 3 --bs 8 --seed 0
python train.py --dataset Concrete --mode standard --aug extended --epochs 3 --bs 8 --seed 0

# Dice
python train.py --dataset Concrete --mode standard --dice_mode present --epochs 3 --bs 8 --seed 0
python train.py --dataset Concrete --mode standard --dice_mode all --epochs 3 --bs 8 --seed 0

# high-resolution architecture
python train.py --dataset Concrete --mode student --arch lactnet --epochs 3 --bs 8 --seed 0
python train.py --dataset Concrete --mode student --arch lactnet_hr --epochs 3 --bs 8 --seed 0
python train.py --dataset Concrete --mode standard --arch lactnet --epochs 3 --bs 8 --seed 0
python train.py --dataset Concrete --mode standard --arch lactnet_hr --epochs 3 --bs 8 --seed 0

# Swin window
python train.py --dataset Concrete --mode standard --window_size 7 --epochs 3 --bs 8 --seed 0
python train.py --dataset Concrete --mode standard --window_size 8 --epochs 3 --bs 8 --seed 0

# evaluation
python evaluate.py --dataset Concrete --checkpoint RUN/best.pth --model teacher --threshold 0.5
python evaluate.py --dataset Concrete --checkpoint RUN/best.pth --model teacher --threshold 0.5 --eval_original_res
```

Repeat the three-seed ablations with `--seed 0`, `--seed 1`, and `--seed 2`.

## Could not verify / assumptions

- Full training, resume convergence equivalence, GPU FPS, and real checkpoint-distillation runs were not run.
- The original-resolution binary masks for DeepCrack/Crack500 were checked from repository data layout but not reconstructed as synthetic IoU cases.
- Concrete original-resolution evaluation rasterizes polygons at source size using the 4x coverage implementation.
- Phase C negative-test reporting is implemented at test-image granularity and reports a false-positive pixel rate; full with/without JSON reports are available for baseline and combined runs.
