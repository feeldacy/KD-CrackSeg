import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.registry import get_pairs, get_dataset_config, split_pairs
from dataset import SegDataset
from modules.total_loss import build_loss
from modules.metrics import EvalMetrics
from student_lactnet import LACTNet as StudentLACTNet
from teacher_lactnet import LACTNet as TeacherLACTNet
from arch_registry import load_compatible_checkpoint


def distillation_loss(student_logits, teacher_logits, temperature):
    """Bernoulli KL distillation for binary segmentation logits."""
    student_logits = student_logits.float() / temperature
    teacher_probs = torch.sigmoid(teacher_logits.float() / temperature)
    teacher_probs = teacher_probs.clamp(1e-7, 1.0 - 1e-7)
    student_log_probs = torch.cat(
        [F.logsigmoid(-student_logits), F.logsigmoid(student_logits)], dim=1
    )
    teacher_probs = torch.cat([1.0 - teacher_probs, teacher_probs], dim=1)
    return (
        F.kl_div(student_log_probs, teacher_probs, reduction="none")
        .sum(dim=1)
        .mean()
        * temperature**2
    )


def multiclass_distillation_loss(student_logits, teacher_logits, temperature,
                                num_classes):
    if num_classes != student_logits.shape[1] or num_classes != teacher_logits.shape[1]:
        raise ValueError("Teacher and student num_classes differ")
    student_probs = torch.softmax(student_logits.float() / temperature, dim=1)
    teacher_probs = torch.softmax(teacher_logits.float() / temperature, dim=1)
    loss = F.kl_div(
        student_probs.clamp_min(1e-7).log(),
        teacher_probs,
        reduction="none",
    ).sum(dim=1).mean() * temperature**2
    return loss


def load_compatible_init(model, checkpoint_path, num_classes):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    compatible = {}
    skipped = []
    model_state = model.state_dict()
    for key, value in state.items():
        if key in model_state and model_state[key].shape == value.shape:
            compatible[key] = value
        else:
            skipped.append(key)
    missing = model.load_state_dict(compatible, strict=False)
    print(f"[init_from] skipped mismatched/missing keys: {skipped}")
    if missing.missing_keys:
        print(f"[init_from] missing keys: {missing.missing_keys}")


@torch.no_grad()
def evaluate(model, loader, device, progress_desc="Validation",
             num_classes=1, class_names=None):
    model.eval()
    metrics = EvalMetrics(num_classes=num_classes, class_names=class_names)
    for img, mask in tqdm(loader, desc=progress_desc, leave=False):
        img, mask = img.to(device), mask.to(device)
        metrics.update(model(img)["logits"], mask)
    result = metrics.compute()
    if num_classes == 1:
        return result

    per_class = result["per_class"]
    present = [
        values for name, values in per_class.items()
        if name != "background" and not np.isnan(values["f1"])
    ]
    for warning in result["predicted_absent"]:
        tqdm.write(
            f"[validation warning] predicted but absent: {warning['class']} "
            f"({warning['pixels']} pixels)"
        )
    return {
        "iou": result["miou_foreground"],
        "f1": result["mf1_foreground"],
        "precision": float(np.mean([values["precision"] for values in present])) if present else 0.0,
        "recall": float(np.mean([values["recall"] for values in present])) if present else 0.0,
        "miou_foreground": result["miou_foreground"],
        "miou_with_background": result["miou_with_background"],
        "per_class": result["per_class"],
        "confusion_matrix": result["confusion_matrix"],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train LACTNet, its student, or the student with teacher distillation.",
        epilog=(
            "Examples: --mode standard; --mode student; "
            "--mode distill --teacher_checkpoint runs/teacher/best.pth"
        ),
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data_root", default=None)
    parser.add_argument(
        "--mode",
        choices=["standard", "distill", "student"],
        default="standard",
        help="standard trains the teacher; student trains LACTNet-S without a teacher; "
        "distill trains LACTNet-S using a frozen teacher",
    )
    parser.add_argument(
        "--teacher_checkpoint",
        type=Path,
        default=None,
        help="Required for --mode distill; accepts best.pth or last.pth",
    )
    parser.add_argument(
        "--kd_w",
        type=float,
        default=1.0,
        help="Weight of teacher-student distillation loss",
    )
    parser.add_argument(
        "--kd_temperature",
        type=float,
        default=2.0,
        help="Temperature for teacher-student distillation",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default="runs/exp1")
    parser.add_argument("--loss", dest="loss", default="dice_bce",
                        choices=["dice_bce", "dice_focal", "tversky_focal", "ce_dice"])
    parser.add_argument("--class_weights", default=None,
                        help="Comma-separated class weights, 'auto', or 'auto_log'")
    parser.add_argument("--class_weight_max_ratio", type=float, default=None,
                        help="Clip class weights so max/min <= R")
    parser.add_argument("--init_from", type=Path, default=None,
                        help="Load compatible weights, skipping mismatched LAM heads")
    parser.add_argument("--aux_w", type=float, default=0.5)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None,
                        help="Resume model, optimizer, scheduler, scaler, epoch and RNG from last.pth")
    parser.add_argument("--aux_mode", choices=["nearest", "upsample"], default="nearest")
    parser.add_argument("--dice_mode", choices=["present", "all"], default="present")
    parser.add_argument("--aug", choices=["basic", "extended"], default="basic")
    parser.add_argument("--window_size", choices=[7, 8], type=int, default=7,
                        help="Teacher Swin window size")
    parser.add_argument("--arch", choices=["lactnet", "lactnet_hr"], default="lactnet")
    parser.add_argument("--include_negatives", type=float, default=0.0,
                        help="Fraction of positive train count of COCO negatives to include")
    args = parser.parse_args()

    if args.mode == "distill" and args.teacher_checkpoint is None:
        parser.error("--teacher_checkpoint is required when --mode distill")
    if args.teacher_checkpoint is not None and not args.teacher_checkpoint.is_file():
        parser.error(f"Teacher checkpoint does not exist: {args.teacher_checkpoint}")
    if args.kd_temperature <= 0:
        parser.error("--kd_temperature must be greater than 0")
    if args.kd_w < 0:
        parser.error("--kd_w cannot be negative")
    if not 0.0 <= args.include_negatives <= 1.0:
        parser.error("--include_negatives must be between 0 and 1")

    os.makedirs(args.out, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset_cfg = get_dataset_config(args.dataset)
    classes = dataset_cfg.get("classes")
    num_classes = 1 if classes is None else len(classes) + 1
    if num_classes > 1 and args.loss in ("dice_bce", "dice_focal", "tversky_focal"):
        parser.error(f"--loss {args.loss} is binary-only; use --loss ce_dice")
    if num_classes == 1 and args.loss == "ce_dice":
        parser.error("--loss ce_dice requires dataset.yaml classes")
    if args.aux_mode == "upsample" and num_classes == 1:
        parser.error("--aux_mode upsample is not supported for binary mode; use nearest")
    print(
        f"Dataset: {args.dataset} | mode: "
        f"{'multi-class' if classes else 'binary-legacy'}"
        f" | num_classes={num_classes}"
        f" | classes={[name for name in (classes or [])]}"
        f" | loss={args.loss}"
    )

    train_pairs, thr = get_pairs(args.dataset, "train", data_root=args.data_root)
    if args.include_negatives > 0 and dataset_cfg.get("prepare"):
        root_cfg = Path(dataset_cfg["root"])
        base = root_cfg if root_cfg.is_absolute() else Path(args.data_root or os.environ.get("DATA_ROOT")) / root_cfg
        img_dir = base / dataset_cfg["img_dir"]["train"]
        annotation_path = img_dir / dataset_cfg["prepare"].get(
            "annotation", "_annotations.coco.json"
        )
        if annotation_path.is_file():
            data = json.loads(annotation_path.read_text(encoding="utf-8"))
            annotated = {ann["image_id"] for ann in data.get("annotations", [])}
            negatives = [
                (img_dir / record["file_name"], None)
                for record in data.get("images", [])
                if record["id"] not in annotated
            ]
            count = int(len(train_pairs) * args.include_negatives)
            rng = random.Random(args.seed)
            selected = rng.sample(negatives, min(count, len(negatives)))
            train_pairs = train_pairs + selected
            print(f"[include_negatives] added {len(selected)} of {len(negatives)} negatives")
    try:
        val_pairs, _ = get_pairs(args.dataset, "val", data_root=args.data_root)
        print("Using the dataset's own val split")
    except KeyError:
        train_pairs, val_pairs = split_pairs(train_pairs, args.val_ratio, args.seed)
        print(f"No val split, held out {len(val_pairs)} of train for validation")

    with open(f"{args.out}/val_files.txt", "w") as f:
        f.write("\n".join(str(pair[0].name) for pair in val_pairs))

    train_set = SegDataset(
        train_pairs, thr, 256, train=True, classes=classes,
        mask_value_map=dataset_cfg.get("mask_value_map"), aug=args.aug,
    )
    val_set = SegDataset(
        val_pairs, thr, 256, train=False, classes=classes,
        mask_value_map=dataset_cfg.get("mask_value_map"),
    )
    if num_classes > 1:
        present_ids = set()
        for _, mask in val_set:
            present_ids.update(mask.unique().tolist())
        absent = [
            name for cls_id, name in enumerate(classes, start=1)
            if cls_id not in present_ids
        ]
        if absent:
            print("[validation warning] validation split lacks classes:",
                  ", ".join(absent))

    train_loader = DataLoader(
        train_set,
        batch_size=args.bs,
        shuffle=True,
        num_workers=8,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.bs,
        shuffle=False,
        num_workers=4,
    )

    # Evaluate the held-out test split once training is complete:
    # python evaluate.py --dataset DATASET --checkpoint runs/exp1/best.pth

    model_cls = TeacherLACTNet if args.mode == "standard" else StudentLACTNet
    if args.mode == "standard":
        model = model_cls(
            num_classes=num_classes,
            window_size=args.window_size,
            arch_variant=args.arch,
        ).to(device)
    else:
        model = model_cls(
            num_classes=num_classes,
            arch_variant=args.arch,
        ).to(device)
    if args.init_from is not None:
        load_compatible_init(model, args.init_from, num_classes)
    teacher = None
    if args.mode == "distill":
        teacher = TeacherLACTNet(
            num_classes=num_classes,
            window_size=args.window_size,
            arch_variant=args.arch,
        ).to(device)
        checkpoint = torch.load(
            args.teacher_checkpoint, map_location=device, weights_only=True
        )
        ckpt_num = checkpoint.get("num_classes", 1) if isinstance(checkpoint, dict) else 1
        ckpt_classes = checkpoint.get("classes") if isinstance(checkpoint, dict) else None
        if ckpt_num != num_classes or (ckpt_classes or None) != (classes or None):
            raise ValueError(
                f"Teacher/student class mismatch: teacher num_classes={ckpt_num}, "
                f"classes={ckpt_classes}; student num_classes={num_classes}, classes={classes}"
            )
        teacher_state = (
            checkpoint["model"]
            if isinstance(checkpoint, dict) and "model" in checkpoint
            else checkpoint
        )
        load_compatible_checkpoint(teacher, checkpoint)
        teacher.eval()

    class_weights = None
    if num_classes > 1:
        if args.class_weights == "auto":
            counts = np.zeros(num_classes, dtype=np.float64)
            for _, mask in train_set:
                for cls_id in range(num_classes):
                    counts[cls_id] += (mask == cls_id).sum().item()
            freq = counts / max(counts.sum(), 1)
            class_weights = (1.0 / np.maximum(freq, 1e-8)).tolist()
            class_weights = (np.asarray(class_weights) / np.mean(class_weights)).tolist()
        elif args.class_weights == "auto_log":
            counts = np.zeros(num_classes, dtype=np.float64)
            for _, mask in train_set:
                for cls_id in range(num_classes):
                    counts[cls_id] += (mask == cls_id).sum().item()
            freq = counts / max(counts.sum(), 1)
            class_weights = (1.0 / np.log(1.02 + freq)).tolist()
            class_weights = (np.asarray(class_weights) / np.mean(class_weights)).tolist()
        elif args.class_weights:
            class_weights = [float(v) for v in args.class_weights.split(",")]
            if len(class_weights) != num_classes:
                parser.error("--class_weights must contain num_classes values")
    if class_weights is not None and args.class_weight_max_ratio is not None:
        if args.class_weight_max_ratio <= 0:
            parser.error("--class_weight_max_ratio must be positive")
        weights = np.asarray(class_weights, dtype=np.float64)
        low = weights.min()
        weights = np.minimum(weights, low * args.class_weight_max_ratio)
        class_weights = weights.tolist()
    if class_weights is not None:
        ratio = float(np.max(class_weights) / max(np.min(class_weights), 1e-12))
        names = ["background"] + (classes or [])
        print("class weights:",
              ", ".join(f"{name}={weight:.8f}" for name, weight in zip(names, class_weights)))
        if ratio > 20:
            print(f"[warning] class weight max/min ratio {ratio:.3f} exceeds 20")
    if num_classes > 1:
        segmentation_criterion = build_loss(
            args.loss, class_weights=class_weights, dice_mode=args.dice_mode
        )
    else:
        segmentation_criterion = build_loss(args.loss, class_weights=class_weights)
    segmentation_criterion = segmentation_criterion.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(
        enabled=(device == "cuda"),
        init_scale=8192.0,
    )

    epoch_start = 0
    if args.resume is not None:
        if not args.resume.is_file():
            parser.error(f"Resume checkpoint does not exist: {args.resume}")
        resume = torch.load(args.resume, map_location=device, weights_only=False)
        resume_state = resume["model"] if isinstance(resume, dict) and "model" in resume else resume
        compatible = {
            key: value for key, value in resume_state.items()
            if key in model.state_dict() and model.state_dict()[key].shape == value.shape
        }
        model.load_state_dict(compatible, strict=False)
        if isinstance(resume, dict) and "opt" in resume:
            opt.load_state_dict(resume["opt"])
        if isinstance(resume, dict) and "scheduler" in resume:
            sched.load_state_dict(resume["scheduler"])
        if isinstance(resume, dict) and "scaler" in resume:
            scaler.load_state_dict(resume["scaler"])
        if isinstance(resume, dict) and "rng" in resume:
            rng = resume["rng"]
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"].cpu())
            if device == "cuda" and rng["cuda"] is not None:
                torch.cuda.set_rng_state_all(rng["cuda"])
        if isinstance(resume, dict) and "epoch" in resume:
            epoch_start = int(resume["epoch"]) + 1
        print(f"[resume] continuing at epoch {epoch_start + 1}")

    best_f1 = float("-inf")
    for epoch in range(epoch_start, args.epochs):
        model.train()
        running = 0.0
        running_kd = 0.0
        running_supervised = 0.0
        optimizer_steps = 0
        train_progress = tqdm(
            train_loader,
            desc=f"Train {epoch + 1}/{args.epochs}",
            leave=False,
        )
        for batch_index, (img, mask) in enumerate(train_progress, start=1):
            img, mask = img.to(device), mask.to(device)

            with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                out = model(img, gts=[mask])
                auxiliary_loss = torch.zeros((), device=device)
                if num_classes == 1:
                    target_l3 = F.interpolate(
                        mask.float(), size=out["l3"].shape[-2:], mode="nearest"
                    )
                    auxiliary_loss = F.binary_cross_entropy_with_logits(
                        out["l3"].squeeze(1), target_l3.squeeze(1)
                    )
                else:
                    if args.aux_mode == "nearest":
                        target_l3 = F.interpolate(
                            mask.float().unsqueeze(1),
                            size=out["l3"].shape[-2:],
                            mode="nearest",
                        ).squeeze(1).long()
                    else:
                        target_l3 = mask.long()
                        aux_logits = F.interpolate(
                            out["l3"], size=target_l3.shape[-2:],
                            mode="bilinear", align_corners=False,
                        )
                        auxiliary_loss = F.cross_entropy(
                            aux_logits, target_l3, ignore_index=255
                        )
                    if args.aux_mode == "nearest":
                        auxiliary_loss = F.cross_entropy(
                            out["l3"], target_l3, ignore_index=255
                        )
                supervised_loss = (
                    segmentation_criterion(out["logits"], mask)
                    + args.aux_w * auxiliary_loss
                )
                kd_loss = torch.zeros((), device=device)
                if teacher is not None:
                    with torch.no_grad():
                        teacher_out = teacher(img)
                    if num_classes == 1:
                        kd_loss = distillation_loss(
                            out["logits"], teacher_out["logits"], args.kd_temperature
                        )
                    else:
                        kd_loss = multiclass_distillation_loss(
                            out["logits"], teacher_out["logits"],
                            args.kd_temperature, num_classes
                        )
                loss = supervised_loss + args.kd_w * kd_loss

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                optimizer_steps += 1
            running += loss.item()
            running_kd += kd_loss.item()
            running_supervised += supervised_loss.item()
            postfix = {"loss": f"{running / batch_index:.4f}"}
            if teacher is not None:
                avg_kd_weighted = args.kd_w * running_kd / batch_index
                avg_supervised = running_supervised / batch_index
                postfix["kd"] = f"{avg_kd_weighted:.4f}"
                postfix["sup"] = f"{avg_supervised:.4f}"
            train_progress.set_postfix(postfix)

        if optimizer_steps:
            sched.step()
        metrics = evaluate(
            model,
            val_loader,
            device,
            progress_desc=f"Validation {epoch + 1}/{args.epochs}",
            num_classes=num_classes,
            class_names=classes,
        )
        log = (
            f"epoch {epoch + 1}/{args.epochs} loss {running / len(train_loader):.4f} "
            f"updates {optimizer_steps}/{len(train_loader)}"
        )
        if teacher is not None:
            log += (
                f" KD*W {args.kd_w * running_kd / len(train_loader):.4f}"
                f" supervised {running_supervised / len(train_loader):.4f}"
            )
        log += (
            f" | "
            f"val IoU {metrics['iou']:.4f} F1 {metrics['f1']:.4f} "
            f"P {metrics['precision']:.4f} R {metrics['recall']:.4f}"
        )
        tqdm.write(log)

        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
                "epoch": epoch,
                "model_type": "teacher" if args.mode == "standard" else "student",
                "mode": args.mode,
                "arch": args.arch,
                "window_size": args.window_size if args.mode == "standard" else 7,
                "num_classes": num_classes,
                "classes": classes,
            },
            f"{args.out}/last.pth",
        )
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "model_type": "teacher" if args.mode == "standard" else "student",
                    "mode": args.mode,
                    "arch": args.arch,
                    "window_size": args.window_size if args.mode == "standard" else 7,
                    "num_classes": num_classes,
                    "classes": classes,
                },
                f"{args.out}/best.pth",
            )
            print(f"  saved best.pth (val F1 {best_f1:.4f})")


if __name__ == "__main__":
    main()
