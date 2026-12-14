import argparse
import json
import math
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from data.registry import get_pairs, get_dataset_config
from dataset import SegDataset
from modules.metrics import EvalMetrics
from student_lactnet import LACTNet as StudentLACTNet
from teacher_lactnet import LACTNet as TeacherLACTNet
from arch_registry import load_compatible_checkpoint, checkpoint_metadata


def save_visualization(image_path, target, prediction, output_path, title=None):
    """Save the resized input alongside ground-truth and predicted overlays.

    Returns the canvas so it can be reused for a contact sheet.
    """
    size = target.shape
    image = Image.open(image_path).convert("RGB").resize(
        (size[1], size[0]), Image.Resampling.BILINEAR
    )
    base = np.asarray(image).copy()
    target_mask = target.astype(bool)
    prediction_mask = prediction.astype(bool)

    target_overlay = base.copy()
    target_overlay[target_mask] = (0, 255, 0)
    prediction_overlay = base.copy()
    prediction_overlay[prediction_mask] = (255, 0, 0)

    panels = [
        image,
        Image.fromarray((base * 0.5 + target_overlay * 0.5).astype(np.uint8)),
        Image.fromarray((base * 0.5 + prediction_overlay * 0.5).astype(np.uint8)),
    ]
    panel_width, panel_height = image.size
    labels = ("Input", "Ground truth (green)", "Prediction (red)")
    header = 44 if title else 24
    canvas = Image.new("RGB", (panel_width * len(panels), panel_height + header), "white")
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((4, 4), title, fill="black")
    for index, (panel, label) in enumerate(zip(panels, labels)):
        x = index * panel_width
        draw.text((x + 4, header - 20), label, fill="black")
        canvas.paste(panel, (x, header))
    canvas.save(output_path)
    return canvas


def save_contact_sheet(canvases, output_path, columns=4):
    """Tile several visualizations into a single image.

    Every canvas already carries its own title strip, so the sheet keeps the
    file name of each sample visible.
    """
    if not canvases:
        return
    width, height = canvases[0].size
    rows = math.ceil(len(canvases) / columns)
    sheet = Image.new("RGB", (width * columns, height * rows), "white")
    for index, canvas in enumerate(canvases):
        sheet.paste(canvas, ((index % columns) * width, (index // columns) * height))
    sheet.save(output_path)
    return sheet


def rasterize_original_coco_mask(image_path, dataset_cfg):
    prepare = dataset_cfg.get("prepare")
    if not prepare or prepare.get("kind") != "coco_segmentation":
        return None
    from data.prepare import load_annotations, rasterise_labels

    annotation_path = image_path.parent / prepare.get("annotation", "_annotations.coco.json")
    if not annotation_path.is_file():
        return None
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    image_id = None
    image_record = None
    for record in data.get("images", []):
        if record["file_name"] == image_path.name:
            image_id = record["id"]
            image_record = record
            break
    if image_record is None:
        return None
    annotations = [
        ann for ann in data.get("annotations", [])
        if ann["image_id"] == image_id
    ]
    h, w = int(image_record["height"]), int(image_record["width"])
    size = h if h == w else max(h, w)
    mask = rasterise_labels(
        annotations, w, h, size,
        prepare.get("supersample", 4),
        dataset_cfg.get("category_map", {}),
        dataset_cfg.get("classes", []),
        coverage_threshold=prepare.get("coverage_threshold", 25.0),
    )
    if (h, w) != (size, size):
        mask = mask.resize((w, h), Image.Resampling.NEAREST)
    return np.asarray(mask, dtype=np.int64)


def save_multiclass_visualization(image_path, target, prediction, output_path,
                                  class_names, title=None):
    image = Image.open(image_path).convert("RGB").resize(
        (target.shape[1], target.shape[0]), Image.Resampling.BILINEAR
    )
    base = np.asarray(image).copy()
    palette = [(0, 255, 0), (255, 0, 0), (0, 0, 255),
               (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    def overlay(mask):
        result = base.copy()
        for cls_id in range(1, len(class_names) + 1):
            color = palette[(cls_id - 1) % len(palette)]
            result[mask == cls_id] = color
        return (base * 0.5 + result * 0.5).astype(np.uint8)
    gt_overlay = overlay(target)
    pred_overlay = overlay(prediction)
    panels = [image, Image.fromarray(gt_overlay), Image.fromarray(pred_overlay)]
    panel_width, panel_height = image.size
    header = 44 if title else 24
    legend_height = 24 * len(class_names)
    canvas = Image.new(
        "RGB",
        (panel_width * 3, panel_height + header + legend_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((4, 4), title, fill="black")
    for index, (panel, label) in enumerate(zip(
        panels, ("Input", "Ground truth", "Prediction")
    )):
        x = index * panel_width
        draw.text((x + 4, header - 20), label, fill="black")
        canvas.paste(panel, (x, header))
    y = header + panel_height + 2
    for cls_id, name in enumerate(class_names, start=1):
        color = palette[(cls_id - 1) % len(palette)]
        draw.rectangle((4, y, 20, y + 14), fill=color)
        draw.text((24, y), name, fill="black")
        y += 24
    canvas.save(output_path)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained LACTNet checkpoint on a dataset's test split."
    )
    parser.add_argument("--dataset", required=True, help="Dataset name from datasets.yaml")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to best.pth")
    parser.add_argument(
        "--model",
        choices=["teacher", "student"],
        default="teacher",
        help="Architecture used by the checkpoint",
    )
    parser.add_argument("--data_root", default=None, help="Override DATA_ROOT for relative dataset roots")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save metrics as JSON")
    parser.add_argument(
        "--vis_dir",
        type=Path,
        default=None,
        help="Optional directory for the input/ground-truth/prediction visualizations",
    )
    parser.add_argument(
        "--vis_index",
        type=int,
        nargs="+",
        default=[0],
        help="Zero-based test sample indices to visualize (default: 0). "
             "Accepts several indices, e.g. --vis_index 0 5 12",
    )
    parser.add_argument(
        "--vis_count",
        type=int,
        default=None,
        help="Visualize the first N test samples. Overrides --vis_index",
    )
    parser.add_argument(
        "--vis_all",
        action="store_true",
        help="Visualize every test sample. Overrides --vis_index",
    )
    parser.add_argument(
        "--vis_sheet",
        action="store_true",
        help="Also write a single contact sheet PNG holding every visualization",
    )
    parser.add_argument(
        "--vis_sheet_columns",
        type=int,
        default=4,
        help="Number of columns in the contact sheet (default: 4)",
    )
    parser.add_argument(
        "--eval_original_res",
        action="store_true",
        help="Also evaluate logits upsampled to original image resolution",
    )
    parser.add_argument("--window_size", choices=[7, 8], type=int, default=7)
    parser.add_argument("--arch", choices=["lactnet", "lactnet_hr"], default=None)
    parser.add_argument("--include_negatives_test", action="store_true",
                        help="Include all COCO annotation-negative test images")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch_size must be at least 1")
    if args.num_workers < 0:
        parser.error("--num_workers cannot be negative")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_pairs, mask_threshold = get_pairs(args.dataset, "test", data_root=args.data_root)
    dataset_cfg = get_dataset_config(args.dataset)
    positive_test_count = len(test_pairs)
    if args.include_negatives_test and dataset_cfg.get("prepare"):
        root_cfg = Path(dataset_cfg["root"])
        base = root_cfg if root_cfg.is_absolute() else (
            Path(args.data_root) / root_cfg if args.data_root else root_cfg
        )
        img_dir = base / dataset_cfg["img_dir"]["test"]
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
            test_pairs = test_pairs + negatives
            print(f"[include_negatives_test] added {len(negatives)} negative test images")
    classes = dataset_cfg.get("classes")
    num_classes = 1 if classes is None else len(classes) + 1
    total_samples = len(test_pairs)

    # Decide which test samples get visualized.
    if args.vis_count is not None:
        if args.vis_count < 1:
            parser.error("--vis_count must be at least 1")
        selected = list(range(min(args.vis_count, total_samples)))
    elif args.vis_all:
        selected = list(range(total_samples))
    else:
        selected = list(args.vis_index)
    for index in selected:
        if index < 0 or index >= total_samples:
            parser.error(f"--vis_index must be between 0 and {total_samples - 1}")
    selected = set(selected)

    if args.vis_sheet_columns < 1:
        parser.error("--vis_sheet_columns must be at least 1")
    test_set = SegDataset(
        test_pairs, mask_threshold, img_size=256, train=False,
        classes=classes, mask_value_map=dataset_cfg.get("mask_value_map"),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model_cls = TeacherLACTNet if args.model == "teacher" else StudentLACTNet
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    ckpt_num, ckpt_classes = checkpoint_metadata(checkpoint)
    if ckpt_num == 1 and ckpt_classes is None:
        ckpt_classes = None
    if ckpt_num != num_classes:
        raise ValueError(
            f"Checkpoint num_classes={ckpt_num} does not match dataset num_classes={num_classes}"
        )
    if ckpt_classes is not None and classes is not None and ckpt_classes != classes:
        raise ValueError(
            f"Checkpoint classes {ckpt_classes} do not match dataset classes {classes}"
        )
    checkpoint_window = checkpoint.get("window_size", 7) if isinstance(checkpoint, dict) else 7
    checkpoint_arch = checkpoint.get("arch", "lactnet") if isinstance(checkpoint, dict) else "lactnet"
    effective_arch = args.arch or checkpoint_arch
    if args.model == "teacher":
        effective_window = checkpoint_window if isinstance(checkpoint, dict) and "window_size" in checkpoint else args.window_size
        model = model_cls(
            num_classes=num_classes,
            window_size=effective_window,
            arch_variant=effective_arch,
        ).to(device)
    else:
        model = model_cls(
            num_classes=num_classes,
            arch_variant=effective_arch,
        ).to(device)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    load_compatible_checkpoint(model, checkpoint)
    model.eval()

    metrics = EvalMetrics(
        thr=args.threshold, num_classes=num_classes,
        class_names=classes,
    )
    baseline_metrics = EvalMetrics(
        thr=args.threshold, num_classes=num_classes,
        class_names=classes,
    ) if args.include_negatives_test else None
    orig_metrics = EvalMetrics(
        thr=args.threshold, num_classes=num_classes,
        class_names=classes,
    ) if args.eval_original_res else None
    if args.vis_dir is not None:
        args.vis_dir.mkdir(parents=True, exist_ok=True)
    sample_index = 0
    canvases = []
    saved_names = []
    negative_fp_total = 0
    negative_total_pixels = 0
    with torch.inference_mode():
        for images, masks in test_loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)["logits"]
            metrics.update(logits, masks)
            negative_fp_pixels = 0
            negative_pixels = 0
            if baseline_metrics is not None:
                batch_end_index = sample_index + images.shape[0]
                positive_end = min(batch_end_index, positive_test_count)
                if positive_end > sample_index:
                    count = positive_end - sample_index
                    baseline_metrics.update(logits[:count], masks[:count])
                if batch_end_index > positive_test_count:
                    neg_start = max(0, positive_test_count - sample_index)
                    neg_logits = logits[neg_start:]
                    neg_masks = masks[neg_start:]
                    if num_classes == 1:
                        pred = (torch.sigmoid(neg_logits) > args.threshold).bool()
                        gt = (neg_masks > 0.5).bool()
                        negative_fp_total += int((pred & ~gt).sum().item())
                        negative_total_pixels += int(gt.numel())
                    else:
                        pred = neg_logits.argmax(dim=1)
                        gt = neg_masks.squeeze(1) if neg_masks.ndim == 4 else neg_masks
                        negative_fp_total += int((pred != gt).sum().item())
                        negative_total_pixels += int(gt.numel())
            if orig_metrics is not None:
                for local_index in range(images.shape[0]):
                    global_index = sample_index + local_index
                    image_path = test_pairs[global_index][0]
                    mask_path = test_pairs[global_index][1]
                    with Image.open(image_path).convert("RGB") as original_image:
                        original_w, original_h = original_image.size
                    original_logits = torch.nn.functional.interpolate(
                        logits[local_index:local_index + 1],
                        size=(original_h, original_w),
                        mode="bilinear",
                        align_corners=False,
                    )
                    if num_classes == 1:
                        original_mask = np.asarray(
                            Image.open(mask_path).convert("L"), dtype=np.int64
                        )
                        if original_mask.shape != (original_h, original_w):
                            raise ValueError(
                                "Original-resolution binary mask does not match "
                                f"image size: {mask_path}"
                            )
                        target = torch.from_numpy(
                            (original_mask > (mask_threshold)).astype(np.int64)
                        ).unsqueeze(0).to(device)
                        target_logits = original_logits
                    else:
                        original_mask = rasterize_original_coco_mask(
                            image_path, dataset_cfg
                        )
                        if original_mask is None:
                            original_mask = np.asarray(
                                Image.open(mask_path).convert("L"), dtype=np.int64
                            )
                            if original_mask.shape != (original_h, original_w):
                                raise ValueError(
                                    "Original-resolution label mask does not match "
                                    f"image size: {mask_path}"
                                )
                        target_logits = original_logits
                        target = torch.from_numpy(original_mask).unsqueeze(0).to(device)
                    orig_metrics.update(target_logits, target)
            batch_end = sample_index + images.shape[0]
            if args.vis_dir is not None:
                for local_index in range(images.shape[0]):
                    global_index = sample_index + local_index
                    if global_index not in selected:
                        continue
                    if num_classes == 1:
                        prediction = (
                            (torch.sigmoid(logits[local_index]) > args.threshold)
                            .squeeze(0).cpu().numpy()
                        )
                        target = (masks[local_index] > 0.5).squeeze(0).cpu().numpy()
                    else:
                        prediction = logits[local_index].argmax(0).cpu().numpy()
                        target = masks[local_index].cpu().numpy()
                    image_path = test_pairs[global_index][0]
                    output_name = f"{global_index:04d}_{image_path.stem}.png"
                    if num_classes == 1:
                        canvas = save_visualization(
                            image_path, target, prediction,
                            args.vis_dir / output_name,
                            title=output_name[:-4],
                        )
                    else:
                        canvas = save_multiclass_visualization(
                            image_path, target, prediction,
                            args.vis_dir / output_name, classes,
                            title=output_name[:-4],
                        )
                    canvases.append(canvas)
                    saved_names.append(output_name)
            sample_index = batch_end

    if args.vis_dir is not None and args.vis_sheet and canvases:
        sheet_path = args.vis_dir / "contact_sheet.png"
        save_contact_sheet(canvases, sheet_path, columns=args.vis_sheet_columns)
        print(f"Saved contact sheet to {sheet_path}")

    results = metrics.compute()
    orig_results = orig_metrics.compute() if orig_metrics is not None else None
    baseline_results = baseline_metrics.compute() if baseline_metrics is not None else None
    print(f"Dataset: {args.dataset} (test)")
    print(f"Model: {args.model}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Images: {len(test_set)}")
    print(f"Threshold: {args.threshold:.2f}")
    print("Metrics:")
    for name, value in results.items():
        if isinstance(value, dict):
            print(f"  {name}:")
            for class_name, class_values in value.items():
                if isinstance(class_values, dict):
                    formatted = ", ".join(
                        f"{metric}={score:.6f}"
                        for metric, score in class_values.items()
                    )
                    print(f"    {class_name}: {formatted}")
                else:
                    print(f"    {class_name}: {class_values}")
        elif isinstance(value, float):
            print(f"  {name}: {value:.6f}")
        else:
            print(f"  {name}: {value}")
    if baseline_results is not None:
        print("Metrics (without negative test images):")
        print(json.dumps(baseline_results, indent=2, default=str))
        fp_rate = negative_fp_total / max(negative_total_pixels, 1)
        print(f"False-positive pixel rate on negative images: {fp_rate:.6f}")
    if orig_results is not None:
        print("Metrics (original resolution):")
        for name, value in orig_results.items():
            if isinstance(value, dict):
                print(f"  {name}:")
                for class_name, class_values in value.items():
                    if isinstance(class_values, dict):
                        formatted = ", ".join(
                            f"{metric}={('n/a' if isinstance(score, float) and math.isnan(score) else f'{score:.6f}')}"
                            for metric, score in class_values.items()
                        )
                        print(f"    {class_name}: {formatted}")
                    else:
                        print(f"    {class_name}: {class_values}")
            elif isinstance(value, float):
                text = "n/a" if math.isnan(value) else f"{value:.6f}"
                print(f"  {name}: {text}")
            else:
                print(f"  {name}: {value}")
    if args.vis_dir is not None:
        print(f"Saved {len(saved_names)} visualizations to {args.vis_dir}")

    if num_classes > 1:
        report_dir = args.output.parent if args.output is not None else args.checkpoint.parent
        report_dir.mkdir(parents=True, exist_ok=True)
        cm_names = ["background"] + classes
        def write_multiclass_report(metric_results, suffix):
            cm_path = report_dir / f"{args.dataset}_confusion_matrix{suffix}.csv"
            with cm_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["true\\pred"] + cm_names)
                for name, row in zip(cm_names, metric_results["confusion_matrix"]):
                    writer.writerow([name] + row)
            table_path = report_dir / f"{args.dataset}_per_class{suffix}.csv"
            with table_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["class", "iou", "precision", "recall", "f1"])
                for name, values in metric_results["per_class"].items():
                    row = [
                        "n/a" if isinstance(value, float) and math.isnan(value) else value
                        for value in (
                            values["iou"], values["precision"],
                            values["recall"], values["f1"],
                        )
                    ]
                    writer.writerow([name] + row)
            print(f"Saved confusion matrix to {cm_path}")
            print(f"Saved per-class table to {table_path}")
        write_multiclass_report(results, "")
        if orig_results is not None:
            write_multiclass_report(orig_results, "_origres")

    if args.output is not None:
        def normalize_nan(value):
            if isinstance(value, dict):
                return {key: normalize_nan(item) for key, item in value.items()}
            if isinstance(value, list):
                return [normalize_nan(item) for item in value]
            if isinstance(value, float) and math.isnan(value):
                return "n/a"
            return value

        def write_json(metric_results, suffix):
            report = {
                "dataset": args.dataset,
                "split": "test",
                "resolution": "original" if suffix else "256",
                "model": args.model,
                "checkpoint": str(args.checkpoint),
                "images": len(test_set),
                "threshold": args.threshold,
                "metrics": normalize_nan(metric_results),
            }
            if saved_names:
                report["visualizations"] = saved_names
            if baseline_results is not None:
                report["metrics_without_negatives"] = normalize_nan(baseline_results)
                report["false_positive_pixel_rate_on_negative_images"] = (
                    negative_fp_total / max(negative_total_pixels, 1)
                )
            if suffix:
                output_path = args.output.with_name(
                    args.output.stem + suffix + args.output.suffix
                )
            else:
                output_path = args.output
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(report, indent=2, allow_nan=True) + "\n",
                encoding="utf-8",
            )
            print(f"Saved metrics to {output_path}")
        write_json(results, "")
        if orig_results is not None:
            write_json(orig_results, "_origres")


if __name__ == "__main__":
    main()
