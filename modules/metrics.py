import torch


class EvalMetrics:
    def __init__(self, thr=0.5, eps=1e-7, num_classes=1, class_names=None):
        self.thr, self.eps = thr, eps
        self.num_classes = num_classes
        self.class_names = class_names or ([ "crack"] if num_classes == 2 else [])
        self.reset()

    def reset(self):
        self.tp = self.fp = self.fn = self.tn = 0.0
        self.dice_sum = self.iou_sum = 0.0
        self.n = 0
        self.confusion = torch.zeros(
            (self.num_classes, self.num_classes), dtype=torch.int64
        )

    @torch.no_grad()
    def update(self, logits, target):
        if self.num_classes == 1:
            pred = (torch.sigmoid(logits) > self.thr).flatten(1)
            gt = (target > 0.5).flatten(1)
            tp = (pred & gt).sum(1).float()
            fp = (pred & ~gt).sum(1).float()
            fn = (~pred & gt).sum(1).float()
            tn = (~pred & ~gt).sum(1).float()
            self.tp += tp.sum().item(); self.fp += fp.sum().item()
            self.fn += fn.sum().item(); self.tn += tn.sum().item()
            e = self.eps
            self.dice_sum += ((2 * tp + e) / (2 * tp + fp + fn + e)).sum().item()
            self.iou_sum += ((tp + e) / (tp + fp + fn + e)).sum().item()
            self.n += pred.shape[0]
            return

        pred = logits.argmax(dim=1).flatten()
        gt = target.squeeze(1).flatten() if target.ndim == 4 else target.flatten()
        valid = gt != 255
        pred, gt = pred[valid].cpu(), gt[valid].cpu()
        for true_cls, pred_cls in zip(gt.tolist(), pred.tolist()):
            if 0 <= true_cls < self.num_classes and 0 <= pred_cls < self.num_classes:
                self.confusion[true_cls, pred_cls] += 1

        per_image_dice = []
        for cls in range(1, self.num_classes):
            gt_one = (target.squeeze(1) if target.ndim == 4 else target) == cls
            pred_one = logits.argmax(dim=1) == cls
            intersection = (pred_one & gt_one).sum(dim=(1, 2)).float()
            denom = pred_one.sum(dim=(1, 2)).float() + gt_one.sum(dim=(1, 2)).float()
            present = denom > 0
            if present.any():
                score = ((2 * intersection + self.eps) / (denom + self.eps))[present]
                per_image_dice.append(score.mean())
        if per_image_dice:
            self.dice_sum += torch.stack(per_image_dice).mean().item() * logits.shape[0]
            self.n += logits.shape[0]
        else:
            self.n += logits.shape[0]

    def compute(self):
        e = self.eps
        if self.num_classes == 1:
            tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
            precision = tp / (tp + fp + e)
            recall = tp / (tp + fn + e)
            return {
                "acc": (tp + tn) / (tp + tn + fp + fn + e),
                "precision": precision,
                "recall": recall,
                "f1": 2 * precision * recall / (precision + recall + e),
                "iou": tp / (tp + fp + fn + e),
                "dice": self.dice_sum / max(self.n, 1),
                "iou_img": self.iou_sum / max(self.n, 1),
            }

        cm = self.confusion.float()
        tp = cm.diag()
        fp = cm.sum(dim=0) - tp
        fn = cm.sum(dim=1) - tp
        gt_present = cm.sum(dim=1) > 0
        precision_denom = tp + fp
        recall_denom = tp + fn
        iou_denom = tp + fp + fn
        precision = torch.where(
            precision_denom > 0, tp / precision_denom.clamp_min(e), 0.0
        )
        recall = torch.where(
            recall_denom > 0, tp / recall_denom.clamp_min(e), 0.0
        )
        iou = torch.where(iou_denom > 0, tp / iou_denom.clamp_min(e), 0.0)
        f1_denom = 2 * tp + fp + fn
        f1 = torch.where(f1_denom > 0, 2 * tp / f1_denom.clamp_min(e), 0.0)
        acc = tp.sum() / max(cm.sum(), e)
        per_class = {}
        predicted_absent = []
        for cls in range(self.num_classes):
            name = "background" if cls == 0 else self.class_names[cls - 1]
            if cls == 0 or gt_present[cls]:
                values = {
                    "iou": iou[cls].item(),
                    "precision": precision[cls].item(),
                    "recall": recall[cls].item(),
                    "f1": f1[cls].item(),
                }
            else:
                values = {
                    "iou": float("nan"),
                    "precision": float("nan"),
                    "recall": float("nan"),
                    "f1": float("nan"),
                }
                if fp[cls] > 0:
                    predicted_absent.append({
                        "class": name,
                        "pixels": int(fp[cls].item()),
                    })
            per_class[name] = values
        present_foreground = gt_present[1:].nonzero(as_tuple=False).flatten()
        if present_foreground.numel():
            fg_iou = iou[present_foreground + 1].mean()
            fg_f1 = f1[present_foreground + 1].mean()
        else:
            fg_iou = iou.new_zeros(())
            fg_f1 = f1.new_zeros(())
        return {
            "per_class": per_class,
            "miou_foreground": fg_iou.item(),
            "mf1_foreground": fg_f1.item(),
            "n_classes_in_mean": int(present_foreground.numel()),
            "predicted_absent": predicted_absent,
            "miou_with_background": iou.mean().item(),
            "dice": self.dice_sum / max(self.n, 1),
            "acc": acc.item(),
            "confusion_matrix": self.confusion.tolist(),
        }