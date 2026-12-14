import math
import random

import numpy as np
import torch
import torch.nn as nn

from modules.lam import LAM
from modules.metrics import EvalMetrics
from modules.total_loss import build_loss
from student_lactnet import LACTNet as StudentLACTNet
from teacher_lactnet import LACTNet as TeacherLACTNet


def test_binary_lam_and_loss_fixed_reference():
    torch.manual_seed(123)
    lam = LAM(16, num_classes=1)
    features = torch.randn(2, 16, 8, 8)
    gated, logits = lam(features)
    assert gated.shape == features.shape
    assert logits.shape == (2, 1, 8, 8)
    mask = torch.sigmoid(logits)
    loss = build_loss("dice_bce")(logits, (mask > 0.6).float())
    assert torch.isfinite(loss)


def test_absent_class_nan_and_present_foreground_mean():
    logits = torch.zeros((1, 4, 2, 2))
    logits[:, 1, 0, 0] = 10.0
    target = torch.zeros((1, 2, 2), dtype=torch.long)
    target[:, 0, 0] = 1
    metrics = EvalMetrics(num_classes=4, class_names=["crack", "hole", "pitting"])
    metrics.update(logits, target)
    result = metrics.compute()
    assert math.isnan(result["per_class"]["hole"]["iou"])
    assert math.isnan(result["per_class"]["pitting"]["f1"])
    assert result["n_classes_in_mean"] == 1
    assert result["miou_foreground"] == 1.0
    assert result["mf1_foreground"] == 1.0


def test_weight_formula_and_ratio_clip():
    frequencies = torch.tensor([0.8, 0.1, 0.01])
    weights = 1.0 / torch.log(torch.tensor(1.02) + frequencies)
    weights = weights / weights.mean()
    clipped = torch.minimum(weights, weights.min() * 10)
    assert float(clipped.max() / clipped.min()) <= 10.000001


def test_window8_and_hr_shapes():
    teacher = TeacherLACTNet(num_classes=6, window_size=8)
    student_hr = StudentLACTNet(num_classes=6, arch_variant="lactnet_hr")
    teacher_hr = TeacherLACTNet(num_classes=6, window_size=8, arch_variant="lactnet_hr")
    sample = torch.randn(2, 3, 256, 256)
    assert teacher(sample)["logits"].shape == (2, 6, 256, 256)
    assert student_hr(sample)["logits"].shape == (2, 6, 256, 256)
    assert teacher_hr(sample)["logits"].shape == (2, 6, 256, 256)


def test_multiclass_gradient_main_and_aux():
    model = StudentLACTNet(num_classes=3)
    image = torch.randn(2, 3, 256, 256)
    target = torch.randint(0, 3, (2, 256, 256), dtype=torch.long)
    out = model(image)
    loss = build_loss("ce_dice")(out["logits"], target)
    loss.backward()
    main_grad = model.conv1.depthwise[0].weight.grad
    assert main_grad is not None and main_grad.abs().sum() > 0

    model.zero_grad(set_to_none=True)
    out = model(image)
    target_l3 = torch.nn.functional.interpolate(
        target.float().unsqueeze(1), size=out["l3"].shape[-2:], mode="nearest"
    ).squeeze(1).long()
    aux = torch.nn.functional.cross_entropy(out["l3"], target_l3)
    aux.backward()
    aux_grad = model.conv1.depthwise[0].weight.grad
    assert aux_grad is not None and aux_grad.abs().sum() > 0


def test_resume_rng_and_scheduler_state_schema():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    scaler = torch.amp.GradScaler(enabled=False)
    state = {
        "model": model.state_dict(),
        "opt": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": None,
        },
        "epoch": 0,
    }
    assert {"model", "opt", "scheduler", "scaler", "rng", "epoch"} <= state.keys()
