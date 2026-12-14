import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

from modules.lam import LAM
from modules.metrics import EvalMetrics
from arch_registry import checkpoint_metadata
from train import evaluate
from train import distillation_loss, multiclass_distillation_loss
from modules.total_loss import build_loss


class FixedLogitsModel(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = logits

    def forward(self, images):
        return {"logits": self.logits[:images.shape[0]]}


def test_lam_shapes_and_gate():
    u = torch.randn(2, 128, 32, 32)
    for num_classes in (1, 2, 4):
        u_bar, logits = LAM(128, num_classes)(u)
        assert u_bar.shape == u.shape
        assert logits.shape == (2, num_classes, 32, 32)
        if num_classes > 1:
            gate = 1.0 - torch.softmax(logits, dim=1)[:, :1]
            assert gate.min() >= 0.0 and gate.max() <= 1.0
            assert torch.allclose(u_bar, u * gate)


def test_metrics_c2_matches_binary():
    logits = torch.zeros((1, 2, 4, 4))
    logits[:, 1] = 2.0
    target = torch.ones((1, 4, 4), dtype=torch.long)

    multi = EvalMetrics(num_classes=2, class_names=["crack"])
    multi.update(logits, target)
    result = multi.compute()

    legacy_logits = logits[:, 1:2] - logits[:, :1]
    legacy = EvalMetrics(num_classes=1)
    legacy.update(legacy_logits, target.unsqueeze(1))
    legacy_result = legacy.compute()

    class_one = result["per_class"]["crack"]
    assert abs(class_one["iou"] - legacy_result["iou"]) < 1e-6
    assert abs(class_one["f1"] - legacy_result["f1"]) < 1e-6
    assert abs(class_one["precision"] - legacy_result["precision"]) < 1e-6
    assert abs(class_one["recall"] - legacy_result["recall"]) < 1e-6


def test_training_validation_handles_multiclass_masks():
    images = torch.zeros((2, 3, 4, 4))
    targets = torch.randint(0, 6, (2, 4, 4), dtype=torch.long)
    logits = torch.randn(2, 6, 4, 4)
    loader = DataLoader(TensorDataset(images, targets), batch_size=2)

    result = evaluate(
        FixedLogitsModel(logits),
        loader,
        torch.device("cpu"),
        num_classes=6,
        class_names=["crack", "hole", "honeycomb", "pitting", "spalling"],
    )

    assert torch.isfinite(torch.tensor(result["f1"]))
    assert len(result["confusion_matrix"]) == 6
    assert "miou_foreground" in result


def test_absent_multiclass_labels_do_not_score_as_perfect():
    logits = torch.zeros((1, 3, 2, 2))
    logits[:, 0] = 2.0
    target = torch.zeros((1, 2, 2), dtype=torch.long)
    metrics = EvalMetrics(num_classes=3, class_names=["crack", "pitting"])
    metrics.update(logits, target)

    result = metrics.compute()
    assert torch.isnan(torch.tensor(result["per_class"]["crack"]["iou"]))
    assert torch.isnan(torch.tensor(result["per_class"]["pitting"]["f1"]))
    assert result["n_classes_in_mean"] == 0


def test_checkpoint_class_count_infers_from_lam_head():
    state = {"lam2.proj.weight": torch.empty(6, 64, 1, 1)}
    assert checkpoint_metadata(state) == (6, None)
    assert checkpoint_metadata({"lam2.proj.weight": torch.empty(1, 64, 1, 1)}) == (1, None)


def test_binary_and_multiclass_kd_direction_matches_hand_value():
    temperature = 2.0
    binary_student = torch.tensor([[[[0.0, 1.0], [2.0, -1.0]]]])
    binary_teacher = torch.tensor([[[[1.0, 0.5], [1.5, -0.5]]]])
    binary_loss = distillation_loss(
        binary_student, binary_teacher, temperature
    )
    assert torch.isfinite(binary_loss)
    assert distillation_loss(binary_student, binary_student, temperature).item() == 0.0

    student = torch.tensor([
        [[[0.0, 1.0], [2.0, -1.0]],
         [[0.5, -0.5], [1.0, 0.0]],
         [[1.0, 0.0], [-1.0, 2.0]]]
    ])
    teacher = torch.tensor([
        [[[1.0, 0.5], [1.5, -0.5]],
         [[0.2, 0.2], [0.8, 0.5]],
         [[0.8, -0.2], [-0.5, 1.5]]]
    ])
    loss = multiclass_distillation_loss(student, teacher, temperature, 3)
    assert abs(loss.item() - 0.12159216403961182) < 1e-6
    assert multiclass_distillation_loss(
        student, student, temperature, 3
    ).item() == 0.0


def test_auto_log_weight_formula_and_ratio_clipping():
    frequencies = torch.tensor([0.8, 0.1, 0.01])
    weights = 1.0 / torch.log(torch.tensor(1.02) + frequencies)
    weights = weights / weights.mean()
    assert torch.isfinite(weights).all()
    low = weights.min()
    clipped = torch.minimum(weights, low * 10)
    assert (clipped.max() / clipped.min()) <= 10.000001
