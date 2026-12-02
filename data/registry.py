import os, yaml
from pathlib import Path
import random

from data.prepare import ensure_prepared


def _build_pairs(cfg, base, split):
    """Return the (image, mask) pairs of one split.

    Strategy A reads a list file, strategy B scans an image folder and matches
    every image against the mask of the same name.  A dataset that declares a
    ``prepare`` block gets its masks generated on first use.
    """
    if "lists" in cfg:                                   # strategy A: list file
        pairs = []
        for line in (base / cfg["lists"][split]).read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                pairs.append((base / parts[0], base / parts[1]))
        return pairs

    img_dir = base / cfg["img_dir"][split]               # strategy B: scan folders
    mask_dir = base / cfg["mask_dir"][split]
    if cfg.get("prepare"):                               # convert on first use
        mask_dir = ensure_prepared(base, img_dir, mask_dir, cfg["prepare"], split)
    pairs = []
    for img_p in sorted(img_dir.iterdir()):
        mask_p = mask_dir / (img_p.stem + cfg["mask_ext"])
        if mask_p.exists():
            pairs.append((img_p, mask_p))
    return pairs


def holdout_indices(count, ratio, seed):
    """Indices of the pairs held out of a split. Same seed gives the same split."""
    idx = list(range(count))
    random.Random(seed).shuffle(idx)
    n = max(1, int(count * ratio))
    return set(idx[:n])


def get_pairs(name, split, yaml_path="datasets.yaml", data_root=None):
    cfg = yaml.safe_load(open(yaml_path))[name]
    root_cfg = Path(cfg["root"])
    if root_cfg.is_absolute():
        base = root_cfg                                  # absolute root in YAML: ignore DATA_ROOT
    else:
        data_root = data_root or os.environ.get("DATA_ROOT")
        if not data_root:
            raise RuntimeError(
                f"'{name}' has a relative root. Set DATA_ROOT or pass --data_root.")
        base = Path(data_root) / root_cfg

    holdout = cfg.get("split_from_train")
    if holdout:
        source = holdout.get("source", "train")
        target = holdout.get("split", "test")
        ratio = float(holdout.get("ratio", 0.2))
        seed = int(holdout.get("seed", 0))

        if split in (source, target):
            # The held-out images are carved out of the source split, so the
            # two never overlap and the split is reproducible.
            source_pairs = _build_pairs(cfg, base, source)
            keep = holdout_indices(len(source_pairs), ratio, seed)
            held_out = {source_pairs[i][0] for i in keep}

            if split == source:
                pairs = [p for p in source_pairs if p[0] not in held_out]
            else:
                pairs = [p for p in _build_pairs(cfg, base, target)
                         if p[0] in held_out]
            print(
                f"[{name}/{split}] {len(pairs)} pairs "
                f"({ratio:.0%} of {source} held out, seed {seed})"
            )
        else:
            pairs = _build_pairs(cfg, base, split)
    else:
        pairs = _build_pairs(cfg, base, split)

    if not pairs:
        raise FileNotFoundError(f"No pairs found for {name}/{split}")
    bad = [p for pr in pairs[:20] for p in pr if not p.exists()]
    if bad:
        raise FileNotFoundError(f"Paths don't resolve, e.g. {bad[0]}")
    print(f"[{name}/{split}] {len(pairs)} pairs")
    return pairs, cfg["mask_threshold"]

def split_pairs(pairs, val_ratio=0.1, seed=0):
    """Reproducible hold-out split. Same seed gives the same split every run."""
    idx = list(range(len(pairs)))
    random.Random(seed).shuffle(idx)
    n_val = max(1, int(len(pairs) * val_ratio))
    val = [pairs[i] for i in idx[:n_val]]
    train = [pairs[i] for i in idx[n_val:]]
    return train, val
