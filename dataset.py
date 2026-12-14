import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random
from PIL import ImageEnhance


class SegDataset(Dataset):
    def __init__(self, pairs, mask_threshold=127, img_size=256, train=False,
                 classes=None, mask_value_map=None, aug="basic"):
        self.pairs = pairs
        self.thr = mask_threshold / 255.0      # ToTensor scales pixels to [0, 1]
        self.img_size = img_size
        self.train = train
        self.classes = classes
        self.mask_value_map = mask_value_map
        self.aug = aug
        self.num_classes = 1 if classes is None else len(classes) + 1
        if self.classes is not None:
            self.name_to_id = {name: i + 1 for i, name in enumerate(classes)}

        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])   # ImageNet stats
        if self.classes is not None and train:
            counts = np.zeros(self.num_classes, dtype=np.int64)
            for _, mask_path in pairs:
                if mask_path is None:
                    continue
                mask = np.array(Image.open(mask_path).convert("L"), dtype=np.int64)
                if mask_value_map:
                    mapped = np.zeros(mask.shape, dtype=np.int64)
                    for value, name in mask_value_map.items():
                        mapped[mask == int(value)] = (
                            0 if name == "background" else self.name_to_id[name]
                        )
                    mask = mapped
                elif self.num_classes == 2:
                    mask = (mask > 0).astype(np.int64)
                for value in range(self.num_classes):
                    counts[value] += int((mask == value).sum())
            print("[train] per-class pixel frequencies:",
                  ", ".join(f"{name}={counts[i + 1]}" for i, name in enumerate(classes)),
                  f"background={counts[0]}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        image = Image.open(img_path).convert("RGB")
        if mask_path is None:
            mask = Image.new("L", image.size, 0)
        else:
            mask = Image.open(mask_path).convert("L")

        size = (self.img_size, self.img_size)
        image = image.resize(size, Image.BILINEAR)
        mask = mask.resize(size, Image.NEAREST)

        # simple joint augmentation: same flip for image and mask
        if self.train:
            if self.aug == "extended":
                k = random.randint(0, 3)
                if k:
                    image = TF.rotate(image, 90 * k, interpolation=TF.InterpolationMode.BILINEAR)
                    mask = TF.rotate(mask, 90 * k, interpolation=TF.InterpolationMode.NEAREST)
                scale = random.uniform(0.75, 1.25)
                scaled_size = max(1, int(self.img_size * scale))
                image = image.resize((scaled_size, scaled_size), Image.BILINEAR)
                mask = mask.resize((scaled_size, scaled_size), Image.NEAREST)
                canvas = Image.new("RGB", (self.img_size, self.img_size),
                                   (0, 0, 0))
                mask_canvas = Image.new("L", (self.img_size, self.img_size), 0)
                left = random.randint(0, max(0, scaled_size - self.img_size))
                top = random.randint(0, max(0, scaled_size - self.img_size))
                if scaled_size >= self.img_size:
                    image = image.crop((left, top, left + self.img_size, top + self.img_size))
                    mask = mask.crop((left, top, left + self.img_size, top + self.img_size))
                else:
                    paste_x = (self.img_size - scaled_size) // 2
                    paste_y = (self.img_size - scaled_size) // 2
                    canvas.paste(image, (paste_x, paste_y))
                    mask_canvas.paste(mask, (paste_x, paste_y))
                    image, mask = canvas, mask_canvas
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.75, 1.25))
            if random.random() < 0.5:
                image, mask = TF.hflip(image), TF.hflip(mask)
            if random.random() < 0.5:
                image, mask = TF.vflip(image), TF.vflip(mask)

        image = self.norm(TF.to_tensor(image))     # (3, H, W)
        if self.classes is None:
            mask = (TF.to_tensor(mask) > self.thr).float()
        else:
            source = np.array(mask, dtype=np.int64)
            if self.mask_value_map:
                target = np.zeros(source.shape, dtype=np.int64)
                for value, name in self.mask_value_map.items():
                    target[source == int(value)] = (
                        0 if name == "background" else self.name_to_id[name]
                    )
                mask = torch.from_numpy(target)
            else:
                if self.num_classes == 2 and set(torch.unique(torch.from_numpy(source)).tolist()) <= {0, 255}:
                    source = (source > 0).astype(np.int64)
                mask = torch.from_numpy(source)
            if len(mask.shape) != 2:
                raise RuntimeError(f"Invalid label map shape {tuple(mask.shape)}")
            values = torch.unique(mask).tolist()
            bad = [int(v) for v in values if v not in range(self.num_classes)]
            if bad:
                raise ValueError(
                    f"Invalid mask values {bad} in {mask_path}; "
                    f"expected values 0..{self.num_classes - 1}"
                )

        return image, mask
