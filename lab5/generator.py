import numpy as np
from torchvision.datasets import CIFAR100

def load_real_subset(root, per_class=20):
    ds = CIFAR100(root=root, train=True, download=False)
    images, labels = [], []
    for cls in range(100):
        cls_idx = [i for i, (_, label) in enumerate(ds) if label == cls][:per_class]
        for i in cls_idx:
            img, label = ds[i]
            images.append(np.array(img))
            labels.append(label)
    return np.array(images), np.array(labels)

def generate_similar(images, labels, rng, drift_shift=0.0, drift_noise=0.05, drift_label_flip=0.0):
    """Похожие: реальные картинки + шум + сдвиг + переворот меток."""
    out = images.astype(np.float32).copy()
    # пиксельный шум
    out += rng.normal(0, drift_noise * 255, out.shape)
    # сдвиг средних
    out += drift_shift * 50
    out = np.clip(out, 0, 255).astype(np.uint8)
    # переворот меток
    new_labels = labels.copy()
    flip_mask = rng.random(len(labels)) < drift_label_flip
    new_labels[flip_mask] = rng.integers(0, 100, flip_mask.sum())
    return out, new_labels

def generate_random(images, labels, rng):
    """Случайные: шум с другим распределением (нормальный, не равномерный)."""
    out = rng.normal(128, 30, images.shape)  # среднее 128, std 30
    out = np.clip(out, 0, 255).astype(np.uint8)
    new_labels = rng.integers(0, 100, len(labels))
    return out, new_labels
