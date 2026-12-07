import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from generator_schema import GeneratorConfig
from generator import load_real_subset, generate_similar, generate_random
from metrics import psi, ks_stat

@pytest.fixture
def real_data():
    rng = np.random.default_rng(0)
    # нормальное распределение, чтобы отличалось от равномерного шума
    images = np.clip(rng.normal(128, 30, (20, 32, 32, 3)), 0, 255).astype(np.uint8)
    labels = rng.integers(0, 100, 20)
    return images, labels

def test_schema_valid():
    cfg = GeneratorConfig(data_root="./data", mode="similar", seed=42)
    assert cfg.seed == 42

def test_schema_invalid_mode():
    with pytest.raises(Exception):
        GeneratorConfig(data_root="./data", mode="invalid")

def test_schema_invalid_path():
    with pytest.raises(Exception):
        GeneratorConfig(data_root="./data", output_path="out.csv")

def test_similar_shape(real_data):
    images, labels = real_data
    rng = np.random.default_rng(42)
    syn_img, syn_lab = generate_similar(images, labels, rng)
    assert syn_img.shape == images.shape
    assert syn_lab.shape == labels.shape

def test_similar_reproducible(real_data):
    images, labels = real_data
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    img1, lab1 = generate_similar(images, labels, rng1)
    img2, lab2 = generate_similar(images, labels, rng2)
    assert np.array_equal(img1, img2)
    assert np.array_equal(lab1, lab2)

def test_random_shape(real_data):
    images, labels = real_data
    rng = np.random.default_rng(42)
    syn_img, syn_lab = generate_random(images, labels, rng)
    assert syn_img.shape == images.shape

def test_drift_label_flip(real_data):
    images, labels = real_data
    rng = np.random.default_rng(42)
    _, lab_flip = generate_similar(images, labels, rng, drift_label_flip=1.0)
    assert not np.array_equal(lab_flip, labels)

def test_drift_noise_changes(real_data):
    images, labels = real_data
    rng = np.random.default_rng(42)
    img_noisy, _ = generate_similar(images, labels, rng, drift_noise=0.5)
    assert not np.array_equal(img_noisy, images)

def test_psi_identical(real_data):
    images, _ = real_data
    flat = images.flatten()
    assert psi(flat, flat) < 1e-6

def test_psi_different(real_data):
    images, _ = real_data
    rng = np.random.default_rng(42)
    # равномерный шум сильно отличается от нормального распределения
    random_img = rng.integers(0, 256, images.shape, dtype=np.uint8)
    assert psi(images.flatten(), random_img.flatten()) > 0.2

def test_ks_identical(real_data):
    images, _ = real_data
    flat = images.flatten()
    assert ks_stat(flat, flat) < 1e-6

def test_generate_script(tmp_path):
    """Проверяем, что generate.py запускается и создаёт файлы."""
    import subprocess, sys, os
    config = "tests/test_config.yaml"
    with open(config, "w", encoding="utf-8") as f:
        f.write("""
data_root: ../data
subset_per_class: 1
mode: similar
seed: 42
drift_shift: 0.0
drift_noise: 0.05
drift_label_flip: 0.0
output_path: tests/test_out.npz
""")
    result = subprocess.run([sys.executable, "generate.py", "--config", config],
                            capture_output=True, text=True)
    assert result.returncode == 0
    assert os.path.exists("tests/test_out.npz")
    os.remove("tests/test_out.npz")  # чистим за собой
def test_channel_metrics(real_data):
    """Покрывает metrics.channel_metrics (строки 19-28)."""
    images, _ = real_data
    from metrics import channel_metrics
    rows = channel_metrics(images, images)
    assert len(rows) == 3
    assert all(r["psi"] < 1e-6 for r in rows)
    assert all(r["ks"] < 1e-6 for r in rows)

def test_load_real_subset():
    """Покрывает generator.load_real_subset (строки 5-13)."""
    from generator import load_real_subset
    images, labels = load_real_subset("../data", per_class=1)
    assert images.shape[0] == 100  # 100 классов по 1
    assert labels.shape[0] == 100
