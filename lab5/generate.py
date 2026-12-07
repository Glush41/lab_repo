
import argparse, hashlib, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import yaml
from generator_schema import GeneratorConfig
from generator import load_real_subset, generate_similar, generate_random
from metrics import channel_metrics

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main(cfg: GeneratorConfig):
    rng = np.random.default_rng(cfg.seed)
    real_images, real_labels = load_real_subset(cfg.data_root, cfg.subset_per_class)
    if cfg.mode == "similar":
        syn_images, syn_labels = generate_similar(
            real_images, real_labels, rng,
            cfg.drift_shift, cfg.drift_noise, cfg.drift_label_flip)
    else:
        syn_images, syn_labels = generate_random(real_images, real_labels, rng)

    np.savez(cfg.output_path, images=syn_images, labels=syn_labels)
    sample_hash = file_hash(cfg.output_path)
    import os
    os.makedirs("lab5", exist_ok=True)
    # PSI/KS по каналам
    rows = channel_metrics(real_images, syn_images)
    df = pd.DataFrame(rows)
    df["mode"] = cfg.mode
    df["sample_hash"] = sample_hash
    metrics_path = f"lab5/synthetic_metrics_{cfg.mode}.csv"
    df.to_csv(metrics_path, index=False)

    print(f"mode={cfg.mode} hash={sample_hash[:16]}... saved={cfg.output_path}")
    print(df.to_string())

    # конфиг с зерном и ручками
    with open(f"lab5/generator_config_{cfg.mode}.json", "w", encoding="utf-8") as f:
        import json
        json.dump(cfg.model_dump(), f, indent=2)

if __name__ == "__main__":  # pragma: no cover
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = GeneratorConfig(**yaml.safe_load(f))
    main(cfg)
