import argparse, hashlib, time, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import mlflow, yaml
from torchvision.datasets import CIFAR100
from torchvision import transforms
from validator_schema import ValidatorConfig
from validator import Validator

def load_data(cfg):
    ds = CIFAR100(root=cfg.data_root, train=True, download=False)
    indices = []
    for cls in range(100):
        cls_idx = [i for i, (_, label) in enumerate(ds) if label == cls][:cfg.subset_per_class]
        indices.extend(cls_idx)
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(indices)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5071,0.4865,0.4409),(0.2673,0.2564,0.2762))])
    X = torch.stack([transform(np.array(ds[i][0])) for i in indices]).numpy().reshape(len(indices), -1)
    y = np.array([ds[i][1] for i in indices])
    return X, y

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main(cfg: ValidatorConfig):
    mlflow.set_experiment("lab4_cifar100")
    with mlflow.start_run(run_name=f"validator_{cfg.mode}"):
        mlflow.log_params(cfg.model_dump())
        X, y = load_data(cfg)
        n = len(y)
        n_train = int(n * (1 - cfg.test_size))
        X_train, X_test = X[:n_train], X[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]
        t0 = time.time()
        validator = Validator(cfg.pca_components, cfg.distance_threshold, cfg.confidence_threshold)
        if cfg.mode == "full":
            validator.fit(X_train, y_train)
        else:
            for start in range(0, len(X_train), cfg.chunk_size):
                chunk_X = X_train[start:start+cfg.chunk_size]
                chunk_y = y_train[start:start+cfg.chunk_size]
                validator.fit(chunk_X, chunk_y)
        elapsed = time.time() - t0
        reject, dist = validator.predict_reject(X_test)
        own_reject_rate = reject.mean()
        validator.save("validator_params.npz")
        model_hash = file_hash("validator_params.npz")
        mlflow.log_metrics({"own_reject_rate": own_reject_rate, "fit_time_sec": elapsed})
        mlflow.log_dict({"model_sha256": model_hash}, "model_hash.json")
        mlflow.log_artifact("validator_params.npz")
        run_id = mlflow.active_run().info.run_id
        print(f"run_id={run_id} mode={cfg.mode} own_reject_rate={own_reject_rate:.4f} "
              f"time={elapsed:.1f}s hash={model_hash[:16]}...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = ValidatorConfig(**yaml.safe_load(f))
    main(cfg)
