"""Frozen pretrained time-series embeddings and training-fold linear probes."""
import hashlib
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import N_CLASSES

CHECKPOINTS = {
    "moment": ("MOMENT_MODEL_PATH", "AutonLab/MOMENT-1-base",
               "5e44b0ea26376a176360f87831124e018f876d96",
               "1a436826ffe618273ec62b9656dc4cab8edc470364f104e90542a4ebc14fb825",
               "fb2e5e04eef5c982e04bd0775189ec90162f3573"),
    "chronos": ("CHRONOS_MODEL_PATH", "amazon/chronos-t5-small",
                "a971ba21945c4f1796b17a91fe69214b5f4ad472",
                "9c8b6fde5300f72b01c173153bf9288fa0a200614275bf0585071ad71a6a3d43",
                "b9ce8d0e4e0eee976236d60380470d74b210328b"),
}
_EMBEDDINGS = {}


def checkpoint(name):
    env, repo, revision, digest, config_digest = CHECKPOINTS[name]
    path = os.environ.get(env)
    if not path:
        raise RuntimeError("Set %s to the local %s checkpoint directory" % (env, repo))
    hasher = hashlib.sha256()
    with open(os.path.join(path, "model.safetensors"), "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    if hasher.hexdigest() != digest:
        raise RuntimeError("%s checkpoint SHA-256 does not match %s@%s" %
                           (name, repo, revision))
    with open(os.path.join(path, "config.json"), "rb") as fh:
        config = fh.read()
    blob = b"blob %d\0" % len(config) + config
    if hashlib.sha1(blob).hexdigest() != config_digest:
        raise RuntimeError("%s checkpoint config does not match %s@%s" %
                           (name, repo, revision))
    return path


def prepare_curves(X):
    """Resample the entire fixed time grid to 512 positions, retaining observation masks."""
    if X.ndim != 3 or X.shape[2] != 3:
        raise ValueError("Expected curves with displacement, derivative and mask channels")
    source = np.arange(X.shape[1])
    target = np.linspace(0, X.shape[1] - 1, 512)
    values = np.stack([np.interp(target, source, row[:, 0]) for row in X]).astype(np.float32)
    mask = X[:, np.ceil(target).astype(int), 2] > 0.5
    if not np.all(mask[:, :8]):
        raise ValueError("Each curve must have at least one fully observed eight-point patch")
    return values, mask


def extract_embeddings(name, X, device, batch_size=16):
    import torch

    path = checkpoint(name)
    values, mask = prepare_curves(X)
    if name == "moment":
        from momentfm import MOMENTPipeline
        model = MOMENTPipeline.from_pretrained(
            path, local_files_only=True, model_kwargs={"task_name": "embedding"})
        model.init()
        model.to(device).eval()
    elif name == "chronos":
        from chronos import ChronosPipeline
        model = ChronosPipeline.from_pretrained(
            path, local_files_only=True, device_map=device, torch_dtype=torch.float32)
        model.model.eval()
    else:
        raise ValueError("Unknown foundation model: %s" % name)

    batches = []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            x = torch.from_numpy(values[start:start + batch_size])
            valid = torch.from_numpy(mask[start:start + batch_size])
            if name == "moment":
                embedding = model.embed(x_enc=x[:, None].to(device),
                                        input_mask=valid.to(device)).embeddings.cpu()
            else:
                context = x.masked_fill(~valid, float("nan"))
                embedding, _ = model.embed(context)
                # Chronos adds an EOS token; average only observed time points.
                weights = valid.unsqueeze(-1)
                embedding = (embedding[:, :512] * weights).sum(1) / weights.sum(1)
            batches.append(embedding.numpy().astype(np.float32))
        result = np.concatenate(batches)
    if not np.isfinite(result).all():
        raise ValueError("%s embeddings contain non-finite values" % name)
    return result


def fit_probe(embeddings, y, fit_idx, predict_idx, seed):
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, random_state=int(seed)),
    )
    classifier.fit(embeddings[fit_idx], y[fit_idx])
    model = classifier[-1]
    if len(model.classes_) != N_CLASSES:
        raise ValueError("Linear probe training fold does not contain all classes")
    if np.any(model.n_iter_ >= model.max_iter):
        raise RuntimeError("Linear probe did not converge")
    return classifier.predict_proba(embeddings[predict_idx]).astype(np.float32)


def fit_foundation(name, data, fit_idx, predict_idx, seed, device):
    if name not in _EMBEDDINGS:
        _EMBEDDINGS[name] = extract_embeddings(name, data["X"], device)
    return fit_probe(_EMBEDDINGS[name], data["y"], fit_idx, predict_idx, seed)
