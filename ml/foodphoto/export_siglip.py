"""Step 5b. The main model of the web app: SigLIP 2 B/16 with a classifier on our photos → ONNX.

Section 10 of the report: the image encoder of SigLIP 2 B/16 (Google, trained on WebLI) with a
linear classifier on the vectors of our training photos (clip_analyze.best_probe, the weight
decay chosen on the validation photos) is significantly more accurate than our EfficientNet-B0
on both test sets. The exported graph is one function, photo → probabilities of the 108 dishes:

    image encoder → L2 normalisation → linear layer → softmax

Writes to instance/models/foodphoto/ (not in git), in the format of export.py, so photo_model.py
loads either model:

* model.onnx — float32 [N, 3, 224, 224] in, [N, 108] probabilities out (≈ 370 MB, float32);
* meta.json  — class order, preprocessing (the whole photo squashed to 224 × 224, bicubic,
  mean = std = 0.5, as open_clip does for this model), the confidence threshold chosen on the
  validation photos, and the test metrics of the classifier.

The classifier is cached in RUNS_DIR/siglip2_b16/probe.npz (clip_analyze.cached_probe).
Checks: ONNX against PyTorch on the same tensors; the app's preprocessing against open_clip's on
real photos; and the app's whole path (photo file → photo_model → answer) on every Ukrainian test
photo, against the vectors of Colab.

    python -m ml.foodphoto.export_siglip      # → instance/models/foodphoto/
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from . import config
from .analyze import SUBSETS, accuracy, softmax
from .clip_analyze import cached_probe, load_clip
from .clip_embed import MODELS, load_tower
from .export import OPSET, sample_photos

ROOT = config.ML_ROOT.parent
DEFAULT_OUT = ROOT / "instance" / "models" / "foodphoto"
NAME = "siglip2_b16"
# The app marks the first suggestion "most likely" from this confidence on. Chosen on the
# validation photos: the lowest threshold of THRESHOLDS at which the first suggestion is right in
# at least TARGET_PRECISION of the cases (the meaning of 0.5 for the CNN, section 7).
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
TARGET_PRECISION = 0.94


class Classifier(nn.Module):
    def __init__(self, visual: nn.Module, w: torch.Tensor, b: torch.Tensor):
        super().__init__()
        self.visual = visual
        self.linear = nn.Linear(w.shape[0], w.shape[1])
        with torch.no_grad():
            self.linear.weight.copy_(w.T)
            self.linear.bias.copy_(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vec = nn.functional.normalize(self.visual(x), dim=-1)
        return torch.softmax(self.linear(vec), dim=1)


def confidence_rule(c: dict, w: torch.Tensor, b: torch.Tensor) -> tuple[float, dict]:
    """Threshold chosen on validation, and the share / precision it gives on each split."""
    table, chosen = {}, None
    for split in ("val", "test"):
        d = c[split]
        p = softmax((torch.from_numpy(d["x"]) @ w + b).numpy())
        conf, right = p.max(1), p.argmax(1) == d["y"]
        table[split] = {}
        for t in THRESHOLDS:
            row = {}
            for subset in ("all", *SUBSETS):
                m = (np.ones(len(conf), bool) if subset == "all" else d["source"] == subset)
                k = m & (conf >= t)
                row[subset] = {"share": round(float(k.sum() / m.sum()), 4),
                               "precision": round(float(right[k].mean()), 4) if k.any() else None}
            table[split][f"{t:g}"] = row
            if split == "val" and chosen is None and row["all"]["precision"] >= TARGET_PRECISION:
                chosen = t
    return chosen if chosen is not None else THRESHOLDS[-1], table


def test_metrics(c: dict, w: torch.Tensor, b: torch.Tensor) -> dict:
    d = c["test"]
    rank = np.argsort(-(torch.from_numpy(d["x"]) @ w + b).numpy(), axis=1)[:, :3]
    out = {}
    for subset in SUBSETS:
        m = d["source"] == subset
        out[subset] = {"top1": accuracy(rank[m, 0] == d["y"][m])["value"],
                       "top3": accuracy((rank[m] == d["y"][m, None]).any(1))["value"], "n": int(m.sum())}
    return out


def ua_test_photos(c: dict) -> tuple[list[Path], np.ndarray, np.ndarray]:
    """The Ukrainian test photos as files (originals), their classes and the Colab vectors."""
    d = c["test"]
    idx = np.flatnonzero(d["source"] == "ua")
    return [config.DATA_DIR / str(d["path"][i]) for i in idx], d["y"][idx], d["x"][idx]


def export(out: Path = DEFAULT_OUT) -> dict:
    import onnxruntime as ort
    import open_clip

    import photo_model  # the web app's loader: its preprocessing is checked here

    c = load_clip(NAME)
    w, b, info = cached_probe(NAME, c)
    confident, table = confidence_rule(c, w, b)
    model = Classifier(load_tower(NAME, "visual"), w, b).eval()

    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "model.onnx"
    for old in out.glob("model.onnx*"):  # a previous export, possibly with external weights
        old.unlink()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, dummy, str(onnx_path), input_names=["image"], output_names=["probabilities"],
                      dynamic_axes={"image": {0: "batch"}, "probabilities": {0: "batch"}},
                      opset_version=OPSET, dynamo=False)

    arch, weights = MODELS[NAME]
    pre = open_clip.get_pretrained_cfg(arch, weights)
    meta = {
        "run": f"{NAME}/probe",
        "arch": f"{arch} ({weights}) + linear classifier",
        "file": onnx_path.name,
        "classes": c["classes"],
        "input": {"resize": 224, "crop": 224, "resize_mode": pre["resize_mode"],
                  "interpolation": pre["interpolation"], "mean": list(pre["mean"]), "std": list(pre["std"])},
        "confident": confident,
        "probe": info,
        "test": test_metrics(c, w, b),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 1. ONNX = PyTorch on real photos with open_clip's own preprocessing.
    transform = open_clip.image_transform(224, is_train=False, mean=pre["mean"], std=pre["std"],
                                          resize_mode=pre["resize_mode"], interpolation=pre["interpolation"])
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    photos = sample_photos()
    batch = torch.stack([transform(Image.open(p).convert("RGB")) for p in photos])
    with torch.inference_mode():
        expected = model(batch).numpy()
    got = session.run(None, {"image": batch.numpy()})[0]
    max_diff = float(np.abs(expected - got).max())
    same_top1 = bool((expected.argmax(1) == got.argmax(1)).all())

    # 2. The app's preprocessing (PIL + numpy) gives the same answers as open_clip's.
    loaded = photo_model.FoodPhotoModel(out)
    app_top1 = [loaded(p.read_bytes(), 1)[0][0] for p in photos]
    torch_top1 = [c["classes"][i] for i in expected.argmax(1)]
    app_agrees = sum(a == b for a, b in zip(app_top1, torch_top1))

    # 3. The app's whole path on every Ukrainian test photo (original files; Colab read the copies
    #    resized for training, so the vectors differ a little).
    files, y, colab = ua_test_photos(c)
    times, proba = [], []
    for path in files:
        started = time.perf_counter()
        proba.append(loaded.probabilities(path.read_bytes()))
        times.append(time.perf_counter() - started)
    proba = np.array(proba)
    colab_pred = (torch.from_numpy(colab) @ w + b).numpy().argmax(1)
    app_ua = {"photos": len(files), "top1": round(float((proba.argmax(1) == y).mean()), 4),
              "top3": round(float((np.argsort(-proba, 1)[:, :3] == y[:, None]).any(1).mean()), 4),
              "colab_vectors_top1": round(float((colab_pred == y).mean()), 4),
              "same_answer_as_colab_vectors": int((proba.argmax(1) == colab_pred).sum()),
              "latency_ms_median": round(float(np.median(times[5:])) * 1000, 1),
              "threads": photo_model.THREADS}

    report = {"onnx_mb": round(onnx_path.stat().st_size / 2**20, 1), "photos": len(photos),
              "max_abs_diff": max_diff, "same_top1": same_top1, "app_preprocessing_agrees": app_agrees,
              "confident": confident, "confidence": table, "app_ua_test": app_ua}
    (config.RESULTS_DIR / "export_siglip.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                                          encoding="utf-8")
    print(f"[export] {onnx_path} ({report['onnx_mb']} MB): max |ONNX − PyTorch| = {max_diff:.2e}, "
          f"top-1 identical: {same_top1}; app preprocessing agrees on {app_agrees}/{len(photos)} photos; "
          f"threshold {confident}", flush=True)
    print(f"[export] app on the Ukrainian test photos: {app_ua}", flush=True)
    if max_diff > 1e-3 or not same_top1:
        raise SystemExit("[export] ONNX output differs from PyTorch")
    if app_agrees < len(photos) - 1:  # resampling differs a little between PIL and torchvision
        raise SystemExit("[export] the app's preprocessing does not match open_clip's")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    export(parser.parse_args().out)
