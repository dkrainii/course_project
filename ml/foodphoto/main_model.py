"""Step 4f. Which model the web app should use: our CNN or an image-text model with a classifier.

Section 10 shows that SigLIP 2 B/16 and MobileCLIP2-S2 recognise the dishes by name almost as
well as our EfficientNet-B0 and better. Both also have vectors of our training photos
(clip_embed --splits train), so they can get what the CNN had: our photos. For each of the two:

* zero-shot       by name only (as in clip_models.py);
* prototype       each dish = the mean vector of all its training photos (clip_knn.py);
* classifier      a linear softmax layer on the vectors of our training photos, weight decay
                  chosen on the validation photos (clip_analyze.best_probe, cached in probe.npz);

top-1 / top-3 with a bootstrap CI and an exact McNemar test against the CNN, on the same test
photos. For the chosen model (SigLIP 2 B/16 with the classifier) also the confidence rule of the
app (export_siglip.confidence_rule) and its calibration.

    python -m ml.foodphoto.main_model   → results/main_model.json, figures/18_main_model.png
"""
from __future__ import annotations

import numpy as np
import torch

from .. import plotting as P
from . import config
from .analyze import MAIN, SUBSETS, load, mcnemar, num, softmax, write
from .clip_analyze import CLIP_LABELS, cached_probe, load_clip, scores
from .clip_knn import prototypes
from .export_siglip import NAME as CHOSEN, TARGET_PRECISION, confidence_rule

plt = P.plt

MODELS = ["mobileclip2_s2", "siglip2_b16"]
VARIANTS = {"zero_shot": "лише назва страви", "prototype": "середній вектор навчальних фото",
            "probe": "класифікатор на наших фото"}


def ece(proba: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, right = proba.max(1), proba.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - right[m].mean())
    return round(float(total), 4)


def evaluate(name: str, cnn: dict) -> tuple[dict, list, dict]:
    c = load_clip(name)
    te = c["test"]
    assert (te["path"] == cnn["path"]).all() and c["classes"] == cnn["classes"], name
    n = len(c["classes"])
    w, b, info = cached_probe(name, c)
    probas = {
        "zero_shot": softmax(100.0 * te["x"] @ c["text"].T),
        "prototype": softmax(100.0 * te["x"] @ prototypes(c["train"]["x"], c["train"]["y"], n, None, None).T),
        "probe": softmax((torch.from_numpy(te["x"]) @ w + b).numpy()),
    }
    y, source = cnn["y"], cnn["source"]
    cnn_right = cnn["pred"] == y
    out, tests = {}, []
    for key, proba in probas.items():
        out[key] = scores(proba, y, source)
        right = proba.argmax(1) == y
        for subset in SUBSETS:
            m = source == subset
            tests.append({"a": f"{name}/{key}", "b": MAIN, "subset": subset, **mcnemar(right[m], cnn_right[m])})
        print(f"[main] {name:15s} {key:10s} " + "  ".join(
            f"{s} {out[key][s]['top1']['value']:.3f}" for s in SUBSETS), flush=True)
    extra = {"probe_fit": info, "probe_ece": ece(probas["probe"], y)}
    if name == CHOSEN:
        threshold, table = confidence_rule(c, w, b)
        extra.update({"confident": threshold, "confidence": table})
    return out, tests, extra


def fig_main(result: dict) -> None:
    rows = [(MAIN, None, "EfficientNet-B0 (наша мережа)", P.BLUE)]
    colors = {"zero_shot": P.ORANGE, "prototype": P.YELLOW, "probe": P.VIOLET}
    for name in MODELS:
        for key, label in VARIANTS.items():
            rows.append((name, key, f"{CLIP_LABELS[name]}: {label}", colors[key]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(rows) + 1.6), sharey=True)
    for ax, subset in zip(axes, SUBSETS):
        for i, (name, key, _, color) in enumerate(rows):
            m = (result["cnn"] if key is None else result["models"][name][key])[subset]["top1"]
            value, (low, high) = m["value"] * 100, (v * 100 for v in m["ci95"])
            ax.barh(i, value, height=0.7, color=color)
            ax.errorbar(value, i, xerr=[[value - low], [high - value]], color=P.INK, capsize=2, linewidth=0.8)
            ax.text(high + 0.4, i, num(value), va="center", fontsize=8)
        cnn = result["cnn"][subset]["top1"]["value"] * 100
        ax.axvline(cnn, color=P.BLUE, linewidth=1, linestyle="--")
        P.horizontal_grid(ax)
        ax.set_xlim(75, 101)
        ax.set_xticks(range(75, 101, 5))
        ax.set_title(SUBSETS[subset])
    axes[0].set_yticks(range(len(rows)), [r[2] for r in rows])
    axes[0].invert_yaxis()
    fig.supxlabel("Перша відповідь правильна, % тестових фото (смуга — 95 % довірчий інтервал)", fontsize=10)
    fig.tight_layout(w_pad=3)
    P.save(fig, config.FIGURES_DIR / "18_main_model.png")


def run() -> dict:
    P.apply_style()
    config.ensure_dirs()
    main = load(MAIN)
    cnn = {**main["test"], "classes": main["classes"]}
    result = {"cnn": scores(cnn["proba"], cnn["y"], cnn["source"]), "models": {}, "significance": [],
              "chosen": f"{CHOSEN}/probe", "target_precision": TARGET_PRECISION}
    for name in MODELS:
        result["models"][name], tests, extra = evaluate(name, cnn)
        result["significance"] += tests
        result["models"][name].update(extra)
    result["cnn_ece"] = ece(cnn["proba"], cnn["y"])
    write("main_model.json", result)
    fig_main(result)
    for t in result["significance"]:
        print(f"[main] {t['a']:28s} vs CNN {t['subset']:8s} {t['only_a_right']:5d}/{t['only_b_right']:<5d} "
              f"p = {t['p_value']:.3g}")
    print(f"[main] threshold {result['models'][CHOSEN]['confident']}, ECE probe "
          f"{result['models'][CHOSEN]['probe_ece']} vs CNN {result['cnn_ece']}", flush=True)
    return result


if __name__ == "__main__":
    run()
