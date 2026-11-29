"""Step 4e. Newer image-text models against the original CLIP, without any training.

clip_embed.py also encodes the val / test photos with four newer models of the same kind: SigLIP 2
(Google, B/16 and So400m/14), DFN-5B H/14 (Apple), MetaCLIP 2 H/14 (Meta, captions in 300+
languages) and MobileCLIP2-S2 (Apple, made for phones). Each model is scored here by name only
(zero-shot), the way a dish without training photos would be recognised:

* the 108 class names in English (the prompts of clip_embed.py);
* the same 108 dishes by their Ukrainian catalogue names ("фото: вареники, страва."), which the
  app could use directly; only MetaCLIP 2 was trained on non-English captions;
* the open vocabulary of clip_open.py (4,380 FNDDS dishes), read from results/clip_open.json;
* single-photo CPU latency and size of each image encoder (the text side is precomputed).

Top-1 / top-3 with a bootstrap CI, exact McNemar against CLIP L/14 and against the CNN.

    python -m ml.foodphoto.clip_models   → results/clip_models.json, figures/16_clip_models.png
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time

import numpy as np
import torch
from matplotlib.ticker import FuncFormatter

from .. import plotting as P
from . import config
from .analyze import MAIN, SUBSETS, accuracy, load, mcnemar, num, write
from .clip_analyze import ALL_MODELS, BEST_CLIP, CLIP_LABELS, load_clip
from .clip_embed import MODELS, load_tower
from .clip_open import encode_texts

plt = P.plt

TEMPLATE_UK = "фото: {}, страва."
OPEN_VOCABULARY = "dishes"   # clip_open.py: FNDDS records that are dishes


def uk_names(classes: list[str]) -> list[str]:
    """The Ukrainian catalogue name each class is logged as (seed_foods UK_NAMES of PHOTO_FOODS)."""
    sys.path.insert(0, str(config.ML_ROOT.parent))
    from seed_foods import PHOTO_FOODS, UK_NAMES

    return [UK_NAMES[PHOTO_FOODS[c]].lower() for c in classes]


def uk_text(name: str, classes: list[str]) -> np.ndarray:
    path = config.RUNS_DIR / name / "text_uk.npz"
    prompts = [TEMPLATE_UK.format(n) for n in uk_names(classes)]
    if path.exists():
        cached = np.load(path)
        if [str(p) for p in cached["prompts"]] == prompts:
            return cached["embeddings"].astype(np.float32)
    vectors = encode_texts(name, prompts)
    np.savez_compressed(path, prompts=np.array(prompts), embeddings=vectors.astype(np.float16))
    print(f"[models] {name}: {len(prompts)} Ukrainian names encoded", flush=True)
    return vectors


def topk(sims: np.ndarray, y: np.ndarray, source: np.ndarray) -> tuple[dict, np.ndarray]:
    rank = np.argsort(-sims, axis=1)[:, :3]
    out = {}
    for subset in ("all", *SUBSETS):
        m = np.ones(len(y), bool) if subset == "all" else source == subset
        out[subset] = {"top1": accuracy(rank[m, 0] == y[m]), "top3": accuracy((rank[m] == y[m, None]).any(1))}
    return out, rank[:, 0] == y


def speed(models: list[str]) -> dict:
    """Single-photo CPU latency of each image encoder (and of the CNN), one session, 4 threads."""
    import open_clip

    from .train import build_model

    torch.set_num_threads(4)
    out = {"cpu": platform.processor() or platform.machine(), "threads": 4, "torch": torch.__version__}

    def timed(fn, x) -> dict:
        times = []
        with torch.inference_mode():
            for i in range(40):  # 5 warm-up runs, then 35 timed ones
                started = time.perf_counter()
                fn(x)
                if i >= 5:
                    times.append(time.perf_counter() - started)
        return {"latency_ms_median": round(float(np.median(times)) * 1000, 1),
                "latency_ms_p90": round(float(np.percentile(times, 90)) * 1000, 1)}

    ckpt = torch.load(config.RUNS_DIR / MAIN / "best.pt", map_location="cpu", weights_only=False)
    cnn = build_model(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    cnn.load_state_dict(ckpt["model"])
    params = sum(p.numel() for p in cnn.eval().parameters())
    out[MAIN] = {"params_m": round(params / 1e6, 1), "size_mb_fp32": round(params * 4 / 2**20, 1),
                 "image_size": 224, **timed(cnn, torch.randn(1, 3, 224, 224))}
    del cnn
    for name in models:
        visual = load_tower(name, "visual")
        params = sum(p.numel() for p in visual.parameters())
        size = open_clip.get_model_config(MODELS[name][0])["vision_cfg"]["image_size"]
        size = size if isinstance(size, int) else size[0]
        out[name] = {"params_m": round(params / 1e6, 1), "size_mb_fp32": round(params * 4 / 2**20, 1),
                     "image_size": size, **timed(visual, torch.randn(1, 3, size, size))}
        print(f"[models] speed {name}: {out[name]}", flush=True)
        del visual
    return out


def fig_models(result: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 1.4 + 0.75 * len(ALL_MODELS)), sharey=True)
    bars = [("english", P.ORANGE, "108 страв, англійські назви"),
            ("ukrainian", P.YELLOW, "108 страв, українські назви каталогу"),
            ("open", P.VIOLET, f"{P.thousands(result['open_vocabulary_size'])} страв FNDDS (відкритий словник)")]
    for ax, subset in zip(axes, SUBSETS):
        for i, name in enumerate(ALL_MODELS):
            for j, (key, color, label) in enumerate(bars):
                m = result["models"][name][key][subset]["top1"]
                y = i + (j - 1) * 0.26
                value, (low, high) = m["value"] * 100, (v * 100 for v in m["ci95"])
                ax.barh(y, value, height=0.24, color=color, label=label if i == 0 else None)
                ax.errorbar(value, y, xerr=[[value - low], [high - value]], color=P.INK, capsize=2, linewidth=0.8)
                ax.text(high + 0.8, y, num(value), va="center", fontsize=7.5)
        cnn = result["cnn"][subset]["top1"]["value"] * 100
        ax.axvline(cnn, color=P.BLUE, linewidth=1.2, linestyle="--", label="EfficientNet-B0 (наша модель, 108 страв)")
        P.horizontal_grid(ax)
        ax.set_xlim(0, 108)
        ax.set_title(SUBSETS[subset])
        ax.set_xlabel("Перша відповідь правильна, % тестових фото (без навчання на наших фото)")
    labels = [f"{CLIP_LABELS[n]}\n{num(result['speed'][n]['params_m'], 0)} млн, "
              f"{P.thousands(result['speed'][n]['latency_ms_median'])} мс" if "speed" in result else CLIP_LABELS[n]
              for n in ALL_MODELS]
    axes[0].set_yticks(range(len(ALL_MODELS)), labels)
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    P.save(fig, config.FIGURES_DIR / "16_clip_models.png")


# the three largest models sit close together in the upper right corner
LABEL_OFFSETS = {"siglip2_so400m": (-45, -2, "right"), "dfn5b_h14": (40, 8, "left"), "metaclip2_h14": (40, -14, "left")}


def fig_speed(result: dict) -> None:
    sp = result["speed"]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    points = [(MAIN, result["cnn"]["all"]["top1"]["value"], "EfficientNet-B0 (навчена на наших фото)", P.BLUE)]
    points += [(n, result["models"][n]["english"]["all"]["top1"]["value"], CLIP_LABELS[n],
                P.ORANGE if n.startswith("clip_") else P.VIOLET) for n in ALL_MODELS]
    for model, acc, label, color in points:
        x = sp[model]["latency_ms_median"]
        ax.scatter(x, acc * 100, s=max(sp[model]["size_mb_fp32"], 15) * 0.6, color=color, alpha=0.8)
        dx, dy, ha = LABEL_OFFSETS.get(model, (9, -3, "left"))
        ax.annotate(f"{label}, {num(sp[model]['params_m'], 0)} млн", (x, acc * 100), textcoords="offset points",
                    xytext=(dx, dy), fontsize=8, ha=ha,
                    arrowprops={"arrowstyle": "-", "color": P.MUTED, "linewidth": 0.6} if model in LABEL_OFFSETS else None)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(f"Час обробки одного фото на CPU, мс (медіана, {sp['threads']} потоки; шкала логарифмічна)")
    ax.set_ylabel("Top-1 на всіх тестових фото, 108 страв, %")
    ax.set_title("Точність без навчання проти швидкості (розмір кола ∝ розмір моделі)")
    xs = [sp[m]["latency_ms_median"] for m, *_ in points]
    ax.set_xlim(min(xs) / 1.6, max(xs) * 5)
    P.save(fig, config.FIGURES_DIR / "17_clip_models_speed.png")


def run(measure_speed: bool = True) -> dict:
    P.apply_style()
    config.ensure_dirs()
    cnn = load(MAIN)
    test = cnn["test"]
    y, source = test["y"], test["source"]
    opened = json.loads((config.RESULTS_DIR / "clip_open.json").read_text(encoding="utf-8"))
    models, right = {}, {}
    for name in ALL_MODELS:
        c = load_clip(name)
        assert (c["test"]["path"] == test["path"]).all() and c["classes"] == cnn["classes"], name
        x = c["test"]["x"]
        english, right[name] = topk(x @ c["text"].T, y, source)
        ukrainian, right[f"{name}/uk"] = topk(x @ uk_text(name, c["classes"]).T, y, source)
        o = opened[name]
        models[name] = {"english": english, "ukrainian": ukrainian,
                        "open": {s: {"top1": o[s][f"{OPEN_VOCABULARY}_top1"], "top3": o[s][f"{OPEN_VOCABULARY}_top3"]}
                                 for s in ("all", *SUBSETS)}}
        print(f"[models] {name:15s} " + "  ".join(
            f"{s} en {english[s]['top1']['value']:.3f} uk {ukrainian[s]['top1']['value']:.3f} "
            f"open {models[name]['open'][s]['top1']['value']:.3f}" for s in SUBSETS), flush=True)
    cnn_right = test["pred"] == y
    tests = []
    for name in ALL_MODELS:
        for subset in SUBSETS:
            m = source == subset
            tests.append({"a": name, "b": MAIN, "subset": subset, **mcnemar(right[name][m], cnn_right[m])})
            if name != BEST_CLIP:
                tests.append({"a": name, "b": BEST_CLIP, "subset": subset, **mcnemar(right[name][m], right[BEST_CLIP][m])})
            tests.append({"a": f"{name}/uk", "b": name, "subset": subset,
                          **mcnemar(right[f"{name}/uk"][m], right[name][m])})
    result = {"models": models, "significance": tests,
              "cnn": topk(test["proba"], y, source)[0],
              "open_vocabulary_size": opened[BEST_CLIP]["vocabulary"][OPEN_VOCABULARY],
              "prompt_uk": TEMPLATE_UK,
              "uk_names": dict(zip(cnn["classes"], uk_names(cnn["classes"])))}
    if measure_speed:
        result["speed"] = speed(ALL_MODELS)
    write("clip_models.json", result)
    fig_models(result)
    if measure_speed:
        fig_speed(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-speed", action="store_true", help="skip the CPU latency measurement")
    run(measure_speed=not parser.parse_args().no_speed)
