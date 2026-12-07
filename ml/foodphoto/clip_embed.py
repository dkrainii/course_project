"""Step 3b. CLIP image embeddings of every photo, for the comparison with the trained CNN.

CLIP (Radford et al., 2021) is trained on 400 million image–caption pairs and maps images and text
into one vector space, so it can pick a dish by its *name* without any photos of that dish
("zero-shot"). This step only runs the image encoder over the same train / val / test photos as
train.py (GPU, Colab) and stores the L2-normalised vectors, plus the text vectors of the 108 class
names. Everything else is done locally from these files by clip_analyze.py:

* zero-shot: cosine similarity of a photo to "a photo of {dish}, a type of food.";
* linear probe: a softmax classifier trained on the CLIP vectors of the training photos;
* hybrid: the CNN where it is confident, CLIP elsewhere.

Writes RUNS_DIR/<model>/{train,val,test}.npz (embeddings float16, targets, paths, sources) and
text.npz (class-name vectors); `--splits val test` skips the training photos, which only the
linear probe needs. A split that is already written is skipped, so an interrupted
session resumes.

    pip install open_clip_torch
    python -m ml.foodphoto.clip_embed --model clip_b16
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .train import ImageList, class_names, read_index

# name -> (open_clip architecture, pretrained weights). The original OpenAI CLIP (400M pairs) and
# newer image-text models trained on larger, filtered web data with the same idea:
# SigLIP 2 (Google, WebLI, sigmoid loss), DFN-5B (Apple, data filtering network), MetaCLIP 2
# (Meta, worldwide multilingual captions) and MobileCLIP2 (Apple, small image encoder).
MODELS = {
    "clip_b32": ("ViT-B-32", "openai"),
    "clip_b16": ("ViT-B-16", "openai"),
    "clip_l14": ("ViT-L-14", "openai"),
    "siglip2_b16": ("ViT-B-16-SigLIP2", "webli"),
    "siglip2_so400m": ("ViT-SO400M-14-SigLIP2", "webli"),
    "dfn5b_h14": ("ViT-H-14-quickgelu", "dfn5b"),
    "metaclip2_h14": ("ViT-H-14-worldwide-quickgelu", "metaclip2_worldwide"),
    "mobileclip2_s2": ("MobileCLIP2-S2", "dfndr2b"),
}
TEMPLATE = "a photo of {}, a type of food."  # the Food-101 prompt of the CLIP paper
# Class labels as CLIP should read them: Food-101 labels with spaces, Ukrainian dishes with a gloss
# (a transliterated name alone is rare in English captions).
DISPLAY_NAMES = {
    "borscht": "Ukrainian borscht",
    "deruny": "deruny, Ukrainian potato pancakes",
    "holubtsi": "holubtsi, Ukrainian stuffed cabbage rolls",
    "olivier_salad": "Olivier salad",
    "paska": "paska, Ukrainian Easter bread",
    "shashlik": "shashlik",
    "varenyky": "varenyky, Ukrainian dumplings",
}
SPLITS = ("train", "val", "test")


def display_name(label: str) -> str:
    return DISPLAY_NAMES.get(label, label.replace("_", " "))


def load_model(name: str, device: torch.device):
    import open_clip

    arch, weights = MODELS[name]
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=weights, device=device)
    return model.eval(), preprocess, open_clip.get_tokenizer(arch)


def load_tower(name: str, part: str, dtype: torch.dtype = torch.float32,
               embeddings_dtype: torch.dtype | None = None):
    """Only the text model (part="text") or only the image encoder (part="visual") on the CPU.

    The large models do not fit in a laptop's memory whole (MetaCLIP 2 H/14 has 1.9 billion
    parameters), so the model is built without memory ("meta" device) and only the tensors of one
    part are read from the checkpoint, straight into the model. Returns the model with .visual removed, or the image encoder.
    With embeddings_dtype, the word-embedding table (most of a multilingual text model, but only
    a lookup) is stored in that type and everything that computes stays in `dtype`.
    """
    import open_clip
    from open_clip.pretrained import download_pretrained, get_pretrained_cfg

    arch, weights = MODELS[name]
    model = open_clip.create_model(arch, pretrained=None, load_weights=False, device="meta")
    path = download_pretrained(get_pretrained_cfg(arch, weights))
    if part == "visual":
        module, keep = model.visual, lambda k: k.startswith("visual.")
    else:
        mask = getattr(model, "attn_mask", None)  # a non-persistent buffer, not in the checkpoint
        model.visual = None
        module, keep = model, lambda k: not k.startswith("visual.")
    def type_of(key: str) -> torch.dtype:
        return embeddings_dtype if embeddings_dtype and "token_embedding" in key else dtype

    if str(path).endswith(".safetensors"):
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            state = {k: f.get_tensor(k).to(type_of(k)) for k in f.keys() if keep(k)}
    else:
        full = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        state = {k: v.to(type_of(k)) for k, v in full.get("state_dict", full).items() if keep(k)}
        del full
    if part == "visual":
        state = {k.removeprefix("visual."): v for k, v in state.items()}
    module.load_state_dict(state, strict=True, assign=True)  # the read tensors become the weights: one copy
    if part != "visual" and mask is not None:
        n = mask.shape[0]
        module.attn_mask = torch.full((n, n), float("-inf")).triu_(1)
    return module.eval()


@torch.no_grad()
def encode_text(model, tokenizer, texts: list[str], device: torch.device) -> np.ndarray:
    out = []
    for i in range(0, len(texts), 64):
        tokens = tokenizer(texts[i:i + 64]).to(device)
        vec = model.encode_text(tokens).float()
        out.append(torch.nn.functional.normalize(vec, dim=-1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def encode_images(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    out = []
    for i, (images, _) in enumerate(loader):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            vec = model.encode_image(images.to(device, non_blocking=True))
        out.append(torch.nn.functional.normalize(vec.float(), dim=-1).cpu().numpy().astype(np.float16))
        if i % 50 == 0:
            print(f"[clip] {i}/{len(loader)} batches", flush=True)
    return np.concatenate(out)


def embed(name: str, workers: int = 2, batch_size: int = 256, device_name: str | None = None,
          splits: tuple[str, ...] = SPLITS) -> None:
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = config.RUNS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    rows = {split: read_index(split) for split in SPLITS}
    classes = class_names(rows["train"])
    for split in ("val", "test"):  # same rule as train.py: only classes that have training photos
        rows[split] = [r for r in rows[split] if r["label"] in classes]
    model, preprocess, tokenizer = load_model(name, device)

    prompts = [TEMPLATE.format(display_name(c)) for c in classes]
    np.savez_compressed(out / "text.npz", classes=np.array(classes), prompts=np.array(prompts),
                        embeddings=encode_text(model, tokenizer, prompts, device).astype(np.float16))
    (out / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=1), encoding="utf-8")

    for split in splits:
        path = out / f"{split}.npz"
        if path.exists():
            print(f"[clip] {name} {split}: already done", flush=True)
            continue
        dataset = ImageList(rows[split], classes, preprocess)
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=device.type == "cuda")
        start = time.time()
        vectors = encode_images(model, loader, device)
        print(f"[clip] {name} {split}: {len(dataset)} photos in {time.time() - start:.0f} s", flush=True)
        tmp = out / f"{split}.tmp.npz"  # written fully before it gets its final name
        np.savez_compressed(tmp, embeddings=vectors, targets=np.array(dataset.targets, dtype=np.int16),
                            paths=np.array([r["path"] for r in rows[split]]),
                            sources=np.array([r["source"] for r in rows[split]]))
        tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS),
                        help="train is only needed for the linear probe")
    args = parser.parse_args()
    embed(args.model, workers=args.workers, batch_size=args.batch_size, device_name=args.device,
          splits=tuple(args.splits))
