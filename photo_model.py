"""The dish-recognition model inside the web app.

An exporter writes model.onnx (photo in, class probabilities out) and meta.json (class order,
preprocessing, confidence threshold) to a folder; this module loads them with onnxruntime and
registers one callable with `ml_inference`: "photo bytes, k → the k most likely dishes with
their probabilities". Two exporters write this format:

* `ml/foodphoto/export_siglip.py` → `instance/models/foodphoto/` (the default): the SigLIP 2
  B/16 image encoder with a classifier trained on our photos;
* `ml/foodphoto/export.py` → `instance/models/foodphoto_cnn/`: our EfficientNet-B0.

The folder is chosen by the PHOTO_MODEL_DIR setting or environment variable.

The preprocessing repeats the evaluation transform of the model with PIL and numpy (no PyTorch
in the web app): turn by EXIF, RGB, then as meta.json says, either shorter side to `resize` and
a centre crop (the CNN, bilinear) or the whole photo squashed to a square (SigLIP 2, bicubic);
then mean/std. The exporters check that both give the same answers.

onnxruntime is imported lazily: without it, or without the exported files, the app runs as
before and the photo sheet says recognition is not available yet.
"""
from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import ml_inference

logger = logging.getLogger(__name__)

THREADS = 2  # per request; the server answers several users at once
RESAMPLE = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC}


class FoodPhotoModel:
    def __init__(self, directory: Path):
        import onnxruntime as ort  # optional dependency, see requirements.txt

        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        self.classes: list[str] = meta["classes"]
        spec = meta["input"]
        self.resize, self.crop = int(spec["resize"]), int(spec["crop"])
        self.squash = spec.get("resize_mode", "shortest") == "squash"
        self.resample = RESAMPLE[spec.get("interpolation", "bilinear")]
        self.mean = np.array(spec["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(spec["std"], dtype=np.float32).reshape(3, 1, 1)
        self.confident = float(meta.get("confident", 1.0))
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        self.session = ort.InferenceSession(str(directory / meta["file"]), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        n_out = self.session.get_outputs()[0].shape[-1]
        if n_out != len(self.classes):
            raise ValueError(f"model has {n_out} outputs but meta.json lists {len(self.classes)} classes")

    def preprocess(self, image: bytes) -> np.ndarray:
        try:
            return self._preprocess(image)
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:  # not an image / broken / huge
            raise ValueError(f"cannot read the photo: {exc}") from exc

    def _preprocess(self, image: bytes) -> np.ndarray:
        with Image.open(io.BytesIO(image)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            if self.squash:  # open_clip resize_mode="squash": the whole photo, aspect not kept
                img = img.resize((self.crop, self.crop), self.resample)
                pixels = np.asarray(img, dtype=np.float32) / 255.0
                return ((pixels.transpose(2, 0, 1) - self.mean) / self.std)[None]
            w, h = img.size
            # torchvision.transforms.Resize(int): shorter side → resize, the other side truncated
            if w <= h:
                size = (self.resize, int(self.resize * h / w))
            else:
                size = (int(self.resize * w / h), self.resize)
            img = img.resize(size, self.resample)
            w, h = img.size
            left, top = int(round((w - self.crop) / 2.0)), int(round((h - self.crop) / 2.0))
            img = img.crop((left, top, left + self.crop, top + self.crop))
            pixels = np.asarray(img, dtype=np.float32) / 255.0
        return ((pixels.transpose(2, 0, 1) - self.mean) / self.std)[None]

    def probabilities(self, image: bytes) -> np.ndarray:
        return self.session.run(None, {self.input_name: self.preprocess(image)})[0][0]

    def __call__(self, image: bytes, top_k: int) -> list[tuple[str, float]]:
        proba = self.probabilities(image)
        best = np.argsort(-proba)[:top_k]
        return [(self.classes[i], float(proba[i])) for i in best]


def default_directory(app) -> Path:
    return Path(app.instance_path) / "models" / "foodphoto"


def load_photo_model(app) -> bool:
    """Register the exported model if it is there.

    Config PHOTO_MODEL_DIR (or the environment variable): a path, or None to skip.
    """
    directory = app.config.get("PHOTO_MODEL_DIR", os.environ.get("PHOTO_MODEL_DIR") or default_directory(app))
    if not directory:
        return False
    directory = Path(directory)
    if not (directory / "meta.json").is_file():
        logger.info("Dish photo model not found in %s; photo recognition is off.", directory)
        return False
    try:
        model = FoodPhotoModel(directory)
    except ImportError:
        logger.warning("onnxruntime is not installed; the dish photo model in %s is not used.", directory)
        return False
    except (OSError, KeyError, ValueError) as exc:
        logger.warning("Could not load the dish photo model from %s: %s", directory, exc)
        return False
    ml_inference.register_photo_model(model)
    logger.info("Dish photo model loaded from %s (%d classes).", directory, len(model.classes))
    return True
