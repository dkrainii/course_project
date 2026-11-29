# Kolos ML experiments

Training code for the models behind `ml_inference.py`. It lives apart from the web app: the app
never imports this package, it only loads the exported model.

```
ml/
  requirements.txt      training-only dependencies (pinned to the versions of the reported runs)
  plotting.py           one look for every figure
  nutriscore/           Nutri-Score grade (A–E) from nutrition per 100 g
  data/                 datasets and caches      — not in git
  models/               trained weights          — not in git
  reports/nutriscore/   experiment log (README.md, in Ukrainian), figures/, results/*.json
```

## Nutri-Score classifier

Data: the Open Food Facts CSV export (≈1.5 GB gzipped, ODbL licence).

```bash
pip install -r ml/requirements.txt
curl -L -C - -o ml/data/raw/en.openfoodfacts.org.products.csv.gz \
     https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz

python -m ml.nutriscore.extract       # 1. dump → graded products (Parquet)            ~2 min
python -m ml.nutriscore.prepare       # 2. cleaning + fixed train/val/test split      ~20 s
python -m ml.nutriscore.eda           # 3. figures 01–08, results/eda_stats.json      ~1 min
python -m ml.nutriscore.train         # 4. tune, fit and compare the models           the long step
python -m ml.nutriscore.formula       #    official Nutri-Score formula as a reference
python -m ml.nutriscore.experiments   # 5. feature ablation, learning curves
python -m ml.nutriscore.analyze       # 6. figures 09–18, SHAP, calibration, error analysis
python -m ml.nutriscore.export        # 7. compact models for the web app → instance/models/nutriscore/
```

The web app (`score_model.py`) loads the exported models at start-up if they are in
`instance/models/nutriscore/` and LightGBM is installed; otherwise it shows only the grades Open
Food Facts publishes. The exported files are not in git (`instance/` is ignored): run step 7
after cloning, or copy the folder.

## Dish recognition from a photo (`foodphoto/`)

Transfer learning of ImageNet-pretrained CNNs (EfficientNet-B0, MobileNetV3-Large) on Food-101
(101 classes) plus Ukrainian dishes collected from Wikimedia Commons (free licences; authors and
licences in `reports/foodphoto/ua_sources.csv`). Training runs on a Google Colab GPU; collection,
analysis and export run locally.

```bash
python -m ml.foodphoto.commons --list          # 1. photos per Ukrainian dish on Commons
python -m ml.foodphoto.commons                 #    download them → ml/data/foodphoto/ua/
python -m ml.foodphoto.commons --sheets        #    contact sheets for the manual review → review.json
python -m ml.foodphoto.commons --apply-review  #    drop rejected photos
python -m ml.foodphoto.pack                    #    ua_photos.zip → upload to My Drive/Kolos/foodphoto/
# Colab: open ml/foodphoto/colab_train.ipynb, T4 GPU, Run all
#   2. colab_data.py → prepare.py: Food-101 download, resize, fixed train/val/test split
#      (cached on Drive as prepared.tar)
#   3. train.py: the four runs (resumable; checkpoints on Google Drive)
# runs/ from Google Drive → ml/models/foodphoto/ (best.pt is enough, last.pt is not needed)
python -m ml.foodphoto.analyze                 # 4. figures 01–11, results/*.json (CPU, ~1 min)
python -m ml.foodphoto.export                  # 5. ONNX model for the web app → instance/models/foodphoto/
# Colab: ml/foodphoto/colab_clip.ipynb, Run all → clip_*, siglip2_*, dfn5b_h14, metaclip2_h14,
#   mobileclip2_s2 folders from Drive → ml/models/foodphoto/ (image-text models, report section 10)
python -m ml.foodphoto.clip_analyze            # 6. CLIP vs the CNN (zero-shot, linear probe), figures 12–13
python -m ml.foodphoto.clip_open               #    open vocabulary: 4,380 FNDDS dishes, figure 14
python -m ml.foodphoto.clip_knn                #    a few photos per dish, figure 15
python -m ml.foodphoto.clip_models             #    eight models, Ukrainian names, CPU speed, figures 16–17
```

The large models (MetaCLIP 2 H/14 has 1.9 billion parameters) are read one part at a time
(`clip_embed.load_tower`); the weights are downloaded once (~16 GB for all eight; set
`HF_HUB_CACHE` to a disk with room).

The web app (`photo_model.py`) loads the exported model at start-up if it is in
`instance/models/foodphoto/` and onnxruntime is installed; each class stands for one built-in food
(`seed_foods.PHOTO_FOODS`, nutrition from USDA FNDDS). Like the Nutri-Score files, the export is not
in git: run step 5 after cloning, or copy the folder.

The write-up (in Ukrainian, a section of the thesis) is `reports/foodphoto/README.md`; the same
text as a Word file is `reports/foodphoto/foodphoto_report.docx`, built from it with
`node tools/md2docx.js ml/reports/foodphoto/README.md ml/reports/foodphoto/foodphoto_report.docx`
(needs `npm install docx`).

`python -m ml.foodphoto.train --run effb0_finetune --smoke` checks the whole path on a few
images on any machine. Own photos (`ml/data/foodphoto/ua_own/<dish>/`) go only to a separate
test set.

## Common

Run the commands from the repository root. Every step is deterministic (`config.SEED`); every
number quoted in the report is written to `reports/nutriscore/results/`, every figure to
`reports/nutriscore/figures/`. `python -m ml.nutriscore.train --quick` is a smoke test with two
trials per model.
