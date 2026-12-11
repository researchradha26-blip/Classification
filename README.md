# From Plasma-Cell Segmentation to Cell-Type Classification

Code, data splits and results for the paper:

> **From Plasma-Cell Segmentation to Cell-Type Classification: A Multi-Seed Benchmark of Foundation-Model Features and a Cross-Laboratory Pipeline Study in Multiple Myeloma Microscopy.** *[Authors]*, *[Journal, year]* (under review).

The study has three experiments:

1. **Cell-type classification**: six classifiers trained with three seeds each on the 21-class Bone Marrow Cytomorphology dataset (171,374 single-cell images). The six are ResNet-50, ViT-S/16 (ImageNet), a frozen DINOv2 ViT-S/14 with a tuned linear probe, a fine-tuned DINOv2 ViT-S/14, and two ResNet-50 + DINOv2 hybrids (one fused by concatenation, one by bidirectional cross-attention).
2. **Cross-laboratory test**: plasma-cell recall on the 2,632 annotated cells of SegPC-2021 (different laboratory, stain and cameras). Crop context, Reinhard stain normalisation and camera are the experimental factors.
3. **Segment-then-classify pipeline**: the segmenter from our earlier paper finds cells on the 200 SegPC validation images, then the classifiers label them.

The segmentation stage comes from our earlier work: *Foundation-model feature fusion for camera-robust plasma-cell segmentation in multiple myeloma microscopy* (under review).

---

## Repository contents

```
.
├── README.md                          this file
├── requirements.txt                   package versions
├── .gitignore
├── notebooks/
│   ├── paper2_classification_pipeline.ipynb   all three experiments (training, external test, pipeline, report)
│   └── paper1_retrain_segmenter_768.ipynb     retrains the segmenter checkpoint used by Experiment 3
├── splits/                            exact image lists (by file name) used in the paper
│   ├── test.csv                       fixed test split, 25,704 images (same for every model and seed)
│   ├── seed{0,1,2}_train.csv          training set per seed, 41,137 images (≤ 3,000 per class)
│   └── seed{0,1,2}_select.csv         selection set per seed, 4,206 images (≤ 300 per class)
├── results/
│   ├── classification/                Experiment 1
│   │   ├── metrics_per_run.csv        test metrics of all 18 runs (6 models × 3 seeds)
│   │   ├── summary_mean_sd_3seeds.csv mean ± SD over seeds (Table 2 of the paper)
│   │   ├── selection_scores.csv       selection-set macro-F1 used to choose the proposed model
│   │   ├── paired_tests_seed0.csv     bootstrap + McNemar tests vs the proposed model (Table 3)
│   │   ├── per_class_f1_seed0.csv     per-class F1 (Suppl. Table S2)
│   │   ├── efficiency_seed0.csv       parameters, GFLOPs, latency (Table 4)
│   │   ├── linear_probe_grid.csv      DINOv2 linear-probe grid, 3 seeds (Suppl. Table S3)
│   │   ├── class_counts.csv           class counts and split sizes (Suppl. Table S1)
│   │   └── seed0_runs/<model>__s0/    per-run files: metrics, training history, per-class scores,
│   │                                  confusion matrix, test probabilities, selection predictions
│   ├── external_seed0/                Experiment 2 (seed-0 models): recall per model/context/normalisation/camera
│   ├── pipeline_seed0/                Experiment 3 (seed-0 models): detection and end-to-end recall, verifier F1
│   ├── crop_scale/                    crop-scale measurement and Reinhard target colour statistics
│   └── logs/session3_training_log.txt training log of the final session (repeated JPEG warnings removed)
└── figures/                           figures used in the paper and supplement
```

Model checkpoints (`final_ema_fp16.pt`, about 1.1 GB for 18 runs) are **not** stored in Git. *[Link to a GitHub Release / Zenodo / Kaggle dataset to be added.]*

---

## Data

| Dataset | Use | Source |
|---|---|---|
| Bone Marrow Cytomorphology (Matek et al., 2021) | training and in-distribution test | TCIA, DOI [10.7937/TCIA.AXH3-T579](https://doi.org/10.7937/TCIA.AXH3-T579); Kaggle mirror used in our runs: `andrewmvd/bone-marrow-cell-classification` |
| SegPC-2021 (Gupta et al., 2023) | external test (train + validation splits), pipeline (validation split) | IEEE DataPort, DOI [10.21227/7np1-2q42](https://doi.org/10.21227/7np1-2q42) |

Both datasets are public and de-identified. Please cite the original papers and follow their licences. The data are not redistributed here; the files in `splits/` list image **names** only.

---

## Software versions

Tested on Kaggle notebooks with one **NVIDIA T4 (16 GB)** GPU:

| Package | Version |
|---|---|
| PyTorch | 2.11.0 (+cu130) |
| timm | 1.0.30 |
| others | Kaggle Python image (December 2026) |

Pretrained weights are downloaded by timm from the Hugging Face Hub:
`resnet50.a1_in1k`, `vit_small_patch16_224.augreg_in21k_ft_in1k`, `vit_small_patch14_dinov2.lvd142m`.

Runs made with the current notebook write a `versions.json` (Python, CUDA, GPU and the version of every package used) into the results bundle. See `requirements.txt` for running outside Kaggle.

---

## How to run (Kaggle)

All settings are in the **first cell** of `paper2_classification_pipeline.ipynb`, as environment variables.

### 1. Set up the notebook
1. Kaggle → *Create* → *New Notebook* → *File* → *Import Notebook* → `notebooks/paper2_classification_pipeline.ipynb`.
2. *Settings*: **Accelerator = GPU T4**, **Internet = On** (pretrained weights are downloaded once).
3. *Add Input*:
   - the Bone Marrow Cytomorphology dataset (e.g. `andrewmvd/bone-marrow-cell-classification`)
   - SegPC-2021
   - for Experiment 3 only: the segmenter checkpoint `final_ema_fp16.pt` (see step 4)

### 2. Smoke test (about 10 minutes)
Set `P2_DEBUG = "1"`, then *Save Version → Save & Run All*. This uses a small subset and one epoch, and checks paths, downloads and every stage.

### 3. Full run
Training all 18 runs takes about 18 h on a T4 (about 6 h per seed), more than Kaggle's 12-hour session limit, so split it across sessions. Finished runs are never retrained, and each session imports the previous one's output.

| Session | Settings | What it does |
|---|---|---|
| A | `P2_SEEDS = "0,1"`, `P2_IMPORT = ""` | trains seeds 0 and 1 |
| B | `P2_SEEDS = "0,1,2"`, `P2_IMPORT = "<output of A>"` | trains seed 2 |
| C (evaluation) | `P2_SEEDS = "0,1,2"`, `P2_IMPORT = "<output of B>"` | external test, pipeline, report (0 runs to train) |

Notes:
- `P2_TIME_BUDGET_H = "10.0"` stops the notebook from **starting** a training run that would end too late, so evaluation and the results bundle always finish within the session. Runs that are skipped are listed in the log and trained in the next session.
- **Importing:** attach the previous session as *Add Input → Your Work → Notebooks*. If that version timed out, Kaggle may not offer it; then download its `p2/runs/` folder, upload it as a Dataset in **.zip** format (not .rar), and point `P2_IMPORT` at it. The log must show `imported N finished runs`; the notebook stops with an error if `P2_IMPORT` is set but nothing is found.
- Use **"Save & Run All"**, not interactive runs: only saved versions keep their output.

### 4. Segmenter checkpoint (Experiment 3)
Experiment 3 needs the paper-1 segmenter trained on the **official SegPC training split only**:
1. Run `notebooks/paper1_retrain_segmenter_768.ipynb` on Kaggle (GPU T4, SegPC attached, about 2 h). It writes `segpc_768/runs/official__attunet_dino_ms__s1/final_ema_fp16.pt`.
2. Attach it to the paper-2 notebook and set:
   ```python
   os.environ["P2_SEG_CKPT"] = "/kaggle/input/<...>/final_ema_fp16.pt"   # find it with: !find /kaggle/input -name "*.pt"
   os.environ["P2_SEG_IMG"]  = "768"
   ```
   Never use a `full__…` checkpoint: it was trained on the validation images that Experiment 3 evaluates on.

### Main settings

| Variable | Default | Meaning |
|---|---|---|
| `P2_DEBUG` | `"0"` | `"1"` = smoke test on a small subset |
| `P2_VARIANTS` | all six | `resnet50, vit_in, dino_lp, dino_ft, hyb_cat, hyb_xattn` |
| `P2_SEEDS` | `"0,1"` | training seeds to run |
| `P2_EPOCHS` / `P2_BS` / `P2_CAP` | `15` / `64` / `3000` | epochs, batch size, max training images per class |
| `P2_STAGES` | `train,external,pipeline,report` | stages to run |
| `P2_IMPORT` | `""` | folder with finished runs from an earlier session |
| `P2_TIME_BUDGET_H` | `"10.0"` | latest time (hours) at which training may still end |
| `P2_SEG_CKPT` / `P2_SEG_IMG` | `""` / `768` | segmenter checkpoint and its input size |

### Outputs
Everything is written to `/kaggle/working/p2/` and zipped into `p2_results_bundle_<timestamp>.zip`:
- `tables/`: all result tables (summary over seeds, per-class F1, paired tests, efficiency, external test, pipeline)
- `figures/`: confusion matrix, training curves, SegPC crops, crop-scale check figure
- `runs/<model>__s<seed>/`: per-run metrics, history, predictions (checkpoints are kept in the Kaggle output only)
- `config.json`, `versions.json`, `matched_context.json`

---

## Reproducibility rules used in the paper
- The **test split is fixed** (seed 2026) and identical for all models and seeds (`splits/test.csv`).
- The **proposed model is chosen on the selection set** (highest mean selection macro-F1 over seeds), never on test results.
- No early stopping: the final EMA weights of every run are used.
- Every trained model is reported.
- On SegPC, only **recall** is reported: annotations cover plasma cells only, so precision cannot be determined (paper, Proposition 1).
- The external context 1.5 was fixed before any SegPC result was seen; other contexts and Reinhard normalisation are sensitivity analyses.

The splits can also be recomputed from the dataset: the notebook builds them from the file list sorted by path, with the rules above. `splits/` contains the result.

---

## Main results (test split, mean ± SD over 3 seeds)

| Model | Accuracy | Macro-F1 | Plasma-cell F1 | Selection macro-F1 |
|---|---|---|---|---|
| ResNet-50 | 0.842 ± 0.001 | 0.660 ± 0.008 | 0.883 ± 0.003 | 0.703 ± 0.036 |
| ViT-S/16 (ImageNet) | 0.857 ± 0.002 | 0.729 ± 0.005 | 0.906 ± 0.003 | 0.748 ± 0.023 |
| DINOv2 linear probe | 0.704 ± 0.001 | 0.519 ± 0.007 | 0.728 ± 0.011 | 0.552 ± 0.015 |
| **DINOv2 fine-tuned (proposed)** | **0.860 ± 0.001** | 0.721 ± 0.011 | 0.910 ± 0.004 | **0.767 ± 0.005** |
| Hybrid, concatenation | 0.858 ± 0.001 | 0.721 ± 0.004 | 0.914 ± 0.007 | 0.766 ± 0.011 |
| Hybrid, cross-attention | 0.857 ± 0.002 | 0.699 ± 0.008 | 0.911 ± 0.004 | 0.734 ± 0.010 |

SegPC plasma-cell recall (context 1.5, no normalisation, seed-0 models): DINOv2 fine-tuned 0.445 (Nikon 0.919, Olympus 0.404); ResNet-50 0.118. Pipeline end-to-end recall with DINOv2: 0.385.

> **Note:** `external_seed0/` and `pipeline_seed0/` hold results for the seed-0 model of each architecture, as reported in the current manuscript. The 3-seed evaluation (session C) adds `results/external/` and `results/pipeline/`; update this note when those are added.

---

## Citation
```bibtex
@article{paper2,
  title   = {From Plasma-Cell Segmentation to Cell-Type Classification: A Multi-Seed Benchmark of Foundation-Model Features and a Cross-Laboratory Pipeline Study in Multiple Myeloma Microscopy},
  author  = {[Authors]},
  journal = {[Journal]},
  year    = {[Year]}
}
```
Please also cite the datasets: Matek et al., *Blood* 138(20):1917–1927, 2021, and Gupta et al., *Medical Image Analysis* 83:102677, 2023.

## Licence
*[Choose a licence, e.g. MIT for the code. The datasets keep their own licences: CC BY 4.0 for Bone Marrow Cytomorphology, and SegPC-2021's terms on IEEE DataPort.]*
