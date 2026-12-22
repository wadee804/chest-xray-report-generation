# Cross-Modal Alignment for Radiology Report Generation from Chest X-Rays

Swin Transformer encoder + DistilGPT-2 decoder with a **duplicate-aware contrastive cross-modal alignment** loss, trained and evaluated on **IU X-Ray**.

```
X-ray (frontal + lateral) -> CLAHE -> Swin-T -> projection + view embedding -> DistilGPT-2 (cross-attention) -> findings report
                                                    \-> image head --\
                                    report -> GPT-2 text-only pass -> text head -> duplicate-aware contrastive loss
Loss: L = L_CE + lambda * L_align
```

![Architecture](figures/block_diagram.png)

## Repository structure
```
src/
  preprocessing.py  CLAHE, augmentation, report cleaning
  dataset.py        XML parsing, image-report pairing, 80/10/10 study-level split, Dataset/DataLoader
  alignment.py      duplicate-aware contrastive alignment module (proposed)
  model.py          encoder (Swin-T / ResNet-50), projection, GPT-2 with cross-attention, greedy decoding
  train.py          training/validation loop, mixed precision, checkpoint + resume, test evaluation
  checkpoint.py     safe two-slot checkpoints on Google Drive, pause and resume
  session.py        experiment list and shared paths for the notebooks
  evaluate.py       BLEU-1..4, ROUGE-1/2/L, paired bootstrap + Wilcoxon tests, LaTeX tables
  explain.py        cross-attention maps and Grad-CAM
  figures.py        data summary grid, dataset stats, training curves, block diagram
  inference.py      generate a report for new images
notebooks/          Part1_prepare_data, Part2_train, Part3_results (run in this order)
paper/main.tex, paper/references.bib   IEEE two-column paper (IEEEtran)
docs/               project orientation and Task 1 (problem formulation + literature matrix)
weights/            trained checkpoints (not in git; see download link below)
figures/            generated figures
```

## Experiments
| Run | Encoder | lambda | Views | Role |
|---|---|---|---|---|
| M1_resnet50_baseline | ResNet-50 | 0 | 2 | Baseline |
| M2_swin_noalign | Swin-T | 0 | 2 | Proposed without alignment |
| M3_swin_align | Swin-T | 0.5 | 2 | Proposed full model |
| A1 / A2 | Swin-T | 0.1 / 1.0 | 2 | Ablation: alignment weight |
| A3 | Swin-T | 0.5 | 1 | Ablation: number of views |

## How to reproduce (Google Colab, free T4 GPU)
1. 1. Download this repository (green **Code** button, then **Download ZIP**), unzip it, and upload the folder to Google Drive as `MyDrive/AI_LAB_Project`. The notebooks download the dataset themselves. To skip training, download the trained models from the link under "Trained weights" into `AI_LAB_Project/weights/`.
2. `notebooks/Part1_prepare_data.ipynb` (CPU runtime, once): downloads IU X-Ray, preprocesses it, makes the split and saves it all to Drive.
3. `notebooks/Part2_train.ipynb` (T4 GPU, repeat until finished): continues the first unfinished model, saves to Drive every few minutes, and disconnects after about 40 minutes.
4. `notebooks/Part3_results.ipynb` (CPU runtime): result tables, significance tests and figures.

Inference on new images:
```bash
python src/inference.py --ckpt weights/M3_swin_align.pt --images frontal.png lateral.png
```

Dependencies are listed in `requirements.txt`. Library versions are pinned for transformers and timm.

## Dataset and licence
IU X-Ray / Indiana University Chest X-ray Collection (Demner-Fushman et al., JAMIA 2016), downloaded from https://openi.nlm.nih.gov. It is licensed **CC BY-NC-ND 4.0**, so the images are **not** included in this repository.

## Trained weights
Checkpoints are too large for GitHub. Download them here: **(https://drive.google.com/drive/folders/1zgkBe7RzUYG8_rPBLpUBcz9YcLRMtX9D?usp=sharing)**
Checkpoints are too large for GitHub. Download them here: ****

## Results
Test set: 334 studies. Each model was trained once (seed 42).

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | Distinct reports |
|---|---|---|---|---|---|---|---|---|
| M1 ResNet-50 baseline | 0.3202 | 0.1919 | 0.1339 | 0.0976 | 0.3565 | 0.1340 | 0.2667 | 14 |
| M2 Swin, no alignment | 0.3966 | 0.2534 | 0.1741 | 0.1225 | 0.4528 | 0.1854 | 0.3277 | 1 |
| M3 Swin + alignment | 0.4042 | 0.2619 | 0.1814 | 0.1292 | 0.4271 | 0.1807 | 0.3174 | 38 |
| A1 lambda = 0.1 | 0.4085 | 0.2590 | 0.1780 | 0.1252 | 0.4099 | 0.1645 | 0.2939 | - |
| A2 lambda = 1.0 | 0.3114 | 0.1954 | 0.1338 | 0.0940 | 0.3861 | 0.1534 | 0.2877 | - |
| A3 single view | 0.3330 | 0.2090 | 0.1418 | 0.0974 | 0.4066 | 0.1591 | 0.3000 | - |

- M3 vs M2 is **not** statistically significant (BLEU-4: p = 0.26, paired bootstrap).
- M2 generates the same normal report for every test study, so its scores do not show image understanding.
- The models miss abnormal findings in the inspected examples. Research use only, not for clinical use.

## Paper
Source: `paper/main.tex` (IEEEtran, compile with pdfLaTeX). The paper figures that contain modified X-ray images are not in this repository because the dataset licence (CC BY-NC-ND) does not allow sharing modified images. `notebooks/Part1_prepare_data.ipynb` and `notebooks/Part3_results.ipynb` recreate them.

## Author
Waleed Arshad, Department of Electrical Engineering, COMSATS University Islamabad, Lahore Campus
