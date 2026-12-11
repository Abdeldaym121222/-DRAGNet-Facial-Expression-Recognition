[README.md](https://github.com/user-attachments/files/36221020/README.md)
# -DRAGNet-Facial-Expression-Recognition
Research Paper
# DRAG-Net: Hybrid Attention and Grid-Graph Learning with Multi-Scale Feature Fusion for In-the-Wild Facial Expression Recognition

Official code for the paper:

> M. A. Abdeldayem, H. F. A. Hamed, and A. M. Nagy. *Hybrid Attention and Grid-Graph Learning with Multi-Scale Feature Fusion for In-the-Wild Facial Expression Recognition.* Submitted to *Scientific Reports* (2026).

DRAG-Net is a compact facial expression recognition (FER) network. It refines the final 7 × 7 feature map of an ImageNet-pre-trained DenseNet-121 with two parallel branches, and then uses attention pooling instead of global average pooling. The model has **11.32 M parameters**, needs **3.23 GFLOPs** per 224 × 224 image, and runs in **27.52 ms** per image on an NVIDIA RTX 3060.

![DRAG-Net architecture](figures/Figure2_DRAGNet_architecture.png)

---

## Architecture

| Component | Description |
|---|---|
| Backbone | DenseNet-121 (ImageNet weights), final feature map **F** of size 7 × 7 × 1024 |
| GNN-Grid branch | The 49 positions are graph nodes on a 4-neighbour grid, Ã = D⁻¹(A + I). Linear 1024→256 + LayerNorm + ReLU, two residual graph-convolution layers, then a zero-initialised linear 256→1024 that gives the update **ΔG** |
| MSF branch | DenseBlock-2 (28 × 28 × 512) and DenseBlock-3 (14 × 14 × 1024) go through BN–ReLU–1×1 conv to 256 channels, adaptive average pooling to 7 × 7, and a 3×3 ConvBNReLU each. They are concatenated with **F** (1536 channels), passed through squeeze-and-excitation (r = 16), a 1×1 conv to 1024 with BN, and a layer scale γ (init 0.1). This gives the update **ΔM** |
| Fusion | **F′ = F + ΔG + ΔM**, with drop-branch (p = 0.1) during training |
| Attention pooling | 1×1 conv 1024→128, ReLU, 1×1 conv →1 (zero-initialised), softmax over the 49 positions |
| Classifier | Linear 1024→128 + BN + ReLU + Dropout 0.3, then Linear 128→K |

---

## Leakage-free evaluation

The evaluation was designed so that no information from a test image can reach training:

1. **Official or subject-wise splits.** AffectNet-7 and FERPlus use their official splits; the test set is evaluated **once**, and checkpoint selection and early stopping use only a validation set. CK+, KDEF, and JAFFE are evaluated with **subject-independent** protocols, so test subjects never appear in training or validation.
2. **De-duplication (AffectNet-7 and FERPlus).** Training and validation images are removed if they match a validation or test image. The test set is never changed. Three checks are used:
   - exact and mirrored duplicates (hash of the 24 × 24 grey thumbnail);
   - near-duplicates (cosine similarity ≥ 0.97 of mean-centred 32 × 32 grey images, also mirrored);
   - **transform-aware check (FERPlus):** each test and validation image is rotated (±5°, ±10°, ±15°), zoomed (90 %, 80 %; centre, edge, and corner crops), and mirrored, giving 266 versions. Training images that match any version are removed. This catches augmented copies in the Kaggle version of FERPlus.
3. **Augmentation only after the split.** Random augmentation is applied on the fly to training images only. Validation, test, and cross-dataset images are only resized and normalised (plus horizontal-flip test-time augmentation).

---

## Results

### Within-dataset results

| Dataset | Protocol | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---|
| AffectNet-7 | Official validation set as test (3,500 images) | 66.83 | 66.0 |
| FERPlus (7 classes) | Official test set (3,543 images) | 90.88 | 84.71 |
| CK+ | 5-fold, grouped by subject | 96.36 ± 2.79 | 94.22 ± 4.81 |
| CK+ | 5-fold, grouped by sequence | 95.83 ± 1.65 | 93.76 ± 1.22 |
| KDEF-980 (frontal) | 5-fold, grouped by subject | 89.49 ± 1.93 | 89.39 ± 2.02 |
| KDEF-2938 (3 views) | 5-fold, grouped by subject | 89.28 ± 1.76 | — |
| KDEF-4898 (5 views) | 5-fold, grouped by subject | 88.77 ± 3.40 | — |
| KDEF-4898 (5 views) | Subject-wise hold-out, 56 / 14 subjects (3 splits) | 89.38 ± 1.08 | — |
| JAFFE | Leave-one-subject-out | 70.12 ± 20.56 | 63.61 ± 25.52 |
| JAFFE | 10-fold, grouped by subject | 69.19 ± 17.92 | 63.82 ± 22.63 |

Image-level (sample-wise) results are also reported in the paper, for comparison with earlier studies: CK+ frame-level 99.59 ± 0.43 and JAFFE 10-fold 96.26 ± 2.91. These protocols contain identity leakage and are **not** estimates of performance on unseen people.

### Cross-dataset results (no fine-tuning, 6 shared classes)

| Trained on → Target | CK+ | KDEF (frontal) | JAFFE | FERPlus |
|---|---|---|---|---|
| AffectNet-7 | 90.51 | 86.55 | 54.10 | 64.21 |
| FERPlus-7 | 77.67 | 72.86 | 50.82 | — |

### Ablation (CK+, 5-fold, grouped by sequence)

| Configuration | Accuracy (%) | Macro-F1 (%) |
|---|---|---|
| DenseNet-121 + GAP (baseline) | 94.92 ± 3.03 | 93.30 ± 4.44 |
| + GNN-Grid | 95.62 ± 1.74 | 93.43 ± 2.87 |
| + MSF | 95.52 ± 1.40 | 93.43 ± 2.71 |
| + GNN-Grid ‖ MSF (GAP) | 95.02 ± 2.71 | 92.51 ± 3.26 |
| **+ Attention pooling (DRAG-Net)** | **95.83 ± 1.65** | **93.76 ± 1.22** |

Over 15 paired subject-independent CK+ folds (3 seeds × 5 folds), DRAG-Net improves on the DenseNet-121 baseline in accuracy, macro precision, macro recall, and macro F1-score. All four differences are significant (Wilcoxon p = 0.022–0.041; paired t-test p = 0.013–0.027).

---

## Datasets

The datasets are **not** included in this repository. Download them from their sources and follow each dataset's licence.

| Dataset | Source |
|---|---|
| AffectNet | By request from the dataset owners: <https://mohammadmahoor.com/pages/databases/affectnet/> |
| FERPlus | <https://www.kaggle.com/datasets/arnabkumarroy02/ferplus> |
| CK+ (CK+48) | <https://www.kaggle.com/datasets/shawon10/ckplus> |
| KDEF | <https://www.kaggle.com/datasets/muhammadnafian/kdef-dataset> |
| JAFFE | <https://zenodo.org/records/14974867> |

### Preprocessing

- **AffectNet-7 (offline, once):** adaptive gamma correction is computed from each image's own mean luminance. Then the face is aligned and cropped with the dlib 68-point landmark detector. Images without a detected face are kept without alignment. Both steps process each image independently and use no labels.
- **All datasets:** grey → 3 channels, resize to 224 × 224, ImageNet normalisation.
- **KDEF and JAFFE:** Haar-cascade face crop with a fixed margin. FERPlus and CK+48 are already face crops and are used as provided.

---

## Repository structure

> Adjust the file names below to match the final repository.

```
├── preprocessing/
│   ├── adaptive_gamma_correction.py   # AffectNet-7 offline step 1
│   └── dlib_face_alignment.py         # AffectNet-7 offline step 2
├── notebooks/
│   ├── AffectNet7_DRAGNet.ipynb
│   ├── FERPlus7_DRAGNet_train_test_crossdataset.ipynb
│   ├── CKplus_subjectwise.ipynb
│   ├── CKplus_sequence_grouped.ipynb
│   ├── KDEF_subjectwise.ipynb
│   ├── JAFFE_LOSO.ipynb
│   ├── JAFFE_subjectwise_10fold.ipynb
│   └── Cross_dataset_AffectNet7.ipynb
├── figures/                           # figures of the paper
└── README.md
```

Each notebook runs end to end (data loading, de-duplication, training, a single test evaluation, and figures) and prints the split sizes, the de-duplication report, the selected epoch, the classification report, and the confusion matrix.

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0 and torchvision
- numpy, pandas, scikit-learn, matplotlib, Pillow, opencv-python
- dlib (only for the AffectNet-7 alignment script)

```bash
pip install torch torchvision numpy pandas scikit-learn matplotlib pillow opencv-python dlib
```

The notebooks were run on Kaggle (GPU) and on a local workstation with an NVIDIA RTX 3060. On Kaggle, turn on **GPU** and **Internet** (for the ImageNet weights), add the datasets as inputs, and use **Save Version → Save & Run All**.

## Main training settings

AdamW optimiser. Learning rate 1 × 10⁻⁴ for the backbone and 1 × 10⁻³ for the new layers. Linear warm-up, then cosine annealing to 10⁻⁶. Weight decay 1 × 10⁻⁴, label smoothing 0.1, gradient clipping 1.0, mixed precision, EMA of the weights, and horizontal-flip TTA.

| | AffectNet-7 | FERPlus | CK+ / KDEF | JAFFE |
|---|---|---|---|---|
| Batch size | 64 | 32 | 32 | 16 |
| Max. epochs / patience | 15 / 5 | 20 / 5 | 60 / 20 | 60 / 20 |
| Class imbalance | class-balanced sampler (60,000 images/epoch) | sqrt class weights | inverse-frequency weights | inverse-frequency weights |

## Citation

If you use this code, please cite the paper (the reference will be updated after publication):

```bibtex
@article{abdeldayem2026dragnet,
  title   = {Hybrid Attention and Grid-Graph Learning with Multi-Scale Feature Fusion for In-the-Wild Facial Expression Recognition},
  author  = {Abdeldayem, Mohamed A. and Hamed, Hesham F. A. and Nagy, Amr M.},
  journal = {Scientific Reports},
  year    = {2026},
  note    = {Submitted}
}
```

## Contact

Mohamed A. Abdeldayem, Faculty of Artificial Intelligence, Egyptian Russian University, Badr, Egypt.
