# OmniTumorPublic

A 3D adapter architecture for universal tumor segmentation across CT and MRI volumes. OmniTumor adds volumetric understanding to a pretrained 2D biomedical segmentation backbone by inserting lightweight cross-slice attention modules, enabling whole-volume tumor segmentation without retraining the full model.

Trained on **OmniTumorData** --- a curated collection of ~700 GB / 83 000+ annotated medical volumes spanning 13+ public datasets and 10+ organ sites.

---

## Motivation

Existing biomedical segmentation models process each 2D slice independently, discarding the rich spatial context between adjacent slices in CT/MRI volumes. OmniTumor addresses this by learning cross-slice relationships through a parameter-efficient 3D adapter that sits on top of a frozen 2D backbone. This achieves volumetric reasoning at a fraction of the training cost of a full 3D model.

---

## Method

### 3D Adapter Architecture

The core idea: freeze a strong pretrained 2D backbone, extract per-slice features, then aggregate them with learnable 3D modules before passing to the decoder.

```
3D Volume [H x W x D]
    |
    v  (uniformly sample up to 16 slices)
Per-slice 2D backbone (frozen)
    |
    v  Multi-scale features per slice
    |  res2: [256,  H/4,  W/4 ]
    |  res3: [512,  H/8,  W/8 ]
    |  res4: [1024, H/16, W/16]
    |  res5: [2048, H/32, W/32]
    |
    +---> 3D Adapter
    |       1. Project each scale to unified 256-dim
    |       2. Add learnable volumetric positional encoding
    |       3. Cross-slice multi-head self-attention (8 heads)
    |       4. Pool across slices
    |       5. Project back to original channel dims
    |
    v  Aggregated volumetric features
Text-guided decoder
    |
    v
Segmentation mask for target structure
```

### Modules

| Module | What it does |
|---|---|
| **VolumetricPositionalEncoding** | Learnable depth embeddings so the model knows each slice's position within the volume. |
| **SliceAggregationModule** | Multi-head self-attention across slices --- every slice attends to every other slice at each spatial location. |
| **Adapter3D** | Orchestrates per-scale projection, positional encoding, cross-slice aggregation, and back-projection. |
| **VolumetricFusion** | Fuses per-slice decoder predictions via mean, max, or learned attention weighting. |

### Training Strategy

| Phase | Input | What's trained | Purpose |
|---|---|---|---|
| 1 | 2D images treated as single-slice volumes | Adapter + decoder | Warm up adapter weights |
| 2 | Real 3D volumes (3--8 adjacent slices) | Adapter + decoder + late backbone | Learn inter-slice context |
| 3 | Full volumes | All parameters | End-to-end fine-tuning |

---

## OmniTumorData

A large-scale aggregation of publicly available 3D medical imaging datasets for training and evaluation.

| Dataset | Files | Size | Modality | Anatomy |
|---|---|---|---|---|
| BraTS 2023 | 13 605 | 41 G | MRI (4 sequences) | Brain tumor |
| MSD Task01 BrainTumour | 1 269 | 7 G | MRI | Brain tumor |
| MSD Task03 Liver | 664 | 27 G | CT | Liver + tumor |
| MSD Task05 Prostate | 86 | 229 M | MRI | Prostate |
| MSD Task06 Lung | 316 | 9 G | CT | Lung tumor |
| MSD Task07 Pancreas | 711 | 12 G | CT | Pancreas + tumor |
| MSD Task08 HepaticVessel | 1 492 | 9 G | CT | Hepatic vessels + tumors |
| AbdomenCT-1K | 2 062 | 79 G | CT | Multi-organ (1 000 cases) |
| LUNA16 | 1 699 | 102 G | CT | Lung nodules (10 subsets) |
| LNDb | 774 | 92 G | CT | Lung nodules |
| COVID-19 CT | 80 | 1 G | CT | COVID infection (20 cases) |
| LGG MRI | 15 716 | 2 G | MRI | Low-grade glioma |
| ULS23 (Parts 1--6) | ~45 000 | 322 G | CT/MRI | Universal lesion segmentation |

**ULS23 sub-datasets:** KiTS21, LIDC-IDRI, LiTS, MDSC Tasks 6/7/10, NIH LN ABD/MED, DeepLesion3D, Radboudumc Bone/Pancreas, CCC18, DeepLesion.

---

## Repository Structure

```
OmniTumor/
├── modeling/
│   ├── adapters/
│   │   ├── adapter_3d.py            # VolumetricPositionalEncoding, SliceAggregationModule, Adapter3D, VolumetricFusion
│   │   └── build.py                 # Builder functions for adapter and fusion modules
│   ├── architectures/
│   │   ├── seem_model_3d.py         # GeneralizedSEEM3D --- 3D-enabled model with adapter integration
│   │   └── seem_model_v1.py         # Base 2D model (GeneralizedSEEM)
│   ├── vision/                      # Backbone and pixel decoder
│   ├── language/                    # Language encoder for text-guided segmentation
│   ├── modules/                     # Losses, Hungarian matcher, post-processing
│   └── BaseModel.py                 # Model wrapper and checkpoint loading
└── README.md
```

---

## Quick Start

### Training

```bash
# Phase 1: adapter warm-up on 2D data
python train_3d_adapter_phase1.py

# Phase 2: single-dataset 3D (e.g., KiTS23 kidney tumors)
python train_3d_adapter_kits23.py

# Phase 3: multi-dataset 3D (KiTS23 + MSD + BTCV + AMOS22)
python train_3d_adapter_multi_dataset.py
```

### Inference

```python
from modeling.architectures.seem_model_3d import inference_3d_volume

# volume_slices: list of [3, H, W] tensors
result = inference_3d_volume(model, volume_slices, ["kidney tumor"], device="cuda")
# result['sem_seg'] -> predicted segmentation mask
```

---

## Key Training Parameters

| Parameter | Default | Description |
|---|---|---|
| `MAX_ITER` | 5 000 | Training iterations |
| `BASE_LR` | 1e-4 | AdamW learning rate |
| `WARMUP_ITERS` | 100 | Linear warmup |
| `MAX_SLICES` | 16 | Slices sampled per volume |
| `IMAGE_SIZE` | 1024 | Per-slice resolution |
| `BATCH_SIZE` | 1 | Per-GPU (3D volumes are memory-intensive) |

---

## License

Research and development use only. Not intended for clinical decision-making. Performance for clinical applications has not been established.
