# EdgeMiner

**Find the driving frames most worth labeling next, and prove they are better than random.**

[![CI](https://github.com/ab39912/edgeminer/actions/workflows/ci.yml/badge.svg)](https://github.com/ab39912/edgeminer/actions/workflows/ci.yml)

EdgeMiner ranks camera/LiDAR frames by how likely a perception model is to get them wrong, groups them into labeling batches that are not near-duplicates, and measures the result against nuScenes ground truth.

> **Headline (nuScenes, held-out scenes):** labeling the top **10%** of frames chosen by EdgeMiner catches **TBD%** of the detector's real misses, compared with **10%** for random sampling (**TBD× lift**).
> Uncertainty score vs. real misses per frame: Spearman ρ = **TBD**.

<!-- Replace TBD with the numbers from artifacts/reports/mining_eval.md after running the pipeline. -->

---

## The problem

A self-driving perception model improves fastest when it is retrained on the scenes it currently gets wrong. Fleets record far more data than anyone can label, so the hard part is choosing *which* frames to send to labelers:

- **Random sampling** spends most of the budget on easy highway frames.
- **Ranking by model uncertainty** finds hard frames, but tends to return 10 consecutive frames from the same drive, which is ten labels for one lesson.
- **Neither is worth much unless you check it against ground truth.** A ranking that "looks right" in a UMAP plot may not catch more real errors than random.

EdgeMiner is a small, end-to-end version of that workflow, built so that each step is measured.

## Pipeline

```
 nuScenes frames ──► Dual encoder (DINOv2 + PointNet, contrastive) ──► 256-d embeddings ──► FAISS index
        │                                                                                  │
        └──► YOLOv8 detector ──► per-frame uncertainty ──► diverse batch selection ◄───────┘
                                          │                          │
                                          ▼                          ▼
                       Ground-truth check: do top-ranked      Labeling batches spread
                       frames contain more real misses?        across different drives
```

1. **Embed.** A camera tower (frozen DINOv2 ViT-S/14 + trained head) and a LiDAR tower (PointNet) are trained with symmetric InfoNCE so both modalities share one embedding space.
2. **Index.** FAISS supports image→image, LiDAR→LiDAR and cross-modal search.
3. **Score.** A COCO-pretrained YOLOv8 runs over every frame; five confidence signals are combined into one uncertainty score.
4. **Select.** Frames are chosen by uncertainty, with a k-center diversity term and a per-drive cap so a batch covers the failure mode across different drives.
5. **Validate.** nuScenes 3D boxes are projected into the camera, matched to detections, and the number of real misses per frame is compared against the ranking.

---

## Results

All numbers are produced by the scripts below and saved in `artifacts/reports/`. Validation uses the **official nuScenes scene split**, so no frame from a validation drive is seen in training.

### 1. Does the ranking find real failures? (`scripts/evaluate_mining.py`)

| Labeling budget | Random | Top-k uncertainty | Diverse selection | Oracle (upper bound) |
|---:|---:|---:|---:|---:|
| 5% of frames | 5% of misses | TBD | TBD | TBD |
| 10% | 10% | TBD | TBD | TBD |
| 20% | 20% | TBD | TBD | TBD |

![Budget curve](notebooks/figures/budget_curve.png)
<!-- Copy artifacts/reports/budget_curve.png to notebooks/figures/ after running. -->

**Batch redundancy at a 10% budget:** top-k picks frames from **TBD** drives (mean pairwise cosine **TBD**); diverse selection covers **TBD** drives (mean pairwise cosine **TBD**).

### 2. Cross-modal retrieval (`python -m src.training.train`)

| Metric (held-out scenes) | Chance | EdgeMiner |
|---|---:|---:|
| Recall@1 (mean of image→LiDAR and LiDAR→image) | TBD | TBD |
| Recall@5 | TBD | TBD |
| Recall@10 | TBD | TBD |

An earlier version of this project reported Recall@5 = 97.5%. That split was made by **frame**, so frames 0.5 s apart from the same drive appeared in both train and validation. The numbers above use a **scene-level** split, which is the honest measurement. See [Design decisions](#design-decisions).

### 3. INT8 quantization on CPU (`scripts/benchmark_quantization.py`)

Measured on real validation frames; static quantization is calibrated on training-scene frames only.

| Mode | Params quantized | ms/img | Speedup | Cosine to FP32 (mean / min) | Top-5 overlap with FP32 | Recall@5 |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 0% | TBD | 1.00× | 1.000 / 1.000 | 1.00 | TBD |
| Dynamic INT8, head only | TBD | TBD | TBD | TBD | TBD | TBD |
| Static INT8, head only | TBD | TBD | TBD | TBD | TBD | TBD |
| Dynamic INT8, full ViT | TBD | TBD | TBD | TBD | TBD | TBD |

The "params quantized" column matters: quantizing only the projection head touches a small share of the model, so a speedup there is not comparable to quantizing the whole ViT.

---

## Design decisions

**Split by scene, not by frame.** nuScenes keyframes are 0.5 s apart. A frame-level split leaks near-duplicates into validation and inflates retrieval metrics. Fixing this lowered the reported Recall@5 substantially; the lower number is the real one. (`src/data/splits.py`)

**Measure against ground truth, not against a plot.** A UMAP where uncertain frames cluster together is suggestive, not evidence. The mining evaluation counts real missed objects per frame using projected nuScenes boxes (visibility ≥ 40%, IoU ≥ 0.5, classes mapped to COCO) and reports lift over random sampling with a 5–95% band. (`src/evaluation/`)

**Diversity over raw uncertainty.** Pure top-k ranking returns runs of consecutive frames from one drive. The selector trades uncertainty against distance to already-chosen frames and caps frames per drive. This can catch slightly fewer misses at a fixed budget when failures are concentrated in a few drives. The evaluation reports both effects, so the tradeoff can be tuned with `mining.uncertainty_weight`. (`src/active_learning/selection.py`)

**Exact search at this scale.** `IndexFlatIP` is exact and fast for thousands of vectors. Approximate indexes add tuning and recall loss that this dataset size does not justify; see Scaling.

**Report what was quantized.** Quality is measured by retrieval agreement and Recall@K on real frames, not by cosine similarity on one synthetic image.

## Limitations

- **Detector is COCO-pretrained, front camera only.** Errors partly reflect domain gap (COCO vs. nuScenes) rather than true long-tail scenes. Using a nuScenes-trained detector and all six cameras is the next step.
- **Uncertainty is heuristic.** The composite score is a weighted sum of confidence statistics, not a calibrated estimate (no ensembles or MC-dropout).
- **Small data.** Results on nuScenes mini (10 scenes) have wide error bars; trainval (850 scenes) is supported by changing `data.version`.
- **2D evaluation of a 3D world.** GT boxes are projected to 2D rectangles, which is approximate for close or truncated objects.
- **No retraining loop yet.** The evaluation shows the selected frames contain more errors. It does not yet show that retraining on them improves the detector more than random labels would.

## Scaling to a fleet

| Concern | At nuScenes mini | At fleet scale (rough estimate) |
|---|---|---|
| Frames | ~400 | ~10⁸–10⁹ keyframes/year |
| Embedding storage (256-d float32) | <1 MB | ~1 KB/frame → ~0.1–1 TB; PQ compression → ~10–50 GB |
| Search | Exact `IndexFlatIP` | Sharded IVF-PQ or HNSW; report recall vs. exact on a held-out sample |
| Re-embedding after model update | Seconds | Batch GPU job; version the index alongside the model checkpoint |
| Scoring | Offline YOLO over all frames | Score on-vehicle or at ingest; only upload candidate frames |
| Drift | n/a | Track embedding and confidence distributions per route, weather and time of day |

---

## Quickstart

```bash
git clone https://github.com/ab39912/edgeminer.git && cd edgeminer
pip install -r requirements.txt            # install PyTorch for your CUDA version first

# Data: register at nuscenes.org, download v1.0-mini.tgz, extract to data/nuscenes/

python -m src.training.train                           # 1. train dual encoder (scene split)
python scripts/build_index.py                          # 2. embed all frames + FAISS index
python -m src.active_learning.detector                 # 3. run YOLOv8 over all frames
python scripts/evaluate_mining.py                      # 4. validate mining vs. ground truth
python scripts/benchmark_quantization.py               # 5. FP32 vs INT8 on real frames

# Serve
EDGEMINER_CHECKPOINT=artifacts/checkpoints/best.pt EDGEMINER_INDEX=artifacts/index \
  uvicorn src.api.main:app --port 8000
# or: docker build -t edgeminer . && docker run -p 8000:8000 -v $PWD/artifacts:/app/artifacts edgeminer
```

Every script reads `configs/default.yaml`; override values with `--set`, for example `--set data.version=v1.0-trainval train.num_epochs=5`.

**API:** `GET /health`, `POST /embed` (image → 256-d vector), `POST /search?k=5&target=image|lidar` (image → similar frames).

## Project structure

```
src/
  data/             nuScenes loader, scene-level splits
  models/           dual encoder (DINOv2 + PointNet)
  training/         InfoNCE loss, Recall@K, training CLI
  retrieval/        embedding extraction, FAISS index
  active_learning/  detector, uncertainty scoring, diverse batch selection, failure atlas
  evaluation/       GT projection, detection matching, budget curves and lift
  api/              inference engine, quantization, FastAPI service
scripts/            build_index, evaluate_mining, benchmark_quantization
tests/              unit tests (synthetic data, stub backbone, no downloads)
notebooks/          exploration only; src/ is the source of truth
```

## Roadmap

- [ ] Retraining loop: fine-tune the detector on mined vs. random batches of equal size and compare mAP per label
- [ ] All six cameras; camera/LiDAR disagreement as an uncertainty signal
- [ ] Text-to-scene search (CLIP/SigLIP), evaluated on nuScenes scene descriptions
- [ ] Full nuScenes trainval with IVF-PQ and latency/recall benchmarks
- [ ] ONNX / TensorRT export with GPU latency numbers

## Author

**Ameya Bhalerao**, M.S. Applied Data Science, Syracuse University · [bhalerao-ameya.vercel.app](https://bhalerao-ameya.vercel.app)

MIT License
