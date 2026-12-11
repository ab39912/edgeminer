# EdgeMiner

**Choosing which driving frames to label next, and checking the choice against ground truth.**

[![CI](https://github.com/ab39912/edgeminer/actions/workflows/ci.yml/badge.svg)](https://github.com/ab39912/edgeminer/actions/workflows/ci.yml)

EdgeMiner ranks camera/LiDAR frames for labeling, groups them into batches that are not near-duplicates, and measures whether the chosen frames actually contain more of the detector's real mistakes than random frames do.

**What the measurements showed (nuScenes mini, 404 frames, 3,068 ground-truth objects):**

- **Ranking by detector confidence alone did not beat random sampling** at finding missed objects (Spearman ρ = 0.04 between the uncertainty score and misses per frame; 0.90× random at a 10% budget).
- **Spreading the budget across drives did:** diversity-aware selection caught **12.9%** of all misses with 10% of the frames, compared with **9.9%** for random (**1.3×**), and its batches covered all 10 drives instead of repeating near-identical frames.
- **The original retrieval result was a data leak.** Recall@5 fell from 97.5% to **13%** (chance: 6%) once validation used drives never seen in training.

These are small-sample results. The point of the project is the evaluation harness: it shows which parts of a mining pipeline earn their place and which only look convincing.

---

## The problem

A self-driving perception model improves fastest when it is retrained on the scenes it currently gets wrong. Fleets record far more data than anyone can label, so the hard part is choosing *which* frames to send to labelers:

- **Random sampling** spends most of the budget on easy frames.
- **Ranking by model uncertainty** is the standard alternative, but tends to return runs of consecutive frames from the same drive, which is ten labels for one lesson.
- **Neither is worth much unless you check it against ground truth.** A ranking that looks right in a UMAP plot may not catch more real errors than random. In this project, it didn't.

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
3. **Score.** A COCO-pretrained YOLOv8-L runs over every front-camera frame. Two signals per frame:
   - *Uncertainty*: five confidence statistics combined into one score.
   - *LiDAR gaps*: ground-filtered LiDAR points are clustered into objects, projected into the image, and counted when no detection box covers them. This targets objects the detector never proposed, which a confidence score cannot see. (`src/active_learning/lidar_gaps.py`)
4. **Select.** Frames are chosen by uncertainty plus a k-center diversity term, with a per-drive cap so one batch covers several drives.
5. **Validate.** nuScenes 3D boxes are projected into the camera, matched to detections (IoU ≥ 0.5, same class, visibility ≥ 40%), and the real misses in each frame are compared with the ranking.

---

## Results

Produced by the scripts in the Quickstart. Validation uses the **official nuScenes mini scene split**: 8 drives for training, 2 held-out drives (scene-0103, scene-0916) for validation.

### 1. Does the selection find real detector misses? (`scripts/evaluate_mining.py`)

Share of all 1,372 missed objects caught by labeling a given share of the 404 frames:

| Labeling budget | Random | Top-k uncertainty | Diverse selection | Oracle (upper bound) |
|---:|---:|---:|---:|---:|
| 2% (8 frames) | 2.0% | 0.9% (0.44×) | 2.1% (1.07×) | 8.7% |
| 5% (20) | 4.9% | 2.6% (0.52×) | 6.9% (1.40×) | 18.7% |
| 10% (40) | 9.9% | 8.9% (0.90×) | **12.9% (1.30×)** | 30.1% |
| 20% (81) | 20.1% | 22.5% (1.12×) | 25.4% (1.27×) | 48.5% |
| 30% (121) | 29.9% | 32.9% (1.10×) | 37.7% (1.26×) | 62.8% |
| 50% (202) | 50.1% | 52.3% (1.05×) | 58.5% (1.17×) | 83.4% |

![Budget curve](notebooks/figures/budget_curve.png)

**How redundant is a 10% batch?** Top-k picks come from 8 drives (mean pairwise cosine 0.16); diverse picks cover all 10 drives (0.04).

**Reading the result:**

- **The uncertainty score tracks the detector's miss *rate*, not the *number* of misses.** It correlates with per-frame recall (ρ = −0.29: uncertain frames have lower recall) but barely with miss count (ρ = 0.04). Miss count is dominated by how crowded a frame is, and an average-confidence score does not see objects the detector never proposed.
- **The gain comes from diversity, not from uncertainty.** Spreading frames across drives beats random at every budget, while pure uncertainty ranking does worse than random below 20%.
- **The oracle shows the headroom:** a perfect ranker would catch 30% of misses at a 10% budget. Closing that gap needs a signal that targets *missing* detections, such as LiDAR clusters with no matching 2D box (see Roadmap).
- **Small sample:** 404 frames from 10 drives, and the chart shows the random baseline's mean only. Treat the multipliers as direction, not precision; `scripts/evaluate_mining.py` also writes the 5–95% range of random sampling to `mining_eval.json`.

### 2. Cross-modal retrieval (`python -m src.training.train`)

| Held-out drives (81 frames) | Chance | EdgeMiner |
|---|---:|---:|
| Recall@1 (mean of image→LiDAR and LiDAR→image) | 1.2% | 1.2% |
| Recall@5 | 6.2% | **13.0%** |
| Recall@10 | 12.3% | **25.9%** |

An earlier version of this project reported **Recall@5 = 97.5%**. That validation set was split by **frame**, so frames 0.5 s apart from the same drive appeared in both train and validation. With a scene-level split, retrieval is only about 2× chance. Training loss fell from 3.0 to 0.6 while validation loss rose slightly, which means the encoder memorizes the 8 training drives. Eight drives are too little data for contrastive learning; the full trainval split (850 scenes) is the fix.

### 3. INT8 quantization on CPU (`scripts/benchmark_quantization.py`)

80 real frames from the held-out drives; static quantization calibrated on training-drive frames only.

| Mode | Params quantized | ms/img | Speedup | Cosine to FP32 (mean / min) | Top-5 overlap with FP32 | Recall@5 |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 0% | 174.9 | 1.00× | 1.000 / 1.000 | 1.00 | 0.100 |
| Dynamic INT8, head only | 1.5% | 179.1 | 0.98× | 0.9997 / 0.9995 | 0.99 | 0.100 |
| Static INT8, head only | 1.5% | 180.2 | 0.97× | 0.9990 / 0.9984 | 0.98 | 0.125 |
| Dynamic INT8, full ViT | 96.5% | 148.8 | **1.17×** | 0.916 / 0.836 | 0.76 | 0.113 |

- Quantizing only the projection head touches 1.5% of the weights and gives **no speedup**. An earlier version of this README reported a 1.11× gain for that mode; it was measured on synthetic single-color images.
- Quantizing the whole ViT gives a modest **1.17×** speedup, but changes a quarter of the top-5 neighbours. Because the encoder is near chance on held-out drives, Recall@5 cannot separate the modes here; neighbour overlap is the more reliable signal.
- The production path for real gains is a GPU runtime (TensorRT FP16/INT8), not eager-mode CPU quantization.

---

## Design decisions

**Split by scene, not by frame.** nuScenes keyframes are 0.5 s apart. A frame-level split leaks near-duplicates into validation. Fixing this cut the reported Recall@5 from 97.5% to 13%. The lower number is the real one. (`src/data/splits.py`)

**Measure against ground truth, not against a plot.** A UMAP where uncertain frames cluster together looked like evidence that uncertainty finds failures. Counting real misses showed it does not, at least for this score. (`src/evaluation/`)

**Diversity over raw uncertainty.** The selector trades uncertainty against distance to already-chosen frames and caps frames per drive. On this data that was the component that beat random. `mining.uncertainty_weight` controls the tradeoff. (`src/active_learning/selection.py`)

**Report what was quantized.** A speedup on 1.5% of the weights is not comparable with a speedup on 96.5%, so the table lists both.

**Exact search at this scale.** `IndexFlatIP` is exact and fast for thousands of vectors; approximate indexes are a scaling decision, not a default.

## Limitations

- **Small data.** 404 frames from 10 drives; results are directional.
- **Detector is COCO-pretrained, front camera only.** Many "misses" reflect the COCO → nuScenes domain gap and class mapping (e.g. construction vehicles counted as trucks), not long-tail scenes.
- **Uncertainty is heuristic.** A weighted sum of confidence statistics, not a calibrated estimate (no ensembles or MC-dropout), and it cannot see objects that were never proposed.
- **Budget counted in frames, not labeling cost.** Crowded frames cost more to label; a per-object cost model would change the comparison.
- **2D evaluation of a 3D world.** GT boxes are projected to 2D rectangles, which is approximate for close or truncated objects.
- **No retraining loop yet.** The evaluation shows which frames contain more errors. It does not yet show that retraining on them improves the detector more than random labels would.

## Scaling to a fleet

| Concern | At nuScenes mini | At fleet scale (rough estimate) |
|---|---|---|
| Frames | ~400 | ~10⁸–10⁹ keyframes/year |
| Embedding storage (256-d float32) | <1 MB | ~1 KB/frame → ~0.1–1 TB; PQ compression → ~10–50 GB |
| Search | Exact `IndexFlatIP` | Sharded IVF-PQ or HNSW; report recall vs. exact on a held-out sample |
| Re-embedding after model update | Seconds | Batch GPU job; version the index alongside the model checkpoint |
| Scoring | Offline YOLO over all frames | Score at ingest; only upload candidate frames |
| Drift | n/a | Track embedding and confidence distributions per route, weather and time of day |

---

## Quickstart

```bash
git clone https://github.com/ab39912/edgeminer.git && cd edgeminer
pip install -r requirements.txt            # install PyTorch for your CUDA version first

# Data: register at nuscenes.org, download v1.0-mini.tgz, extract to data/nuscenes/

python -m src.training.train                           # 1. train dual encoder (scene split), ~25 min on a T4
python scripts/build_index.py                          # 2. embed all frames + FAISS index
python -m src.active_learning.detector                 # 3. run YOLOv8 over all frames
python scripts/evaluate_mining.py                      # 4. validate selection vs. ground truth
python scripts/benchmark_quantization.py               # 5. FP32 vs INT8 on real frames (CPU)

# Serve
EDGEMINER_CHECKPOINT=artifacts/checkpoints/best.pt EDGEMINER_INDEX=artifacts/index \
  uvicorn src.api.main:app --port 8000
# or: docker build -t edgeminer . && docker run -p 8000:8000 -v $PWD/artifacts:/app/artifacts edgeminer
```

Every script reads `configs/default.yaml`; override values with `--set`, for example `--set data.version=v1.0-trainval train.num_epochs=5`.

**Using a trimmed copy of nuScenes mini** (only `v1.0-mini/`, `samples/CAM_FRONT/`, `samples/LIDAR_TOP/`, about a tenth of the download): the devkit checks that the map images exist even though EdgeMiner never reads them. Create placeholders once:

```python
import json, os
from PIL import Image
root = "data/nuscenes"
for m in json.load(open(f"{root}/v1.0-mini/map.json")):
    p = os.path.join(root, m["filename"]); os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p): Image.new("L", (1, 1)).save(p)
```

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

- [x] A signal for *missing* detections: LiDAR clusters with no matching 2D box (implemented; evaluation on nuScenes mini pending)
- [ ] Full nuScenes trainval (850 scenes) for the encoder and the mining evaluation
- [ ] Retraining loop: fine-tune the detector on mined vs. random batches of equal size and compare mAP per label
- [ ] Budget in labeling cost (objects per frame) as well as frames
- [ ] Text-to-scene search (CLIP/SigLIP), evaluated on nuScenes scene descriptions
- [ ] ONNX / TensorRT export with GPU latency numbers

## Author

**Ameya Bhalerao**, M.S. Applied Data Science, Syracuse University · [bhalerao-ameya.vercel.app](https://bhalerao-ameya.vercel.app)

MIT License
