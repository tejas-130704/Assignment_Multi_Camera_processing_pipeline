# Multi-Camera Person Tracking Pipeline

Tracks people across multiple camera feeds using YOLOv8 + Re-ID. Outputs annotated videos, heatmaps, and metrics.

---

## Project Structure

```
Project/
├── baseline/               ← Single-camera pipeline
│   ├── videos/             ← Put your input .webm/.mp4 videos here
│   ├── output/             ← Results saved here after running
│   ├── yolov8n.pt          ← YOLOv8 model weights
│   └── main.py
│
├── optimized/              ← Multi-camera pipeline (recommended)
│   ├── videos/             ← Put your input .webm/.mp4 videos here
│   ├── output/
│   │   └── MultiCamOutput/ ← ✅ Your results go here
│   ├── yolov8n.pt          ← YOLOv8 model weights
│   ├── export_onnx.py      ← Run this ONCE to generate yolov8n.onnx
│   └── main_optimized.py   ← Main pipeline script
│
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Setup

### 1. Add Your Videos

Copy your video files (`.webm`, `.mp4`, `.avi`) into the `videos/` folder:

- For the **optimized** pipeline → `optimized/videos/`
- For the **baseline** pipeline → `baseline/videos/`

By default the pipeline looks for `vid.webm` and `vid1.webm`. To use different files, edit `VIDEO_SOURCES` at the top of `main_optimized.py`.

### 2. Make Sure the Model Weights Are There

Both pipelines need `yolov8n.pt` in their folder. If it's missing, download it:

```bash
# Install ultralytics then let it auto-download
pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

Then copy `yolov8n.pt` into `optimized/` and `baseline/`.

---

## Running Without Docker (Local)

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Export ONNX model (run ONCE)

This converts `yolov8n.pt` → `yolov8n.onnx`. Only needed the first time.

```bash
cd optimized
python export_onnx.py
```

You should see:
```
Export complete. yolov8n.onnx is ready for main_v2.py
```

### Step 3 — Run the pipeline

```bash
python main_optimized.py
```

The pipeline will start processing your videos and print progress to the terminal.

---

## Running With Docker

### Requirements

- [Docker Desktop](https://www.docker.com/products/docker-desktop) installed and **running**
- NVIDIA GPU + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (for GPU mode)

### Step 1 — Create empty ONNX placeholder (first time only)

```powershell
New-Item -Path ".\optimized\yolov8n.onnx" -ItemType File -Force
```

### Step 2 — Build the image (first time only)

```bash
docker build -t multicam-tracker .
```

### Step 3 — Run

```bash
docker compose --profile optimized up
```

Docker will automatically:
1. Run `export_onnx.py` to generate the ONNX model
2. Start `main_optimized.py`

> To run the simpler single-camera baseline instead:
> ```bash
> docker compose --profile baseline up
> ```

---

## Viewing Results

Once the pipeline finishes, open:

```
optimized/output/MultiCamOutput/
```

| File | What it is |
|---|---|
| `annotated.mp4` | Video with bounding boxes and person IDs overlaid |
| `heatmap_*.jpg` | Heatmap images showing where people spent time |
| `zone_reports.json` | JSON with zone density stats per time interval |
| `metrics.json` | FPS, latency, and processing performance metrics |

---

## Switching GPU ↔ CPU Mode

In `optimized/main_optimized.py`, find this line near the top:

```python
USE_GPU = True   # ← set to False to run on CPU using ONNX
```

- `True` → uses PyTorch on GPU (fast, needs NVIDIA GPU)
- `False` → uses ONNX Runtime on CPU (slower, works on any machine)

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Video could not be read` | Check that video files are in the `videos/` folder |
| `yolov8n.pt not found` | Download the model weights (see Setup → Step 2) |
| Docker: `cannot find the file specified` | Docker Desktop is not running — open it and wait for it to start |
| Docker: `no service selected` | You must pass `--profile optimized` or `--profile baseline` |
| CUDA out of memory | Reduce `DETECT_BATCH` in `main_optimized.py` (default is 4) |
