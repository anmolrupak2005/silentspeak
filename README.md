# SilentSpeak

[![CI](https://github.com/anmolrupak2005/silentspeak/actions/workflows/ci.yml/badge.svg)](https://github.com/anmolrupak2005/silentspeak/actions/workflows/ci.yml)

**SilentSpeak** is a real-time lip-reading desktop app that recognises silently mouthed commands from a webcam and triggers keyboard or browser actions for each command—no microphone required.

It tracks your face with **MediaPipe Face Landmarker** (Tasks API, `VIDEO` mode + face blendshapes), extracts pose- and scale-invariant lip geometry and mouth blendshapes, trains a **PyTorch Bidirectional LSTM with temporal attention** on your own recordings, and uses a **lip-activity-gated (VAD-style) predictor** to segment and classify individual words cleanly in real time.

---

## Commands (`commands.json`)

Default clip duration: `1.5 s` | Resampled sequence length: `30` frames.

| Key | Command | Action (when `--control` is enabled) |
| --- | ------- | ------------------------------------ |
| `0` | `idle`  | None (background / rest class)       |
| `1` | `open`  | Open `https://www.google.com`        |
| `2` | `close` | Press `esc`                          |
| `3` | `next`  | Press `right`                        |
| `4` | `back`  | Press `left`                         |
| `5` | `play`  | Press `space`                        |
| `6` | `stop`  | Press `space`                        |
| `7` | `up`    | Press `volumeup`                     |
| `8` | `down`  | Press `volumedown`                   |
| `9` | `yes`   | Press `enter`                        |
| `n` | `no`    | Press `backspace`                    |

---

## Setup (Windows-Friendly, Python 3.11)

1. **Create and activate a Python 3.11 virtual environment**

   On Windows (Command Prompt / PowerShell):
   ```bat
   py -3.11 -m venv venv
   venv\Scripts\activate
   ```

   *(On macOS / Linux: `python3.11 -m venv venv && source venv/bin/activate`)*

2. **Install dependencies**

   ```bat
   pip install -r requirements.txt
   ```

3. **Download the MediaPipe Face Landmarker model**

   Downloads `face_landmarker.task` into `models/`:
   ```bat
   python download_models.py
   ```

4. **Verify your installation without a camera**

   ```bat
   python -m tests.test_pipeline
   ```

---

## Step 1: Record Your Training Clips (`collect.py`)

```bat
python collect.py
```

Controls inside the OpenCV window:
- Press a command's key (`0`–`9` or `n`) to select that command.
- Press **`SPACE`** to record one clip: **`GET READY`** for `0.8 s`, then **`SPEAK`** for `1.5 s`.
- Press **`a`** to toggle **auto mode** (automatically records one clip every `2.5 s`).
- Press **`q`** to quit.

Clips are saved to `data/<command>/<timestamp>.npz` containing `frames` (`N × 107`) and `fps`. Any clip where a face is detected in fewer than **60%** of frames is automatically discarded.

### Recording tips for high accuracy
- **Aim for 40 to 60 clips per command** (across all 11 commands).
- **Mouth the word near the middle of the `1.5 s` `SPEAK` window**, starting and ending with a relaxed closed mouth.
- **Make `idle` realistic:** do not only sit frozen! Record `idle` clips with a still face, slight smiles, chewing, swallowing, blinking, looking slightly left/right, and random small non-speech mouth movements so the model learns to reject them.
- Vary your distance, lighting, and slight head tilt across clips, while keeping your face well-lit and unobstructed.

---

## Step 2: Train the Model (`train.py`)

```bat
python train.py
```

What `train.py` does:
1. Loads all recorded `.npz` clips from `data/` and creates a **stratified 70 / 15 / 15** train / validation / test split.
2. Trains a **movement-only Logistic Regression baseline** on temporal summary statistics (`std`, `min`, `max` of the mean-centred 107 per-frame features) for a fair comparison.
3. Standardises sequences using the training-set mean and `max(std, std_floor())` (preventing near-constant features from dividing by ~0 and amplifying augmentation noise).
4. Trains the **1D-CNN + BiLSTM + Attention (`LipReader`)** model with:
   - `AdamW` (`lr=2e-3`, `weight_decay=1e-3`)
   - Cross-Entropy loss with `label_smoothing=0.05`
   - Gradient clipping (`max_norm=1.0`)
   - `ReduceLROnPlateau` on validation loss
   - **3 freshly augmented copies per training clip every epoch** (random ≤10% end crops, smooth speed-warp, ~10% frame drop, `0.92–1.08` coordinate scaling, small Gaussian noise, 50% horizontal mirror with lip-ring reindexing and Left/Right blendshape swap)
   - Up to `80` epochs with early stopping (`patience=15`), saving the best checkpoint by validation accuracy (ties broken by lower validation loss).
5. Saves:
   - `models/lipreader.pt` (weights, standardisation `mean`/`std`, `class_names`, `seq_len`, `clip_seconds`)
   - `outputs/confusion_matrix.png`
   - `outputs/training_curves.png`
   - `outputs/training_report.txt`

---

## Results

Trained on 472 personal webcam clips across 11 commands (stratified 330 train / 71 val / 71 test, movement-only features with resting-pose drift removed):

| Model | Test Accuracy | Test Macro F1 | Inference / Clip |
| ----- | ------------- | ------------- | ---------------- |
| Logistic Regression (movement-only baseline) | 83.10% | 0.8271 | — |
| **1D-CNN + BiLSTM + Attention (`LipReader`)** | **84.51%** | **0.8457** | **1.57 ms** |

![Training Curves](outputs/training_curves.png)

![Confusion Matrix](outputs/confusion_matrix.png)

---

## Step 3: Run Live Lip-Reading (`live.py`)

### Preview mode (safe default — shows predictions without pressing keys)
```bat
python live.py
```

### Enable OS keyboard / browser actions (`--control`)
```bat
python live.py --control
```

### Control Spotify directly (`--spotify`, works unfocused on macOS)
```bat
python live.py --mode auto --control --spotify
```

### Clip mode (press `SPACE`, then mouth one word)
```bat
python live.py --mode clip
python live.py --mode clip --control
```

### Key CLI options
- `--mode auto|clip` — `auto` (default, lip-activity gated) or `clip` (`SPACE` → `GET READY 0.8 s` → `SPEAK 1.5 s` capture)
- `--control` — actually execute actions from `commands.json`
- `--gate 0.015` — combined lip-motion activity gate for `auto` mode
- `--threshold 0.75` — minimum softmax confidence required to fire a command
- `--camera 0` — webcam device index

Press **`q`** to quit.

### Tuning `--gate`
In `--mode auto`, `LivePredictor` measures combined lip activity over the last `0.30 s` using vertical opening (`mouth_open_ratio`), horizontal lip width (`mouth_width_ratio`), and lip pucker (`mouthPucker`):
- When `activity > gate`, a word starts (`SPEAKING`).
- After `0.35 s` of stillness (`activity <= gate`), the word ends and **one `1.5 s` window centred on the word** is classified once enough trailing frames arrive (`WAITING` → `STILL`).
- Words shorter than `0.20 s` (twitches), movements longer than `2.50 s` (normal continuous talking), `idle` predictions, and predictions below `--threshold` (`0.75`) are ignored. A `0.80 s` cooldown follows each fired command.

To tune `--gate`:
1. Run `python live.py` (without `--control`) and watch the **`Motion`** readout and bar at the top-left of the window.
2. Sit naturally with a relaxed face and note your typical resting motion (usually `0.002`–`0.008`).
3. Silently mouth several commands and note the peak motion (usually `0.025`–`0.060`).
4. Set `--gate` roughly halfway between resting noise and speech peaks:
   - If the app triggers on small twitches or breathing, **raise** `--gate` (e.g., `--gate 0.020` or `0.025`).
   - If quiet words (like `close` or `no`) fail to trigger `SPEAKING`, **lower** `--gate` (e.g., `--gate 0.010` or `0.012`).

---

## Architecture

1. **Face Tracking (`lipread/face_tracker.py`)**
   - Mirrors each webcam frame (`cv2.flip(frame, 1)`), runs MediaPipe Face Landmarker (`RunningMode.VIDEO`, `output_face_blendshapes=True`, strictly increasing ms timestamps) to extract `478 × 2` pixel landmarks and blendshape scores.
2. **Feature Pipeline (`lipread/features.py`)**
   - **Per-frame (`107` dims):** 40 lip landmarks (20 outer + 20 inner) centred to zero mean, rotated so the eye line (landmarks `33` → `263`) is level, and divided by eye distance (`80` coords), concatenated with `27` fixed-order mouth/jaw blendshapes.
   - **Per-clip (`30 × 214`):** Linearly resampled in time to `30` steps, resting-pose-normalised by subtracting the clip temporal mean across all `107` channels (`80` coordinates + `27` blendshapes), and concatenated with frame-to-frame deltas (`107 + 107 = 214`).
   - **Standardisation floor (`std_floor`):** Minimum per-feature std of `1e-3` (coords & coord deltas), `2e-2` (blendshape values), and `5e-3` (blendshape deltas).
3. **Classifier (`lipread/model.py` — `LipReader`)**
   - `Linear(214 → 128)` → `LayerNorm` → `GELU` → `Dropout(0.1)`
   - Residual 1D-CNN front-end (`Conv1d k=3 → GELU → Dropout(0.2) → Conv1d k=3` + residual + `LayerNorm`)
   - 2-layer Bidirectional LSTM (`hidden_size=128`, output `256`, `dropout=0.3`)
   - Temporal attention pooling: `Linear(256 → 1)` → `softmax` over time → weighted sum (`256`)
   - `Dropout(0.3)` → `Linear(256 → 11)`
4. **Live Segmentation (`lipread/predictor.py` — `LivePredictor`)**
   - Lip-activity-gated word segmentation + single centred `1.5 s` window classification (avoiding plain sliding-window half-word misclassifications).

---

## Project Structure

```text
silentspeak/
├── collect.py              # Webcam training clip collector
├── train.py                # Baseline + BiLSTM trainer, metrics & plots
├── live.py                 # Real-time lip-reading app (auto & clip modes)
├── debug_check.py          # Offline parity & per-class accuracy verifier
├── download_models.py      # Downloads MediaPipe face_landmarker.task
├── commands.json           # Timing config and 11 command-to-action mappings
├── requirements.txt        # Python dependencies
├── README.md
├── .gitignore
├── lipread/
│   ├── __init__.py
│   ├── config.py           # Paths, landmark indices, config & action runner
│   ├── face_tracker.py     # MediaPipe Tasks Face Landmarker + draw_mouth()
│   ├── features.py         # 107-dim features, 30x214 sequence, mirror, augment
│   ├── model.py            # LipReader BiLSTM+Attention + bundle save/load
│   └── predictor.py        # Lip-activity-gated LivePredictor
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py    # Synthetic face/training/LivePredictor tests
├── data/                   # Recorded .npz clips (per-command folders)
├── models/                 # face_landmarker.task and trained lipreader.pt
└── outputs/                # confusion_matrix.png, training_curves.png, report
```

---

## Tech Stack

- **Python 3.11** (virtual environment)
- **MediaPipe Tasks** (`FaceLandmarker` in `VIDEO` mode with face blendshapes)
- **OpenCV** (`opencv-python`) for webcam capture, mirror flip, overlays, and UI
- **PyTorch** for the Bidirectional LSTM + Attention classifier
- **NumPy** & **scikit-learn** for feature engineering, stratified splits, Logistic Regression baseline, and evaluation metrics
- **Matplotlib** for confusion matrix and training curves
- **PyAutoGUI** & **`webbrowser`** for desktop actions
