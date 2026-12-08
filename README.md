# CVI Self-Driving Car (Behavioral Cloning)

End-to-end steering from the front camera (Nvidia PilotNet idea).

**Approach:** drive the Udacity simulator in Training Mode → save center frames + steering → balance / augment / preprocess → train a CNN with MSE → run Autonomous Mode with `TestSimulation.py` predicting steering each frame.

Training uses **center camera + steering only**.


---

## Files

| File | What it does |
|------|----------------|
| `data_preprocessing.py` | Loads `data/driving_log.csv` + `data/IMG/` (center + steering). Balances the steering histogram, augments train images (flip, brightness, zoom, pan, rotation), preprocesses (crop → YUV → blur → 200×66 → `/255`), and yields training batches. |
| `model.py` | Builds the Nvidia PilotNet CNN (conv layers → dense → 1 steering output) with Adam + MSE. |
| `train.py` | Training entrypoint: load → balance → train/val split → fit → save `model.h5` and `training_history.png`. |
| `evaluation.py` | Plots train/val loss curves after training. |
| `TestSimulation.py` | Drive server on port **4567**: load `model.h5`, preprocess each simulator frame the same way as training, predict steering, set throttle from speed (`maxSpeed = 10`). |
| `data/driving_log.csv` | Labels from recording (center path, steering, …). |
| `data/IMG/` | Camera JPEGs (local only — large). |
| `model.h5` | Trained weights (created/updated by `train.py`). |
| `package_list.txt` | Packages used in the environment. |
| `steering_hist_before.png` / `steering_hist_after.png` | Steering histograms before/after balancing. |
| `training_history.png` | Loss graph from the last training run. |

Preprocessing in `data_preprocessing.preprocess_image` and `TestSimulation.preProcessing` must stay identical:

- Crop `[60:135, :, :]`
- RGB → YUV  
- Gaussian blur `(3, 3)`  
- Resize **200 × 66**  
- Divide by **255**

---

### Environment

Dependencies are listed in `package_list.txt` (TensorFlow/Keras, OpenCV, pandas, numpy, scikit-learn, matplotlib, flask-socketio, eventlet, pillow, …).

### Data layout

```text
data/
  driving_log.csv
  IMG/
    center_....jpg
```

### Train

**Expected output while training**
- Sample counts loaded / after balance  
- Histogram images saved  
- Model summary  
- Per-epoch `loss` / `val_loss`  
- `model.h5` saved  
- `training_history.png` saved  

### Drive (test)


**Expected output while driving**
- `Setting Up ...` then the server listening on port **4567**  
- `Connected` when the simulator joins  
- Lines like `throttle, steering, speed` each frame  

---

## Issues I ran into

### 1. Low memory / PC crashes

Recording, tens of thousands of JPGs, the simulator, and TensorFlow together pushed RAM and disk hard.

**What happened**
- The PC froze or crashed during long recordings and during training.  
- Disk filled up when old and new image folders both existed.  
- Sessions died before I could finish clean, long datasets.

**Effect on the project**
- Fewer clean laps than needed.  
- Not enough recovery driving (drift out, steer back).  
- Not enough data in both directions.  
- Logs still heavy on near-zero “go straight” steering.

Behavioral cloning only copies what it sees. With thin / biased data the net learns to **barely steer**: straights look okay, curves under-steer, and the car **falls off the track**.

**What helped / what I would do**
- Close browser + simulator while training.  
- Keep a single `data/IMG` folder (no duplicate huge copies).  
- Free disk before big record/train runs.  
- Prefer smaller batches and not loading every image into RAM at once.  
- After a crash: check `model.h5` still opens, then retrain when the machine is stable.  
- With a stronger PC: 3–5 smooth laps each way + recovery, then retrain.

### 2. Low data sample (because of crashes)

Crashes cut recording short, so the merged set is smaller and less varied than a full course dataset.

**Effect**
- Balancing can cut straight samples, but it cannot invent missing curve/recovery frames.  
- Autonomous runs often fail on the same hard corners.  

**What helped**
- Merge a new recording with the previous log when possible.  
- Retrain after each useful merge.  
- Focus extra recording on corners that fail.


### 3. Train / drive mismatch risk

If preprocessing differs between `train.py` and `TestSimulation.py`, the car sees a different image at test time and steering looks random. Both paths use the same crop → YUV → blur → resize → `/255` pipeline.

---

## Expected simulation behavior

### What I actually see (with current limits)

- Car connects and moves in Autonomous Mode.  
- On easy straights it often holds the lane for a while.  
- On sharper curves it may under-steer, drift to the edge, or leave the track.  
- That matches **limited recovery data + crash-limited recording**, not a broken socket by itself.

### What I expected with no hardware / data issues

If the PC stayed stable and I had enough clean data (both directions, recovery, less straight-only bias):

1. `python train.py` finishes without freezing; `val_loss` trends down; `model.h5` + `training_history.png` look healthy.  
2. `python TestSimulation.py` stays connected the whole run.  
3. In Autonomous Mode the car completes laps: smooth steering on straights, clear turns on curves, throttle from speed (~`maxSpeed = 10`), no repeated fall-offs.  
4. Small mistakes self-correct because recovery was in the training set.

That full-lap behavior is the target. On this machine, crashes and smaller samples made that harder to reach; the pipeline is still the same course setup (record → train → autonomous drive).
