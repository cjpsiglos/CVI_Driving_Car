# AGENTS.md — Grok rules for this project

## Snapshot
- **Package / name:** CVI Self-Driving Car (Behavioral Cloning)
- **Languages:** Python
- **Stacks:** TensorFlow/Keras, OpenCV, Udacity simulator (socketio/eventlet)
- **Train:** `python train.py`
- **Drive:** `python TestSimulation.py`

## Core files (course sections)
| File | Role |
|------|------|
| `data_preprocessing.py` | §§3–6 load, balance, augment, preprocess, batches |
| `model.py` | §7 Nvidia PilotNet |
| `train.py` | §§4–7 training entrypoint |
| `evaluation.py` | §7 loss plots |
| `TestSimulation.py` | §8 simulator inference (port 4567) |
| `data/driving_log.csv` + `data/IMG/` | training data |
| `package_list.txt` | conda env (`sdc_env38`) |

## How Grok should work here
1. Prefer **read_file / write_file / patch_file** for source.
2. Keep **TestSimulation.preProcessing** identical to **preprocess_image** in `data_preprocessing.py`.
3. Use **center camera + steering only** for training.
4. Ignore `sdc_env*`, `.venv`, `__pycache__`, bulk `IMG/` binaries unless needed.
5. Do not commit secrets; no need to touch `model.h5` unless retraining is requested.
6. No `.bat` wrappers — document plain `python` commands only.

## Quality
- Match existing style; keep changes scoped.
- After edits that affect preprocessing, update both train path and `TestSimulation.py`.
