# SeePAT

SeePAT detects audio-visual deepfakes using one rule of speech: your lips close
when you say /m/, /b/ or /p/. It finds those sounds in the audio, measures the
mouth at the same moments, and combines that evidence with Video Swin and
EfficientNet-TempCNN visual features to label a video authentic or manipulated.
Its XAI Forensic Trace report points to the clips and timestamps behind the
verdict.

Undergraduate thesis, University of Santo Tomas: *SeePAT: Detecting Audio-Visual
Inconsistencies in Generative AI Using Bilabial Consonant Alignment through a
Hybrid CNN-Transformer Temporal Fusion Architecture.*

Source code: <https://github.com/dlsynkjsf/SeePAT>

## Setup

Use Python 3.11 or 3.12. From this folder:

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,ui,preprocess,train,audio]"
```

You also need FFmpeg, Docker (for the Montreal Forced Aligner) and the model
weights, which are supplied separately. `configs/required_assets.json` lists
where each file goes.

## Run

```bat
python seepat.py            :: opens the desktop app
python seepat.py run        :: analyzes the four example videos
python seepat.py --help     :: lists all commands
```

In the app, choose **Your video**, pick a recording and click **Analyze video**.
A flagged timestamp tells you where to look; it does not prove an edit. The
Cutoff list shows the verdict the saved score would get at cutoffs from 0.05 to
0.50. The default is the thesis cutoff, 0.135, and changing it never alters the
model or the saved report.

Tests: `.venv\Scripts\python.exe -m pytest -q`

`START_UI.cmd` opens the app with a double-click. `seepat.cmd` takes the same
commands as `python seepat.py` and sets up the import paths for you.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/seepat/preprocessing/` | Audio cleanup, Whisper transcription, MFA alignment, face tracking, VILD lip measurements and bilabial clip extraction |
| `src/seepat/models/` | Video Swin, EfficientNetV2-S + TempCNN and the fusion model |
| `src/seepat/training/` | Training, calibration, readiness checks and fold studies |
| `src/seepat/inference/` | Scoring a new video with the saved model and writing the XAI report |
| `src/seepat/data/` | Dataset inventory, sampling and selective archive extraction |
| `scripts/` | Command line, desktop app, video player and the PIA baseline runner |
| `configs/` | Model, preprocessing, subset and training settings (see `configs/README.md`) |
| `containers/` | Docker images for the PIA baseline |
| `tests/` | Unit and synthetic tests |

## Commands

`python seepat.py COMMAND --help` lists each command's options.

| Command | What it does |
| --- | --- |
| `ui` | Opens the desktop app (the default with no command) |
| `run`, `watch`, `verify` | Run a workflow config, follow its progress from a second terminal, or check its saved outputs |
| `preprocess` | Prepare videos: audio, alignment, face tracks and clips |
| `readiness` | Run a short training pass and a resume check before a full run |
| `train` | Train or resume one model, or a set of runs with `--config` |
| `calibrate` | Fit the Train calibration or apply a frozen one |
| `verdict` | Score prepared videos or pick a cutoff on Validation |
| `xai` | Show a saved XAI Forensic Trace |
| `data` | Inventory, sample and extract dataset videos |
| `pia` | Run or resume the PIA baseline on the 1,000 external videos |

To repeat the training from the dataset videos, run these in order. A stage
that was interrupted picks up from its completed work when you run it again.

```bat
python seepat.py run --config configs/workflow_scaled.yaml
python seepat.py train --config configs/training_readiness.yaml
python seepat.py train --config configs/training_experiments.yaml
```

The first preprocesses and calibrates the Train and Validation subsets. The
second trains each model for one epoch; set `epochs` to 2 in that file and run
it again to check that a checkpoint resumes. The third does the full training
runs. We trained on an RTX 4060 with 8 GB and used a 4 GB RTX 3050 only for the
app and tests.

## Data

We used 5,000 Train and 1,000 Validation videos from AV-Deepfake1M++ (1,250 and
250 per category: real, audio, visual and both modified) and 1,000
Deepfake-Eval-2024 videos as the external test. After preprocessing, 4,814 Train
and 957 Validation videos were usable. The videos come separately as the
`SeePAT_Thesis_Videos` archive, with a `labels.csv` in each folder. The
selections are defined in `configs/train_subset5000.yaml`,
`configs/val_subset1000.yaml` and `configs/h1_assess_subset1000.v1.json`.

## Results

Five-fold cross-validation on the 4,814 usable Train videos (mean, %):

| Accuracy | Precision | Recall | F1 | Balanced accuracy | Specificity |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 60.64 | 76.71 | 68.30 | 71.90 | 51.86 | 35.42 |

SeePAT catches most manipulated videos but also flags about two in three
authentic ones. On the external test it could analyze 579 of the 1,000 videos;
most of the rest failed phoneme alignment (174), had no usable face track (86) or
had no audio (80).

### H1: SeePAT beats the PIA baseline (not supported)

Matched Deepfake-Eval-2024 videos, %:

| Target | Model | Accuracy | Precision | Recall | Specificity | F1 | McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Audio or video (n = 269) | SeePAT | 81.04 | 95.61 | 84.17 | 0.00 | 89.53 | 0.368 |
| | PIA | 77.70 | 96.71 | 79.54 | 30.00 | 87.29 | |
| Video only (n = 570) | SeePAT | 49.47 | 45.49 | 83.81 | 23.22 | 58.97 | 0.238 |
| | PIA | 52.63 | 47.23 | 79.35 | 32.20 | 59.21 | |

Neither accuracy difference is significant. SeePAT found more fakes; PIA got
more real videos right.

### H2: A per-video Isolation Forest threshold lowers false positives (not supported)

Five-fold mean, %:

| Threshold | Accuracy | Precision | Recall | F1 | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static geometry | 53.88 | 74.89 | 58.51 | 65.66 | 60.33 |
| Isolation Forest | 68.23 | 76.43 | 83.59 | 79.82 | 79.33 |

The false-positive rate rose by 19.01 points (paired t-test, p = 0.000321). The
higher accuracy and F1 came from flagging more videos, real ones included.

### H3: EfficientNet + TempCNN beats either branch alone (not supported)

Five-fold mean, %:

| Branch | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| EfficientNetV2-S only | 64.77 | 76.38 | 77.20 | 76.53 |
| EfficientNet + TempCNN | 56.73 | 75.99 | 62.01 | 68.17 |
| TempCNN only | 53.52 | 75.29 | 57.20 | 62.32 |

The combined branch scored 8.36 F1 points below EfficientNetV2-S alone
(p = 0.0358) and did not differ from TempCNN alone (p = 0.8125).

### Checks after the defense

The panel asked about the cutoff, class imbalance and leakage. Balanced accuracy
stayed between 50% and 56% at every cutoff from 0.05 to 0.50, so moving the
cutoff only trades recall for specificity. A rerun grouped by speaker, so that
no speaker appears in both training and test folds, gave 52.38% mean balanced
accuracy against the original 51.86%; shared speakers did not inflate the
results. SMOTE oversampling of the saved clip evidence did not help either.

## Conclusions

1. SeePAT did not outperform PIA. It raises too many false alarms on authentic
   videos at every cutoff and fold grouping we tried, so it is better at
   pointing a reviewer to suspicious moments than at deciding on its own.
2. The per-video Isolation Forest threshold raised the false-positive rate
   instead of lowering it.
3. Adding TempCNN to EfficientNetV2-S made the visual branch worse;
   EfficientNetV2-S alone did best.

## Future work

1. Cut false alarms on authentic videos, for example by training on more
   verified real recordings with brief or partial lip closures.
2. Analyze more videos with multilingual transcription and alignment,
   active-speaker selection and better tracking of turned heads.
3. Try temporal lip models pretrained on lip reading.
4. Add other visible sounds, such as /f/ and /v/.
5. Test the Forensic Trace report with real users.
6. Balance training at the clip level: only 2.33% of training clips were
   labeled manipulated.
