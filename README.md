# Posture-Progress Time (PPT)

Code, trained models and released predictions for

> M. Takami, T. Fukuda, T. Michikawa. *Posture-progress time: sampling video frames by body-state progression for
> fine-grained action recognition.* Submitted to Pattern Recognition, 2026.

PPT selects the N = 16 frames of a trial from its 2D skeleton. It accumulates the posture path length of the skeleton
with bounded positive weights predicted by a weight network trained without class labels, and samples frames at equal
steps of that coordinate. The frames are then passed to an unchanged video encoder.

This repository contains

| Path | Content |
|---|---|
| `ppt/` | PPT itself: skeleton preprocessing, the temporal coordinate, the 16 frame positions, the weight network and its training |
| `models/<dataset>/ppt_s<seed>.pt` | the six trained weight networks used in the paper (Gym99 and Diving48, training seeds 20261121–20261123) |
| `tables/` | scripts that recompute the reported tables from the released predictions |
| `data/gym99_val_subsets.csv` | the 8,175 Gym99 validation trials with apparatus and broadcast overlap (Supplementary Table S3) |
| `SHA256SUMS` | sha256 of every released file, including the files inside the release attachments |

and two attachments of the GitHub release (stored zip files):

| File | Size | Content |
|---|---|---|
| `ppt_predictions.zip` | 191 MB | classifier predictions (`trial_id`, `youtube_id`, `y_true`, `y_pred`) of every configuration in the recomputed tables |
| `ppt_positions.zip` | 29 MB | the 16 frame positions of PPT (three seeds) and PPT without weights for every Gym99 and Diving48 trial |

## Installation

Tested with Python 3.12 (`requirements.txt` with current versions, and `requirements-paper.txt`).

```bash
pip install -r requirements.txt          # or: pip install -r requirements-paper.txt (the versions used for the paper)
```

PPT runs on the CPU; the CPU build of PyTorch is enough
(`pip install torch --index-url https://download.pytorch.org/whl/cpu` before the line above). The results in the paper
were produced with Python 3.12.3, NumPy 2.2.6, SciPy 1.18.1 and PyTorch 2.5.1. With Python 3.12.3, NumPy 2.5.5,
SciPy 1.18.1 and PyTorch 2.15.0 (CPU) the released models give the released positions exactly (checked on the Gym99
validation and Diving48 test trials). The table scripts need
NumPy only.

## Frame positions from a skeleton

The input is one trial's 2D skeleton in the COCO-17 joint order: keypoints `kp` of shape (T, 17, 2) in pixels and
confidences `sc` of shape (T, 17), sampled at `fps` frames per second over the trial's `duration` in seconds. Joints with
confidence below 0.3 count as missing. In the paper the skeletons were estimated with ViTPose++-H (see the
Supplementary Material); any COCO-17 estimator can be used, but other estimators give other positions.

```python
import ppt

model = ppt.load_model("models/gym99/ppt_s20261121.pt")       # or models/diving48/...
x, uniform = ppt.ppt_positions(kp, sc, fps, duration, model)  # x: 16 positions in t/T, increasing, in [0, 1]
x_no_weights, _ = ppt.ppt_positions(kp, sc, fps, duration)    # PPT without weights (posture path length only)
seconds = x * duration                                       # times of the 16 frames to decode
```

`uniform` is `True` when the skeleton array has fewer than 0.9 × `duration` × `fps` rows; the 16 positions are then
those of uniform sampling, `(k + 0.5) / 16`. Frames in which no person was detected should be kept as rows with zero
confidence. In the paper, a trial with no detected person in any frame was also given uniform positions
(`ppt.infer.uniform_positions()`); for Diving48 the skeletons were resampled to 25 fps before calling `ppt_positions`.
All fixed settings are in `ppt/config.py`; changing them gives a method different from the one evaluated in the paper.

## Training the weight network

```python
import ppt.train as T

I = T.inputs(items)               # items: iterable of (trial_id, kp, sc, fps, duration) of the training trials
weight_net, recon_net, z_mean, z_sd, X, info = T.train(seed=20261121, I=I)
T.save("my_ppt.pt", weight_net, recon_net, z_mean, z_sd, info)
```

Training uses no class labels. It runs on the CPU with 8 threads and deterministic algorithms; one model took about
7 minutes for Gym99 (16,615 training trials, peak memory 3.6 GB) and 8 minutes for Diving48. With the skeletons used in
the paper, the released code reproduces the released models bit for bit with the versions of `requirements-paper.txt`
(checked for Diving48, seed 20261121, in a fresh environment with the CPU build of PyTorch 2.5.1). Other PyTorch versions
train slightly different models: with PyTorch 2.15.0 the final training loss of the same run was 0.40309 instead of
0.40137.

## Recomputing the tables

Download `ppt_predictions.zip` from the release, check it and unpack it:

```bash
sha256sum -c --ignore-missing SHA256SUMS
python -c "import zipfile; zipfile.ZipFile('ppt_predictions.zip').extractall('.')"
python tables/table1.py   --predictions predictions
python tables/table3_4_5.py --predictions predictions
python tables/table_s3_s4.py --predictions predictions
```

| Script | Tables |
|---|---|
| `tables/table1.py` | Table 1 and Supplementary Table S2; also the intervals behind the \* / † marks of Table 1 and PPT − U of each trained PPT model (Supplementary Section S2) |
| `tables/table3_4_5.py` | Tables 3, 4 and 5 and Supplementary Table S8 (V-JEPA 2, Gym99); also the intervals behind the marks of Tables 4 and 5 |
| `tables/table_s3_s4.py` | Supplementary Tables S3 and S4 |

Each script prints the tables as Markdown and writes a JSON file of the full-precision values. Accuracy is the class-mean
accuracy over the evaluation trials unless a table says otherwise. Intervals are 95 % percentile intervals of a paired
cluster bootstrap that resamples source videos (10,000 draws, seed 20261112, draws lacking an evaluated class are
discarded), as described in the paper; `tables/stats.py` implements it. Recomputed values equal the published ones to the
printed precision.

Prediction files are named `predictions/<dataset>/<encoder>__<configuration>.npz`, with encoders `vjepa2_vitl16`,
`videomaev2_vitg_pt`, `resnet50_per_frame` and `tsm_r50_kinetics_seg16`. Configuration names follow the rows of the
paper's tables:

| Configuration | Row in the paper |
|---|---|
| `U`, `KSC`, `NPMSE`, `FAR`, `MGSampler-inverse`, `MGSampler-bins` | U, KSC, NPMSE, FAR, MGSampler (inverse), MGSampler (bins) |
| `PPT`, `PPT-wo-weights` | PPT (ours), PPT without weights |
| `plus-weights`, `PPT-lambda<λ>`, `PPT-beta<β>` | + weights (λ = 0); PPT with another λ or β (Table 4) |
| `clocktime-plus-weights`, `clocktime-plus-penalty`, `TW` | + weights / + penalty on clock time (Table 3); TimewarpVAE (Table S8) |
| prefix `mean__`; suffix `_N8`, `_N32` | temporal features averaged (Table S4); 8 or 32 frames (Table 5) |

Learned configurations have one file per training seed (`_s20261121` etc.). Gym99 has 8,175 validation trials, Diving48
1,970 test trials.

## Frame positions of the paper

`ppt_positions.zip` holds `positions/gym99_positions.npz` (24,790 trials) and `positions/diving48_positions.npz`
(16,997 trials), each with

| Key | Shape | Content |
|---|---|---|
| `trial_id`, `youtube_id` | (n,) | trial and its source video |
| `split` | (n,) | `train`, or `val` (Gym99) / `test` (Diving48) |
| `method` | (4,) | `PPT-wo-weights`, `PPT_s20261121`, `PPT_s20261122`, `PPT_s20261123` (PPT, three seeds) |
| `X16` | (n, 4, 16) | the 16 positions in t/T for each method |
| `uniform_fallback` | (n,) | the skeleton covered less than 90 % of the trial and uniform positions were used (Gym99 0, Diving48 11) |

## What is not released

- Videos of FineGym and Diving48 (distributed by their authors).
- Pose estimates and encoder features (large, derived from the videos); PPT positions are released instead.
- Tables 2, 6, S5 and S6 and Figure 5 (they need the pose estimates), and Table S7 (synthetic time warps of the skeletons).
- Table S9 (the predictions of the learned temporal classifiers are not released) and Table S10 (computational cost).
- Code of the comparison samplers (KSC, NPMSE, FAR, MGSampler), feature extraction and classifier training; the
  predictions are included, so their rows of Table 1 can be recomputed.

## Citation

```bibtex
@unpublished{takami2026ppt,
  author = {Takami, Masato and Fukuda, Tomohiro and Michikawa, Takashi},
  title  = {Posture-progress time: sampling video frames by body-state progression for fine-grained action recognition},
  note   = {Submitted to Pattern Recognition},
  year   = {2026}
}
```

## License

MIT (see `LICENSE`). FineGym and Diving48 annotations and videos remain under their original terms.
