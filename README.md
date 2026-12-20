# Certified audio-visual deepfake triage (LAV-DF)

Code for the manuscript *Finite-Sample Certification of Audio-Visual Fusion for Deepfake Triage*.

## What is here
- `src/av3.py` audio (wav2vec 2.0 layers 3/6/9/12) and video (DINOv2-small, Haar face/mouth crops) features for 3,600 LAV-DF clips.
- `src/av4.py` same visual features with the MTCNN detector (ablation).
- `src/fuse4.py` probes, mean/max/stacked fusion, Clopper–Pearson certified threshold vs empirical quantile, 500 random splits.
- `src/leak.py <dir>`, `src/pair.py <metadata.json> <LAV-DF.tar>`, `src/pair2.py <metadata.json> <LAV-DF.tar>`, `src/av_extract2.py` audio-shortcut audit (AAC re-encoding; paired waveform comparison with the `original` clip).
- `slurm/run_av4.sbatch` example job script.

## Data
LAV-DF must be obtained from its authors under their licence; **no dataset content, audio, video or features are redistributed here**. Place `LAV-DF.tar` and `metadata.json` under `data/`.

## Threshold rule
With `m` real calibration scores sorted descending, take the largest `j` with `beta.ppf(1-delta, j+1, m-j) <= alpha`; the threshold is the score at index `j`, or +inf (abstain) if none. Label budget: `m_min = ceil(ln(delta)/ln(1-alpha))` (59 at alpha=delta=0.05).

## Main result (LAV-DF, video-only forgeries, alpha=delta=0.05, m=100)
| Score | TPR | Overrun (certified) | Overrun (uncertified quantile) |
|---|---|---|---|
| Audio only | 0.113 | 0.042 | 0.562 |
| Visual | 0.125 | 0.036 | 0.550 |
| Mean fusion | 0.185 | 0.058 | 0.594 |
| Max fusion | 0.127 | 0.036 | 0.552 |
| Stacked fusion | 0.198 | 0.042 | 0.572 |

Caveat: LAV-DF audio carries an artefact (audio-only features separate video-only forgeries from real clips); see the manuscript.

## Licence
MIT (code only). Cite via `CITATION.cff`.
