---
venue: ICRA
year: 2026
repo: leggedrobotics__navitrace_evaluation
url: https://github.com/leggedrobotics/navitrace_evaluation
commit: dc3783f
paper: "NaviTrace: Evaluating Embodied Navigation of Vision-Language Models"
languages: Python (Jupyter notebook)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/demo/run_demo.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: "downloaded: Hugging Face dataset leggedrobotics/navitrace, validation split parquet shards (3 of 13, ~40 MB, by default; all 13, ~170 MB, for the full split)"
demo: "the notebook's score function (DTW + FDE + Mask2Former semantic penalty, normalised by 3234.75) scores the paper's non-VLM baselines (ground truth, Straight Forward, Oracle-Goal Straight Line) on the validation split, per embodiment and per category"
run_command: "docker build -t osrr/leggedrobotics__navitrace_evaluation:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_navitrace osrr/leggedrobotics__navitrace_evaluation:demo"
result: partial
result_detail: "Score function runs on the full validation split (502 scenarios, 1509 scenario-embodiment pairs, 0 invalid): ground truth 100.00, Straight Forward 4.78 (0 on the test split by construction; the leaderboard's test file also gives 0.00), Oracle-Goal Straight Line 56.38 (paper Table III, test split: 51.89). Default 3-shard demo (117 scenarios, 412 pairs): 100.00 / 19.44 / 53.31, [demo] RESULT: PASS. VLM inference (paid APIs) was not run. The paper's VLM scores are on the hidden test split and cannot be re-scored locally."
fixes: "datasets.load_dataset replaced by hf_hub_download + pyarrow, one shard at a time (load_dataset builds a ~12 GB Arrow cache because the segmentation masks are int64 lists); the notebook's scoring cells are imported unchanged as a module, and its _score_chunk is called with _results_df/_get_sample set per shard; create_penalty_mask memoised (an LRU of 8; it does not depend on the prediction, and its KD-tree query takes ~95% of the ~2 s per score); the HF cache directory is created for the non-root user"
image_size: 873 MB
build_minutes: 6
work_minutes: 85
date: "2026-12-17"
---

## Summary

Partial. NaviTrace is a VLM navigation benchmark. The repository has one notebook,
`src/run_evaluation.ipynb`. It (a) sends each image, embodiment and task to a VLM through an
OpenAI-compatible API (OpenRouter, Gemini 2.5 Pro by default) and (b) scores the predicted 2D
traces with the paper's score function. That function adds DTW, the final displacement error and
an embodiment-dependent semantic penalty from Mask2Former masks, then normalises the sum so that
the Straight Forward baseline (a vertical line through the image centre) scores 0 and a perfect
trace scores 100. Step (a) needs a paid API key, so it was not run.

Step (b) is replicated in Docker on CPU, using the notebook's own scoring cells unchanged. The
demo scores the paper's three non-VLM baselines on the public validation split. On the full split:

- The ground truth scores exactly 100.
- Straight Forward scores 4.78. The normalisation constant 3234.75 is the mean raw Straight
  Forward score on the test split, so that baseline scores 0 there. The leaderboard Space's
  `Straight_Forward.tsv` gives a mean of 0.00, and my baseline traces are identical to its traces.
- Oracle-Goal Straight Line scores 56.38. The paper reports 51.89 on the test split (Table III).

The paper's VLM scores (for example Gemini 2.5 Pro 34.38) are on the test split, whose ground
truths are hidden, so they cannot be re-scored here.

## Repository

- `src/run_evaluation.ipynb`: dataset loading (`datasets.load_dataset("leggedrobotics/navitrace")`),
  the prompts, `parse_trace`, the `ApiModel` (openai client), and the score code
  (`create_penalty_mask`, `calculate_dtw`, `calculate_fde`, `calculate_semantic_penalty`,
  `normalize_score`, `score`, `_score_chunk`, `score_predictions_parallel`), plus a summary per
  embodiment and per category.
- `src/category_penalty.tsv` (paper Table IV), `src/mask2former_config.json` (id2label).
- `requirements.txt`: Python 3.10 pins (datasets 4.1.1, openai 2.3.0, numpy 1.26.4,
  scikit-image 0.25.2, jupyterlab 4.4.9, ...).
- The repository has no Dockerfile. The dataset is public and not gated: 502 validation and
  500 test scenarios, ~345 MB of parquet, and the test ground truths are null. The leaderboard
  Space `leggedrobotics/navitrace_leaderboard` publishes per-sample test predictions and scores
  for the paper's models and baselines. Its `score.py` has the same constants
  (BAD_SCORE_THRESHOLD 3234.75, penalty scale 0.8, distance threshold 35).

## Steps

1. I read the README and the notebook. The main content is VLM API inference plus a scoring
   function, with no training. I checked Hugging Face: the dataset is public, and the
   leaderboard Space's `results/*.tsv` cover the test split only (500 sample ids). Their mean
   scores match the paper: Gemini 2.5 Pro 34.55 against 34.38 in the paper, and Human Expert
   75.04 against 75.40. Without the hidden ground truths, these files cannot be re-scored.
2. I decided on a demo that scores the paper's non-VLM baselines on the validation split:
   - Straight Forward: `[[w/2, h], [w/2, h-0.2h], ..., [w/2, 0.2h]]`, 5 points. This is
     identical to the leaderboard's `Straight_Forward.tsv`, for example
     `[[682,1024],[682,820],...,[682,208]]`.
   - Oracle-Goal Straight Line: the start and end of the first ground-truth trace.
   - The first ground-truth trace itself, as a sanity check that should give 100.
3. I wrote `Dockerfile` (python:3.10-slim-bookworm, `pip install -r requirements.txt`, a
   non-root user) and `docker/demo/run_demo.py`. The script finds the four scoring code cells
   of the notebook by content markers, writes them to a module in a tempfile directory, and
   imports them with importlib, so no upstream file is changed. It overrides the module's
   relative TSV/JSON paths.
   - The notebook's `load_dataset` would prepare both splits, a 12.2 GB Arrow cache, because
     the masks are stored as `list<list<int64>>`. The script instead downloads the validation
     shards with `hf_hub_download` and reads them with pyarrow, one shard per worker. It sets
     the notebook's `_results_df` / `_get_sample` globals and calls its `_score_chunk`.
   - The build took ~6 min (`#8 DONE 322.9s`, pip only; there is no compilation, so no -j
     setting applies). The image is 873 MB.
4. First run: `PermissionError: [Errno 13] Permission denied: '/home/navitrace/.cache/huggingface/hub'`.
   The named volume was created as root. Fix: create `~/.cache/huggingface` in the image and
   chown it before `USER`.
5. Second run (2 shards): no shard had finished after ~16 min. Profiling showed ~1.95 s per
   `score()`, of which 1.78 s is `KDTree.query` over the ~1.4 M mask pixels in
   `create_penalty_mask`. Such a mask is built for each ground-truth trace on each call, but it
   does not depend on the prediction. Fix: a small LRU memoisation wrapper around the
   notebook's `create_penalty_mask` (keyed by the mask's sha256, the trace, the embodiment and
   the threshold). The rows are sorted by scenario and embodiment, so the 3 baselines share one
   mask computation. Results are unchanged, and a 3-shard run takes ~9 min on 3 CPUs.
6. Default run (3 shards): PASS. I then ran the full validation split (`NAVITRACE_SHARDS=13`):
   ~40 min on 3 CPUs, PASS.
7. I switched the cache key from sha1 to sha256 so that Bandit does not flag it, rebuilt the
   image, and re-ran the default demo with a fresh HF cache. pyflakes reports nothing.

All containers ran with `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`, and the scoring pool uses 3
worker processes. No GPU was used.

## Result

Full validation split (`-e NAVITRACE_SHARDS=13`):

```
[demo] shard 12: 38 scenarios, 342 predictions scored
[demo] ===== NaviTrace validation scores (higher is better) =====
embodiment        Bicycle   Human  Legged Robot  Wheeled Robot   TOTAL     n  invalid
model
ground_truth       100.00  100.00        100.00         100.00  100.00  1509        0
oracle_goal         53.71   57.35         57.40          55.01   56.38  1509        0
straight_forward     2.53    5.30          5.29           4.79    4.78  1509        0
[demo] score per category:
model                ground_truth  oracle_goal  straight_forward
category
Accessibility               100.0        39.58             -6.38
Dynamic Obstacle            100.0        70.16              0.49
Geometric Terrain           100.0        56.83              3.90
Semantic Terrain            100.0        54.46              3.52
Social Norms                100.0        47.98             -7.91
Stationary Obstacle         100.0        57.54              9.30
Visibility                  100.0        57.14             12.42
[demo] check OK   ground truth scores 100
[demo] check OK   no invalid predictions
[demo] check OK   oracle goal > straight forward
[demo] check OK   straight forward near 0 (|x| < 25)
[demo] RESULT: PASS (ground_truth=100.00, straight_forward=4.78, oracle_goal=56.38, n=1509 predictions per model)
```

Default demo (3 shards, 117 scenarios):

```
ground_truth       100.00  100.00        100.00         100.00  100.00  412        0
oracle_goal         45.71   58.42         58.42          47.28   53.31  412        0
straight_forward     9.38   25.21         25.21          13.80   19.44  412        0
[demo] RESULT: PASS (ground_truth=100.00, straight_forward=19.44, oracle_goal=53.31, n=412 predictions per model)
```

Comparison with the paper (test split): Straight Forward 0 by construction (validation: 4.78),
and Oracle-Goal Straight Line 51.89 (validation: 56.38). The test split cannot be scored locally.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/leggedrobotics__navitrace_evaluation.git
cd leggedrobotics__navitrace_evaluation
docker build -t osrr/leggedrobotics__navitrace_evaluation:demo .
# default: 3 of 13 validation shards (~9 min on 3 CPUs)
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_navitrace \
  osrr/leggedrobotics__navitrace_evaluation:demo
# full validation split, keep the scored TSVs in <out> (must be writable by uid 1000)
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_navitrace \
  -e NAVITRACE_SHARDS=13 -e NAVITRACE_OUT=/out -v <out>:/out \
  osrr/leggedrobotics__navitrace_evaluation:demo
# score your own validation predictions (TSV from the notebook's inference cells)
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <out>:/out \
  -e NAVITRACE_PREDICTIONS=/out/<model>_validation_<timestamp>.tsv \
  osrr/leggedrobotics__navitrace_evaluation:demo
```

The default `docker run` needs Internet access to huggingface.co. Add
`-v <hf_cache>:/home/navitrace/.cache/huggingface` to reuse the download between runs.

## Limitations / notes

- VLM inference was not run. It needs a paid API key (OpenRouter or a provider). The
  `NAVITRACE_PREDICTIONS` option for scoring a predictions file was implemented but not
  exercised, because there are no released validation predictions.
- The paper's VLM and human results are on the test split. Its ground truths are hidden, and
  test scores can only be obtained through the leaderboard Space. The Space's published test
  results agree with the paper: Gemini 2.5 Pro 34.55 against 34.38, and Human Expert 75.04
  against 75.40. These were read from its files, not recomputed.
- Dataset loading differs from the notebook: pyarrow per shard instead of `load_dataset`, to
  avoid a ~12 GB Arrow cache and ~6 GB of in-memory int64 masks. `score_predictions_parallel`
  itself (which calls `load_dataset`) is not exercised, but `_score_chunk`, `score` and all the
  helpers are the notebook's code, unchanged. `create_penalty_mask` is memoised; its output is
  unchanged.
- Validation results differ from the test numbers: Straight Forward is 4.78 instead of 0,
  because the normalisation was calibrated on the test split, and Oracle-Goal is 56.38 against
  51.89. In this split, Human and Legged Robot almost always share the same ground-truth
  traces, so their columns nearly coincide.
- Scoring is slow on CPU: ~2 s per (prediction, ground truth) before memoisation, dominated by
  the KD-tree query in `create_penalty_mask`. `requirements.txt` has no scipy pin; scipy is
  installed through scikit-image.

## Reviewer note (2026-12-17)

Checked in the source and the logs:
- src/run_evaluation.ipynb contains the 3234.75 normalisation constant. It calls the VLM through `OpenAI(api_key=api_key, base_url=base_url)`, with the OpenRouter base_url "https://openrouter.ai/api/v1", which is a paid API. VLM inference was therefore correctly not run.
- run_full.log ends with "[demo] RESULT: PASS (ground_truth=100.00, straight_forward=4.78, oracle_goal=56.38, n=1509 predictions per model)", with per-category tables above it.
- Only new files were added to the repo (.dockerignore, Dockerfile, docker/); no upstream file was changed.

The result stays partial: the paper's metric runs end to end on the full validation split, but no VLM results could be reproduced, and the only paper number comparable on a different split is Oracle-Goal (56.38 here vs 51.89). It is still counted as a partial replication rather than skipped, because the benchmark's scoring, which is a core contribution, runs without the API.
