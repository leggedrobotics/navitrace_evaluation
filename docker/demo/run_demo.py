"""Headless NaviTrace score-calculation demo (no VLM API calls).

The scoring code (penalty masks, DTW + FDE + semantic penalty, normalisation, ``_score_chunk``)
is taken verbatim from the code cells of ``src/run_evaluation.ipynb`` and imported as a module.
Only dataset access is replaced: the validation parquet shards are downloaded with
``huggingface_hub`` and read one shard at a time with ``pyarrow`` (``load_dataset`` would
materialise a ~12 GB Arrow cache because the segmentation masks are stored as int64 lists).

The non-VLM baselines of the paper are scored on the validation split:
  * ``ground_truth``   - first ground-truth trace as prediction (sanity check, expected 100)
  * ``straight_forward`` - vertical line through the image centre (paper: 0 by construction)
  * ``oracle_goal``    - straight line from the ground-truth start to the goal
Optionally ``NAVITRACE_PREDICTIONS=<tsv>`` scores an existing predictions file (columns
sample_id, embodiment, category, prediction) produced by the notebook's inference cells.

Environment variables:
  NAVITRACE_SHARDS   number of validation shards to score (1..13, default 3; 13 = full split)
  NAVITRACE_PROCS    worker processes (default 3)
  NAVITRACE_OUT      output directory for TSVs (default: a new tempfile directory)
  NAVITRACE_PREDICTIONS  optional predictions TSV to score as an extra "model"
  NAVITRACE_REVISION     Hugging Face dataset revision (default: the commit used for the replication)
"""

import hashlib
import importlib.util
import json
import multiprocessing
import os
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(os.environ.get("NAVITRACE_REPO", Path(__file__).resolve().parents[2]))
SRC_DIR = REPO_ROOT / "src"
NOTEBOOK = SRC_DIR / "run_evaluation.ipynb"
DATASET_ID = "leggedrobotics/navitrace"
# Dataset revision used for the replication (last modified 2025-11-28); override to use another one.
DATASET_REVISION = os.environ.get("NAVITRACE_REVISION", "a570aaa0a3798de0e701372a7cde16ec88ce8064")
NUM_SHARDS_TOTAL = 13
SCORE_CELL_MARKERS = (
    "from scipy.spatial import KDTree",  # imports of the score section
    "def create_penalty_mask",
    "def calculate_dtw",
    "def _score_chunk",
)

_module = None
_predictions = None


def load_score_module(workdir: Path):
    """Write the notebook's scoring cells into a module file and import it."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = []
    for marker in SCORE_CELL_MARKERS:
        found = [
            "".join(c["source"])
            for c in nb["cells"]
            if c["cell_type"] == "code" and marker in "".join(c["source"])
        ]
        if len(found) != 1:
            raise RuntimeError(f"notebook cell with '{marker}' found {len(found)} times")
        cells.append(found[0])
    path = workdir / "navitrace_score.py"
    path.write_text("\n\n".join(cells) + "\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("navitrace_score", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PENALTY_SCORES_PATH = str(SRC_DIR / "category_penalty.tsv")
    module.M2F_CONFIG_PATH = str(SRC_DIR / "mask2former_config.json")
    module.create_penalty_mask = cache_penalty_masks(module.create_penalty_mask)
    return module


def cache_penalty_masks(create_penalty_mask, maxsize=8):
    """Memoise the notebook's create_penalty_mask (pure function of mask, trace, embodiment).

    The penalty mask does not depend on the prediction, so the baselines scored on the same
    (scenario, embodiment, ground truth) reuse it; ~95% of the scoring time is its KD-tree query.
    Rows are sorted by scenario/embodiment, so a small LRU cache is enough.
    """
    cache = OrderedDict()

    def wrapper(segmentation_mask, gt_trace, embodiment, distance_threshold=35):
        key = (
            hashlib.sha256(np.ascontiguousarray(segmentation_mask).tobytes()).hexdigest(),
            segmentation_mask.shape,
            json.dumps(np.asarray(gt_trace).tolist()),
            embodiment,
            distance_threshold,
        )
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        mask = create_penalty_mask(segmentation_mask, gt_trace, embodiment, distance_threshold)
        cache[key] = mask
        if len(cache) > maxsize:
            cache.popitem(last=False)
        return mask

    return wrapper


def shard_path(i: int) -> str:
    name = f"data/validation-{i:05d}-of-{NUM_SHARDS_TOTAL:05d}.parquet"
    return hf_hub_download(DATASET_ID, name, repo_type="dataset", revision=DATASET_REVISION)


def read_shard(path: str):
    """Read one validation shard into {sample_id: sample} with numpy segmentation masks."""
    cols = ["sample_id", "embodiments", "category", "ground_truth", "segmentation_mask"]
    table = pq.read_table(path, columns=cols)
    masks = table.column("segmentation_mask").combine_chunks()
    samples = {}
    for r, row in enumerate(table.drop(["segmentation_mask"]).to_pylist()):
        rows_list = masks[r].values
        flat = np.asarray(rows_list.flatten().to_numpy(zero_copy_only=False), dtype=np.int32)
        row["segmentation_mask"] = flat.reshape(len(rows_list), -1)
        samples[row["sample_id"]] = row
    return samples


def baseline_rows(samples):
    """Build the paper's non-VLM baseline predictions for one shard."""
    rows = []
    for s in samples.values():
        height, width = s["segmentation_mask"].shape
        for emb in s["embodiments"]:
            gts = s["ground_truth"][emb]
            first = gts[0]
            step = int(0.2 * height)
            straight = [[int(width / 2), height - k * step] for k in range(5)]
            oracle = [first[0], first[-1]]
            for name, pred in (
                ("ground_truth", first),
                ("straight_forward", straight),
                ("oracle_goal", oracle),
            ):
                rows.append({
                    "model": name,
                    "sample_id": s["sample_id"],
                    "embodiment": emb,
                    "category": str(list(s["category"])),
                    "prediction": json.dumps(pred),
                })
    return rows


def score_shard(shard_idx: int):
    """Worker: load one shard, build predictions, score them with the notebook's _score_chunk."""
    samples = read_shard(shard_path(shard_idx))
    rows = baseline_rows(samples)
    if _predictions is not None:
        extra = _predictions[_predictions["sample_id"].isin(samples.keys())]
        rows.extend(extra.to_dict("records"))
    df = pd.DataFrame(rows).sort_values(["sample_id", "embodiment"], kind="stable", ignore_index=True)
    _module._results_df = df
    _module._get_sample = samples.__getitem__
    scored = dict(_module._score_chunk(list(range(len(df)))))
    df["score"] = [scored[i] for i in range(len(df))]
    print(f"[demo] shard {shard_idx}: {len(samples)} scenarios, {len(df)} predictions scored", flush=True)
    return df


def summarise(scored: pd.DataFrame):
    print("[demo] ===== NaviTrace validation scores (higher is better) =====")
    table = scored.pivot_table(index="model", columns="embodiment", values="score", aggfunc="mean")
    table["TOTAL"] = scored.groupby("model")["score"].mean()
    table["n"] = scored.groupby("model")["score"].size()
    table["invalid"] = scored.groupby("model")["score"].apply(lambda s: int(s.isna().sum()))
    print(table.round(2).to_string())
    exploded = scored.assign(category=scored["category"].apply(eval_list)).explode("category")
    print("[demo] score per category:")
    print(exploded.pivot_table(index="category", columns="model", values="score", aggfunc="mean").round(2).to_string())
    return table


def eval_list(text):
    """Parse the category column, stored as a Python list repr (\"['A', 'B']\")."""
    return json.loads(text.replace("'", '"'))


def main():
    global _module, _predictions
    n_shards = max(1, min(NUM_SHARDS_TOTAL, int(os.environ.get("NAVITRACE_SHARDS", "3"))))
    procs = max(1, int(os.environ.get("NAVITRACE_PROCS", "3")))
    out_dir = Path(os.environ.get("NAVITRACE_OUT") or tempfile.mkdtemp(prefix="navitrace_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    _module = load_score_module(out_dir)
    print(f"[demo] scoring code imported from {NOTEBOOK.name} (BAD_SCORE_THRESHOLD="
          f"{_module.BAD_SCORE_THRESHOLD})", flush=True)
    pred_file = os.environ.get("NAVITRACE_PREDICTIONS")
    if pred_file:
        _predictions = pd.read_csv(pred_file, sep="\t")[["sample_id", "embodiment", "category", "prediction"]]
        _predictions.insert(0, "model", Path(pred_file).stem)
        print(f"[demo] extra predictions: {pred_file} ({len(_predictions)} rows)")

    print(f"[demo] downloading/reading {n_shards}/{NUM_SHARDS_TOTAL} validation shards of {DATASET_ID}", flush=True)
    for i in range(n_shards):  # download sequentially in the parent (HF cache)
        shard_path(i)

    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=min(procs, n_shards)) as pool:
        frames = pool.map(score_shard, range(n_shards), chunksize=1)
    scored = pd.concat(frames, ignore_index=True)
    for model, part in scored.groupby("model"):
        part.drop(columns=["model"]).to_csv(out_dir / f"score_{model}_validation.tsv", sep="\t", index=False)
    table = summarise(scored)
    print(f"[demo] scored TSVs written to {out_dir}")

    totals = table["TOTAL"]
    checks = {
        "ground truth scores 100": abs(totals["ground_truth"] - 100.0) < 1e-6,
        "no invalid predictions": int(table["invalid"].sum()) == 0,
        "oracle goal > straight forward": totals["oracle_goal"] > totals["straight_forward"],
        "straight forward near 0 (|x| < 25)": abs(totals["straight_forward"]) < 25,
    }
    for name, ok in checks.items():
        print(f"[demo] check {'OK  ' if ok else 'FAIL'} {name}")
    ok = all(checks.values())
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'} (ground_truth={totals['ground_truth']:.2f}, "
          f"straight_forward={totals['straight_forward']:.2f}, oracle_goal={totals['oracle_goal']:.2f}, "
          f"n={int(table['n'].min())} predictions per model)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
