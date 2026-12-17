#### Headless, CPU-only image for the NaviTrace evaluation code (ICRA 2026,
#### "NaviTrace: Evaluating Embodied Navigation of Vision-Language Models").
####
#### Python 3.10 (as the README asks) with the pinned requirements.txt (datasets, openai,
#### scikit-image, jupyterlab, ...). The default command scores the paper's non-VLM baselines
#### (ground truth, Straight Forward, Oracle-Goal Straight Line) on the public validation split
#### with the score function taken verbatim from src/run_evaluation.ipynb. No VLM API is called.
####
#### Build (from the repository root):
####   docker build -t osrr/leggedrobotics__navitrace_evaluation:demo .
####
#### Run the demo (downloads 3 of 13 validation parquet shards, ~40 MB, ~6 min on 3 CPUs, from the Hugging Face
#### dataset leggedrobotics/navitrace; prints "[demo] RESULT: PASS|FAIL", exits 0|1):
####   docker run --rm --name osrr_navitrace osrr/leggedrobotics__navitrace_evaluation:demo
#### Options:
####   -e NAVITRACE_SHARDS=13         score the full validation split (502 scenarios)
####   -e NAVITRACE_PROCS=3           worker processes
####   -e NAVITRACE_OUT=/out -v "$PWD/out:/out"   keep the scored TSVs
####   -e NAVITRACE_PREDICTIONS=/out/<model>_validation_<ts>.tsv   also score a predictions file
####      written by the notebook's inference cells (needs your own API key; not done here)
####   -v navitrace_hf:/home/navitrace/.cache/huggingface   reuse the dataset download
####
#### Notebook (inference via an OpenAI-compatible API needs your own key and base URL):
####   docker run --rm -it -p 8888:8888 osrr/leggedrobotics__navitrace_evaluation:demo \
####     jupyter lab --ip=0.0.0.0 --no-browser src/run_evaluation.ipynb
FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /opt/navitrace_evaluation
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

RUN useradd --create-home --uid 1000 navitrace && \
    mkdir -p /home/navitrace/.cache/huggingface && \
    chown -R navitrace:navitrace /opt/navitrace_evaluation /home/navitrace/.cache
USER navitrace

CMD ["python", "docker/demo/run_demo.py"]
