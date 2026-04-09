# Aggregation as Bias Correction in Deterministic LLM-as-a-Judge Evaluation

This repository studies bias in pairwise LLM-as-a-judge evaluations. It provides a Python CLI for:

- Preparing instruction/response datasets derived from AlpacaEval
- Running `AB`/`BA` pairwise judgments
- Comparing debiasing strategies for position bias, stability, and verbosity bias
- Fitting a post-hoc length-control model
- Generating tables and plots used in the report

The main evaluation pipeline combines several families of methods:

- Anchor methods such as single-pass, fixed-`AB`, and fixed-`BA`
- Order-aware methods such as randomized order and balanced swap averaging
- Confidence- and stability-aware aggregation from repeated judgments
- Rubric-based judging with criterion-level labels
- Multi-judge ensembling across different judge models
- Model-based correction with Bradley-Terry and length-control fitting

## Repository Layout

```text
src/
  cli/           command-line entrypoints
  config/        prompt templates, dataclasses, project defaults
  data/          JSONL IO and AlpacaEval import helpers
  debias/        aggregation and length-control methods
  evaluation/    pair construction, judging, metrics
  runtime/       Ollama and Open WebUI clients
artifacts/       datasets, judgments, models, tables, plots, report assets
```

## Environment

### Dependencies

This repo includes a minimal `pyproject.toml` for dependency installation. The commands work from the repository root with `PYTHONPATH=src`.

To install the Python dependencies, use:

```bash
python -m pip install -e .
```

The primary development environment is `devenv`, but is not needed:

```bash
devenv shell
export PYTHONPATH=src
```

### Ollama Setup

If you want to use the default local judging backend, start Ollama separately and make sure the judge model you plan to use is available.

## Data And Outputs

The CLI works with JSONL files.

Minimal raw input expected by `prepare-dataset`:

- instructions: `instruction_id`, `instruction`
- responses: `instruction_id`, `system_id`, `response_text`

Prepared response rows are enriched with:

- token, word, and character counts
- list-format features
- a stable `response_hash`

Prepared defaults:

- instructions: `artifacts/datasets/instructions.jsonl`
- responses: `artifacts/datasets/responses.jsonl`
- judgments: `artifacts/judgments/judgments.jsonl`
- pairs: `artifacts/judgments/pairs.jsonl`
- predictions: `artifacts/tables/predictions.jsonl`
- summary: `artifacts/tables/summary.json`

After a full run, the main artifact types are:

- datasets in `artifacts/datasets/`
- raw judge calls in `artifacts/judgments/`
- fitted models in `artifacts/models/`
- tables and summary JSON in `artifacts/tables/`
- report figures in `artifacts/plots/`

The checked-in `artifacts/` directory also contains example runs, plots, and report assets that show the expected output structure.

## Quick Start

The repo already includes the prepared 805-prompt AlpacaEval dataset in:

- `artifacts/datasets/alpacaeval_805_instructions.jsonl`
- `artifacts/datasets/alpacaeval_805_responses.jsonl`

### Running Experiments
Example: compare `chatgpt`, `claude`, `gpt4`, and `cohere` against `vicuna-13b` with the default `qwen3:8b` judge.

```bash
PYTHONPATH=src python -m cli.main run-judge \
  --instructions artifacts/datasets/alpacaeval_805_instructions.jsonl \
  --responses artifacts/datasets/alpacaeval_805_responses.jsonl \
  --baseline-system vicuna-13b \
  --candidate-systems chatgpt,claude,gpt4,cohere \
  --judge-backend ollama \
  --judge-model qwen3:8b \
  --prompt-version pairwise \
  --judgments-out artifacts/judgments/example_judgments.jsonl \
  --pairs-out artifacts/judgments/example_pairs.jsonl
```

Run the rubric variant on the same pairs:

```bash
PYTHONPATH=src python -m cli.main run-judge \
  --instructions artifacts/datasets/alpacaeval_805_instructions.jsonl \
  --responses artifacts/datasets/alpacaeval_805_responses.jsonl \
  --baseline-system vicuna-13b \
  --candidate-systems chatgpt,claude,gpt4,cohere \
  --judge-backend ollama \
  --judge-model qwen3:8b \
  --prompt-version pairwise_rubric \
  --judgments-out artifacts/judgments/example_rubric_judgments.jsonl \
  --pairs-out artifacts/judgments/example_rubric_pairs.jsonl
```

Fit the post-hoc correction models:

```bash
PYTHONPATH=src python -m cli.main fit-length-control \
  --pairs artifacts/judgments/example_pairs.jsonl \
  --model-out artifacts/models/example_length_control_model.json \
  --predictions-out artifacts/tables/example_predictions.jsonl
```

Summarize the run:

```bash
PYTHONPATH=src python -m cli.main summarize-results \
  --judgments artifacts/judgments/example_judgments.jsonl \
  --pairs artifacts/judgments/example_pairs.jsonl \
  --predictions artifacts/tables/example_predictions.jsonl \
  --summary-out artifacts/tables/example_summary.json
```

## Command Reference

### `pull-alpacaeval`

Downloads AlpacaEval-compatible rows and writes prepared JSONL files. Requires network access.

Useful flags:

- `--all-outputs` (imports the full AlpacaEval generator set instead of the baseline-only file)
- `--generators` (restricts the import to a comma-separated allowlist of generator names)
- `--sample-size` (limits the number of sampled instructions)
- `--seed` (controls deterministic sampling when `--sample-size` is used)
- `--system-id` (forces a single system name on all imported outputs)

Example:

```bash
PYTHONPATH=src python -m cli.main pull-alpacaeval \
  --all-outputs \
  --sample-size 200 \
  --seed 42 \
  --name alpacaeval_200
```

### `prepare-dataset`

Normalizes local raw JSONL into the prepared format used by the rest of the pipeline.

Useful flags:

- `--instructions-in` (path to the raw instruction JSONL file)
- `--responses-in` (path to the raw response JSONL file)
- `--instructions-out` (path for the normalized instruction JSONL output)
- `--responses-out` (path for the normalized response JSONL output)
- `--slice-size` (optional number of instructions to keep from the prepared dataset)
- `--seed` (sampling seed used with `--slice-size`)

Example:

```bash
PYTHONPATH=src python -m cli.main prepare-dataset \
  --instructions-in data/instructions_raw.jsonl \
  --responses-in data/responses_raw.jsonl \
  --instructions-out artifacts/datasets/instructions.jsonl \
  --responses-out artifacts/datasets/responses.jsonl
```

### `merge-judgments`

Concatenates multiple judgment JSONL files into one merged output file for ensemble analysis.

Useful flags:

- `--inputs` (one or more judgment JSONL inputs, in merge order)
- `--output` (path for the merged judgment JSONL output)

Example:

```bash
PYTHONPATH=src python -m cli.main merge-judgments \
  --inputs \
    artifacts/judgments/qwen/qwen8b_judgments_1.jsonl \
    artifacts/judgments/mistral/mistral_judgements_1.jsonl \
    artifacts/judgments/phi/phi_judgments_1.jsonl \
  --output artifacts/judgments/ensemble_qwen8b_2_mistral_1_phi_1_judgments.jsonl
```

### `run-judge`

Runs mirrored `AB` and `BA` judgments for each candidate/baseline pair and writes:

- per-call judgment rows
- per-pair aggregate rows with agreement, confidence, and length features

Supported prompt variants:

- `pairwise` (the standard/default single-label pairwise prompt, with explicit ignore-order / anti-verbosity instructions)
- `pairwise_rubric` (criterion-by-criterion rubric judgment that also emits a final pairwise winner)

Supported judge backends:

- `ollama` for local models, defaulting to `http://127.0.0.1:11434` (default if you run an `ollama` instance locally)
- `openws` for an Open WebUI-compatible chat completions endpoint, defaulting to `https://ai.openws.org` (you can use your own Open WebUI-compatible API key)

Useful flags:

- `--judge-backend` (selects the judge runtime backend)
- `--judge-model` (overrides the default judge model)
- `--prompt-version` (selects the judge prompt variant)
- `--no-cache` (bypasses the judgment cache for fresh AB/BA calls)
- `--start-index` (resumes a long run from a 0-based instruction index)

If you use `openws`, you must pass `--openws-api-key`.

To build a multi-judge ensemble for analysis, run separate `run-judge` jobs for each judge model, merge the resulting judgment files with `merge-judgments`, then call `summarize-results`.

### `fit-length-control`

Fits two models from the pair records:

- a raw Bradley-Terry comparison model
- a length-controlled model that can zero out the learned verbosity effect

The command writes a model bundle JSON file and per-pair prediction rows.

Useful flags:

- `--pairs` (path to the pair JSONL input)
- `--model-out` (path for the fitted model bundle JSON)
- `--predictions-out` (path for the per-pair prediction JSONL output)

### `summarize-results`

Builds leaderboards, bootstrap intervals, method comparisons, and plots from judgments, pairs, and optional predictions.

Useful flags:

- `--judgments` (path to the judgment JSONL input)
- `--pairs` (path to the pair JSONL input)
- `--predictions` (path to the prediction JSONL input for post-hoc model summaries)
- `--summary-out` (path for the summary JSON output)
- `--bootstrap-resamples` (number of bootstrap resamples used for confidence intervals)
- `--seed` (random seed for bootstrap resampling)

In addition to the requested summary JSON, it writes companion files in the same summary directory:

- `leaderboards.csv`
- `summary_metrics.csv`
- `evaluation_methods.csv`
- `method_comparison.csv`
- `method_costs.csv`
