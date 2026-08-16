# LLM Knowledge Distillation Evaluation Pipeline

An end-to-end pipeline for distilling multilingual multiple-choice reasoning
from a teacher language model into smaller student models. It supports English,
Hindi, Bengali, Kannada, and Tamil and reports aggregate, per-language, and
per-subject accuracy.

The pipeline has three stages:

1. `dataset_generation.py` samples multilingual MMLU-Pro-style questions,
   queries a teacher through vLLM, parses its answer, and retains correct
   teacher generations.
2. `train_distill.py` fine-tunes Qwen and Llama causal language models with
   optional LoRA/QLoRA and prompt-token masking.
3. `inference_eval.py` evaluates a base model plus an optional PEFT adapter and
   writes predictions and a text report.

## Repository layout

| Path | Purpose |
| --- | --- |
| `dataset_generation.py` | Teacher prompting, sampling, filtering, and JSONL generation |
| `train_distill.py` | Student fine-tuning and adapter/model saving |
| `inference_eval.py` | Batched inference, answer parsing, and metrics |
| `utils.py` | Shared vLLM and prompt helpers |
| `run_distillation.sh` | Full two-student pipeline |
| `tests/` | CPU-only unit tests for deterministic logic |
| `outputs/` | Example prediction and metric artifacts |
| `report.pdf` | Project report |

Model weights, adapters, source datasets, and generated training data are not
stored in this repository.

## Requirements

- Linux and Python 3.10 or newer
- A CUDA-capable NVIDIA GPU for practical generation and training
- A CUDA/PyTorch/vLLM combination compatible with the selected GPU driver
- Hugging Face access to the selected models; Llama models may require accepting
  Meta's model license and authenticating with Hugging Face

Indicative memory requirements, which vary with sequence length, batch size,
quantization, and model implementation:

| Stage | Suggested GPU memory |
| --- | ---: |
| 7B teacher generation | 24 GB, or multiple GPUs/quantization |
| 1B-1.5B LoRA training | 12-16 GB |
| Student inference | 8-12 GB |

These are planning estimates, not guaranteed minimums. Reduce batch size and
context length or enable 4-bit loading when memory is constrained.

## Installation

Create an isolated environment and install the tested dependency versions:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
```

`requirements.txt` contains compatible version ranges for development;
`requirements.lock` pins the top-level versions used to validate this project.
Because PyTorch and vLLM wheels depend on the CUDA platform, consult their
installation documentation if the default wheels do not match the host.

## Dataset provenance and preparation

Dataset generation expects an external module at `data/mmlupro.py` exposing:

```python
MMLUPro(language=<name>, split=<split>, logger=<logger>).load_mmlu_pro(unified=True)
```

That adapter and its underlying dataset are not included. The expected source
is a multilingual MMLU-Pro-style multiple-choice collection. Record the exact
dataset name, revision, license, preprocessing steps, and split construction
when supplying the adapter so experiments remain auditable.

Create this layout before running the complete pipeline:

```text
data/
├── mmlupro.py
└── dataset.jsonl       # held-out evaluation data
```

Each source/evaluation JSONL row must contain:

```json
{
  "id": "optional-stable-id",
  "question": "Question text",
  "options": ["first option", "second option"],
  "answer": "A",
  "language": "english",
  "subject": "subject-name"
}
```

Accepted language values are `english`/`en`, `hindi`, `bengali`, `kannada`,
and `tamil`. Answers use zero-based option letters: `A` is the first option.

Generated training rows have this schema:

```json
{
  "question": "Question text followed by lettered choices",
  "final_answer": "B",
  "gold_answer": "B",
  "language": "hindi",
  "subject": "subject-name",
  "teacher_generation": "<reasoning>...</reasoning>\n#### ANSWER: B"
}
```

### Prevent evaluation leakage

Training and evaluation files must be disjoint. In particular, do not set
`GOLD_DATA` to the same file as `TEST_FILE`. If optional gold supervision is
used, provide a training-only file and verify disjoint stable IDs or normalized
question hashes before reporting evaluation results. The teacher sampling split
must also be distinct from the final evaluation split.

## Running the pipeline

### 1. Generate teacher data

```bash
python dataset_generation.py \
  --teacher_model Qwen/Qwen2.5-7B-Instruct \
  --num_samples 2000,2000,2000,2000,2000 \
  --output_file outputs/train.jsonl \
  --rejected_output_file outputs/rejected.jsonl \
  --reasoning_language english \
  --self_consistency_k 1
```

The five sample counts correspond to English, Hindi, Bengali, Kannada, and
Tamil. Their sum may not exceed 10,000. `--sample_plan_file` can instead select
exact language/subject counts.

### 2. Train a student

```bash
python train_distill.py \
  --student_model Qwen/Qwen2.5-1.5B-Instruct \
  --teacher_model Qwen/Qwen2.5-7B-Instruct \
  --train_data outputs/train.jsonl \
  --output_dir final_student/qwen/adapter \
  --batch_size 1 \
  --gradient_accumulation_steps 16 \
  --epochs 2 \
  --lr 2e-4 \
  --mask_prompt_tokens \
  --use_lora
```

To add labeled supervision, pass a training-only file with `--gold_data`. Use
`--load_in_4bit` for QLoRA when bitsandbytes is supported by the platform.

### 3. Evaluate a student

```bash
python inference_eval.py \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter_path final_student/qwen/adapter \
  --test_data data/dataset.jsonl \
  --output_predictions outputs/predictions_qwen.jsonl \
  --report_file outputs/metrics_qwen.txt \
  --batch_size 4 \
  --max_new_tokens 768
```

Predictions include the parsed answer, correctness flag, source fields, and raw
generation. Reports include overall accuracy and parse rate plus language and
subject breakdowns.

### Run both students

Set a training-only gold file explicitly and invoke the orchestrator:

```bash
GOLD_DATA=data/train_gold.jsonl \
TEST_FILE=data/dataset.jsonl \
bash run_distillation.sh
```

All uppercase variables documented at the top of `run_distillation.sh` may be
overridden. Existing non-empty training data causes Part A to be skipped.

## Reproducing the included results

The tracked artifacts report:

| Student | Accuracy | Parse rate | Macro-language accuracy |
| --- | ---: | ---: | ---: |
| Qwen2.5-1.5B-Instruct | 55.80% | 99.20% | 51.48% |
| Llama-3.2-1B-Instruct | 44.00% | 98.50% | 41.16% |

The original dataset, generated training corpus, adapters, exact hardware, and
run logs are not tracked, so these artifacts can be inspected but cannot be
independently reproduced from this checkout alone. They must not be interpreted
as clean holdout results unless train/evaluation disjointness is independently
verified.

For a reproducible run, archive the following alongside the outputs:

- Git commit and working-tree status
- dataset revision and train/evaluation ID manifests
- model revisions rather than floating model names
- complete command or environment overrides
- GPU model, count, driver, CUDA, Python, and dependency versions
- random seeds, generated corpus, adapters, predictions, metrics, and logs

## Tests and validation

Install the small CI dependency set and run the same checks as GitHub Actions:

```bash
python -m pip install -r requirements-ci.lock
ruff check dataset_generation.py train_distill.py inference_eval.py utils.py tests
python -m py_compile dataset_generation.py train_distill.py inference_eval.py utils.py
bash -n run_distillation.sh
pytest -q
```

The unit tests do not download models or exercise CUDA. A full integration test
requires the external dataset adapter, model access, and GPU hardware.

## License

Code in this repository is available under the MIT License; see `LICENSE`.
Datasets, model weights, generated model outputs, and third-party models remain
subject to their respective licenses and terms.
