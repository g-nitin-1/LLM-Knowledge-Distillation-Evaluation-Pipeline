#!/usr/bin/env bash
# run_distillation.sh — full Part A → Part B → Part C pipeline.
#
# Usage:
#   bash run_distillation.sh
#
# Override defaults via env vars:
#   TEACHER=Qwen/Qwen2.5-7B-Instruct
#   STUDENT_QWEN=/models/Qwen2.5-1.5B-Instruct
#   STUDENT_LLAMA=/models/Llama-3.2-1B-Instruct
#   NUM_SAMPLES=2000,2000,2000,2000,2000
#   OUTPUT_DIR=outputs
#   TEST_FILE=data/dataset.jsonl
set -euo pipefail

TEACHER="${TEACHER:-Qwen/Qwen2.5-7B-Instruct}"
STUDENT_QWEN="${STUDENT_QWEN:-Qwen/Qwen2.5-1.5B-Instruct}"
STUDENT_LLAMA="${STUDENT_LLAMA:-meta-llama/Llama-3.2-1B-Instruct}"
NUM_SAMPLES="${NUM_SAMPLES:-2000,2000,2000,2000,2000}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
TRAIN_FILE="${TRAIN_FILE:-${OUTPUT_DIR}/train.jsonl}"
TEST_FILE="${TEST_FILE:-data/dataset.jsonl}"
SAMPLE_PLAN_FILE="${SAMPLE_PLAN_FILE:-${OUTPUT_DIR}/part_a_plan_10k_min500_subject10_yield.json}"
FINAL_STUDENT_DIR="${FINAL_STUDENT_DIR:-final_student}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-2}"
TRAIN_LR="${TRAIN_LR:-2e-4}"
TRAIN_MAX_LENGTH="${TRAIN_MAX_LENGTH:-2048}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-16}"
GOLD_DATA="${GOLD_DATA:-data/dataset.jsonl}"
MAX_GOLD_SAMPLES="${MAX_GOLD_SAMPLES:-10000}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-4}"
INFER_MAX_NEW_TOKENS="${INFER_MAX_NEW_TOKENS:-768}"
INFER_MAX_INPUT_LENGTH="${INFER_MAX_INPUT_LENGTH:-2048}"

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${FINAL_STUDENT_DIR}/llama/"{model,adapter} "${FINAL_STUDENT_DIR}/qwen/"{base,adapter}

echo "============================================================"
echo "Part A: Dataset Generation"
echo "============================================================"

# Per information.txt (2026-04-26): the 10K limit is a TEACHER-CALL
# budget. SC k>1 and anchor multiply teacher calls per question; their
# yield-per-call (~10%) is far below greedy (~52%) on broad subjects, so
# the budget-compliant best is a single greedy pass on the full plan.

# Sampling source: prefer the budgeted plan when available, otherwise
# fall back to the standard --num_samples interface used by the grader.
if [[ -f "${SAMPLE_PLAN_FILE}" ]]; then
    SAMPLING_FLAGS="--sample_plan_file ${SAMPLE_PLAN_FILE}"
    echo "Using sample plan: ${SAMPLE_PLAN_FILE}"
else
    SAMPLING_FLAGS="--num_samples ${NUM_SAMPLES}"
    echo "Using --num_samples: ${NUM_SAMPLES}"
fi

if [[ -s "${TRAIN_FILE}" ]]; then
    echo "Train file exists with $(wc -l < "${TRAIN_FILE}") rows; skipping Part A."
else
    # Single greedy pass — exactly 10K teacher calls.
    python3 dataset_generation.py \
        --teacher_model "${TEACHER}" \
        ${SAMPLING_FLAGS} \
        --output_file "${TRAIN_FILE}" \
        --rejected_output_file "${OUTPUT_DIR}/part_a_rejected.jsonl" \
        --self_consistency_k 1 \
        --temperature 0.0 \
        --max_new_tokens 2048 \
        --batch_size 32 \
        --max_model_len 4096 \
        --gpu_memory_utilization 0.85 \
        --reasoning_language english \
        --prompt_style standard
fi

python3 - <<PYEOF
import json
from collections import Counter
rows = [json.loads(l) for l in open("${TRAIN_FILE}", encoding="utf-8") if l.strip()]
print(f"Wrote {len(rows)} accepted rows -> ${TRAIN_FILE}")
print("By language:", dict(Counter(r["language"] for r in rows)))
PYEOF

echo "============================================================"
echo "Part B: Distillation Training"
echo "============================================================"

# Train Qwen2.5-1.5B-Instruct student.
python3 train_distill.py \
    --teacher_model "${TEACHER}" \
    --student_model "${STUDENT_QWEN}" \
    --train_data "${TRAIN_FILE}" \
    --output_dir "${FINAL_STUDENT_DIR}/qwen/adapter" \
    --batch_size "${TRAIN_BATCH_SIZE}" \
    --epochs "${TRAIN_EPOCHS}" \
    --lr "${TRAIN_LR}" \
    --max_length "${TRAIN_MAX_LENGTH}" \
    --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
    --gold_data "${GOLD_DATA}" \
    --max_gold_samples "${MAX_GOLD_SAMPLES}" \
    --mask_prompt_tokens \
    --use_lora \
    --lora_r "${LORA_R}" \
    --lora_alpha "${LORA_ALPHA}" \
    --lora_dropout "${LORA_DROPOUT}" \
    --model_cache_dir models/hf_cache

# Train LLaMA-3.2-1B-Instruct student.
python3 train_distill.py \
    --teacher_model "${TEACHER}" \
    --student_model "${STUDENT_LLAMA}" \
    --train_data "${TRAIN_FILE}" \
    --output_dir "${FINAL_STUDENT_DIR}/llama/adapter" \
    --batch_size "${TRAIN_BATCH_SIZE}" \
    --epochs "${TRAIN_EPOCHS}" \
    --lr "${TRAIN_LR}" \
    --max_length "${TRAIN_MAX_LENGTH}" \
    --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
    --gold_data "${GOLD_DATA}" \
    --max_gold_samples "${MAX_GOLD_SAMPLES}" \
    --mask_prompt_tokens \
    --use_lora \
    --lora_r "${LORA_R}" \
    --lora_alpha "${LORA_ALPHA}" \
    --lora_dropout "${LORA_DROPOUT}" \
    --model_cache_dir models/hf_cache

echo "============================================================"
echo "Part C: Inference and Evaluation"
echo "============================================================"

python3 inference_eval.py \
    --base_model "${STUDENT_QWEN}" \
    --adapter_path "${FINAL_STUDENT_DIR}/qwen/adapter" \
    --test_data "${TEST_FILE}" \
    --output_predictions "${OUTPUT_DIR}/predictions_qwen.jsonl" \
    --report_file "${OUTPUT_DIR}/metrics_qwen.txt" \
    --batch_size "${INFER_BATCH_SIZE}" \
    --max_new_tokens "${INFER_MAX_NEW_TOKENS}" \
    --max_input_length "${INFER_MAX_INPUT_LENGTH}" \
    --model_cache_dir models/hf_cache

python3 inference_eval.py \
    --base_model "${STUDENT_LLAMA}" \
    --adapter_path "${FINAL_STUDENT_DIR}/llama/adapter" \
    --test_data "${TEST_FILE}" \
    --output_predictions "${OUTPUT_DIR}/predictions_llama.jsonl" \
    --report_file "${OUTPUT_DIR}/metrics_llama.txt" \
    --batch_size "${INFER_BATCH_SIZE}" \
    --max_new_tokens "${INFER_MAX_NEW_TOKENS}" \
    --max_input_length "${INFER_MAX_INPUT_LENGTH}" \
    --model_cache_dir models/hf_cache

echo "Pipeline complete. Final artifacts:"
echo "  Train data:  ${TRAIN_FILE}"
echo "  Qwen adapter: ${FINAL_STUDENT_DIR}/qwen/adapter/"
echo "  Llama adapter: ${FINAL_STUDENT_DIR}/llama/adapter/"
echo "  Predictions: ${OUTPUT_DIR}/predictions_{qwen,llama}.jsonl"
echo "  Metrics:     ${OUTPUT_DIR}/metrics_{qwen,llama}.txt"
