from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


LOGGER = logging.getLogger(__name__)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LANGUAGE_LABELS = {
    "en": "English",
    "english": "English",
    "hi": "Hindi",
    "hindi": "Hindi",
    "bn": "Bengali",
    "bengali": "Bengali",
    "kn": "Kannada",
    "kannada": "Kannada",
    "ta": "Tamil",
    "tamil": "Tamil",
}
REPORT_LANGUAGES = ["English", "Hindi", "Bengali", "Kannada", "Tamil"]
ANSWER_TAG_RE = re.compile(
    r"####\s*ANSWER\s*:\s*\(?\s*([A-J])\s*\)?",
    re.IGNORECASE,
)
ANSWER_PHRASE_RE = re.compile(
    r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?\s*([A-J])\s*\)?",
    re.IGNORECASE,
)
PAREN_LETTER_RE = re.compile(r"\(([A-J])\)", re.IGNORECASE)
STANDALONE_LETTER_RE = re.compile(r"\b([A-J])\b", re.IGNORECASE)


def setup_logger(level: str) -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference + eval on test JSONL"
    )
    parser.add_argument("--base_model", required=True,
                        help="Base student model path")
    parser.add_argument("--adapter_path", default="",
                        help="Optional PEFT adapter path")
    parser.add_argument("--test_data", required=True, help="Test JSONL path")
    parser.add_argument("--output_predictions", required=True,
                        help="Predictions JSONL path")
    parser.add_argument("--report_file", required=True,
                        help="Metrics report text file")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_input_length", type=int, default=2048)
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=0,
        help="Evaluate only this many rows. 0 means all rows.",
    )
    parser.add_argument(
        "--eval_seed",
        type=int,
        default=42,
        help="Seed used when subsampling with --max_eval_samples.",
    )
    parser.add_argument("--model_cache_dir", default="models/hf_cache")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="Load base model with bitsandbytes 4-bit quantization.",
    )
    parser.add_argument(
        "--load_in_8bit",
        action="store_true",
        help="Load base model with bitsandbytes 8-bit quantization.",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser.parse_args()


def language_label(language: Any) -> str:
    raw = str(language or "").strip()
    return LANGUAGE_LABELS.get(raw.lower(), raw or "Unknown")


def option_letters(option_count: int) -> str:
    return LETTERS[:option_count] if option_count > 0 else "ABCDEFGHIJ"


def format_question(row: dict[str, Any]) -> str:
    question = str(row.get("question", "")).strip()
    options = row.get("options")
    if not isinstance(options, list) or not options:
        return question
    choices = "\n".join(
        f"({letter}) {choice}"
        for letter, choice in zip(option_letters(len(options)), options)
    )
    return f"{question}\n\n{choices}"


def build_prompt(row: dict[str, Any]) -> str:
    formatted_question = format_question(row)
    language = language_label(row.get("language"))
    valid_letters = option_letters(len(row.get("options") or []))
    return (
        "You are a careful multilingual multiple-choice question solver.\n"
        f"The question language is {language}.\n"
        f"Choose exactly one option from {', '.join(valid_letters)}.\n"
        "Write concise reasoning inside <reasoning> and </reasoning> tags, then "
        "finish with exactly one final line formatted as #### ANSWER: <LETTER>.\n\n"
        "Question:\n"
        f"{formatted_question}"
    )


def render_prompt(tokenizer, row: dict[str, Any]) -> str:
    prompt = build_prompt(row)
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"User: {prompt}\nAssistant:"


def valid_letters_for_row(row: dict[str, Any]) -> set[str]:
    options = row.get("options")
    if isinstance(options, list) and options:
        return set(option_letters(len(options)))
    return set("ABCDEFGHIJ")


def _last_nonempty_lines(text: str, count: int = 4) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-count:]


def parse_answer(text: str, valid_letters: set[str]) -> str:
    for regex in (ANSWER_TAG_RE, ANSWER_PHRASE_RE):
        matches = list(regex.finditer(text))
        for match in reversed(matches):
            letter = match.group(1).upper()
            if letter in valid_letters:
                return letter

    tail = "\n".join(_last_nonempty_lines(text))
    for regex in (PAREN_LETTER_RE, STANDALONE_LETTER_RE):
        matches = list(regex.finditer(tail))
        for match in reversed(matches):
            letter = match.group(1).upper()
            if letter in valid_letters:
                return letter
    return ""


def load_rows(
    path: str,
    max_eval_samples: int = 0,
    eval_seed: int = 42,
) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as fp:
        for line_number, line in enumerate(fp, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["_line_number"] = line_number
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    if max_eval_samples and len(rows) > max_eval_samples:
        rng = random.Random(eval_seed)
        rows = rng.sample(rows, max_eval_samples)
    return rows


def resolve_dtype() -> torch.dtype | None:
    if not torch.cuda.is_available():
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_model_and_tokenizer(args: argparse.Namespace):
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        cache_dir=args.model_cache_dir,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = resolve_dtype()
    quantization_config = None
    device_map = None
    if args.load_in_4bit or args.load_in_8bit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=args.load_in_4bit,
            load_in_8bit=args.load_in_8bit,
            bnb_4bit_compute_dtype=dtype or torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        device_map = "auto"

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        cache_dir=args.model_cache_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
        quantization_config=quantization_config,
        device_map=device_map,
    )
    if quantization_config is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

    adapter_path = Path(args.adapter_path).expanduser() if args.adapter_path else None
    if adapter_path and (adapter_path / "adapter_config.json").exists():
        from peft import PeftModel

        LOGGER.info("Loading PEFT adapter from %s", adapter_path)
        model = PeftModel.from_pretrained(model, str(adapter_path))
    elif adapter_path:
        LOGGER.warning(
            "Adapter path %s does not contain adapter_config.json; using base model only",
            adapter_path,
        )

    model.eval()
    return model, tokenizer


def model_device(model) -> torch.device:
    return next(model.parameters()).device


def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    args: argparse.Namespace,
) -> list[str]:
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.max_input_length,
    )
    device = model_device(model)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    prompt_width = encoded["input_ids"].shape[1]

    do_sample = args.temperature > 0
    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": do_sample,
        "temperature": args.temperature if do_sample else None,
        "top_p": args.top_p if do_sample else None,
        "repetition_penalty": args.repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    generation_kwargs = {
        key: value for key, value in generation_kwargs.items() if value is not None
    }

    with torch.inference_mode():
        outputs = model.generate(**encoded, **generation_kwargs)

    generations = []
    for output_ids in outputs:
        completion_ids = output_ids[prompt_width:]
        generations.append(
            tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
        )
    return generations


def gold_answer(row: dict[str, Any]) -> str:
    for key in ("answer", "gold_answer", "final_answer"):
        value = str(row.get(key, "")).strip().upper()
        if value:
            return value[:1]
    return ""


def update_metrics(
    metrics: dict[str, Any],
    row: dict[str, Any],
    prediction: str,
    gold: str,
) -> None:
    metrics["total"] += 1
    language = language_label(row.get("language"))
    subject = str(row.get("subject") or "Unknown")
    metrics["by_language"][language]["total"] += 1
    metrics["by_subject"][subject]["total"] += 1
    if prediction:
        metrics["parsed"] += 1
    else:
        metrics["unparseable"] += 1
    if gold:
        metrics["labeled"] += 1
        metrics["by_language"][language]["labeled"] += 1
        metrics["by_subject"][subject]["labeled"] += 1
        if prediction == gold:
            metrics["correct"] += 1
            metrics["by_language"][language]["correct"] += 1
            metrics["by_subject"][subject]["correct"] += 1


def pct(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator if denominator else 0.0


def build_report(metrics: dict[str, Any], args: argparse.Namespace) -> str:
    total = metrics["total"]
    labeled = metrics["labeled"]
    correct = metrics["correct"]
    parsed = metrics["parsed"]
    lines = []
    for language in REPORT_LANGUAGES:
        item = metrics["by_language"].get(language, Counter())
        lines.append(
            f"{language.upper()} ACCURACY: "
            f"{pct(item['correct'], item['labeled']):.2f}"
        )

    lines.extend([
        "",
        "Inference evaluation report",
        f"base_model: {args.base_model}",
        f"adapter_path: {args.adapter_path or '(none)'}",
        f"test_data: {args.test_data}",
        f"total_rows: {total}",
        f"labeled_rows: {labeled}",
        f"parsed_rows: {parsed}",
        f"unparseable_rows: {metrics['unparseable']}",
        f"accuracy: {pct(correct, labeled):.2f}",
        f"parse_rate: {pct(parsed, total):.2f}",
        "",
        "By language:",
    ])

    language_scores = []
    for language in sorted(metrics["by_language"]):
        item = metrics["by_language"][language]
        acc = pct(item["correct"], item["labeled"])
        language_scores.append(acc)
        lines.append(
            f"  {language}: accuracy={acc:.2f} "
            f"correct={item['correct']} labeled={item['labeled']} total={item['total']}"
        )
    if language_scores:
        lines.append(f"macro_language_accuracy: {sum(language_scores) / len(language_scores):.2f}")

    lines.extend(["", "Top subjects by count:"])
    subjects = sorted(
        metrics["by_subject"].items(),
        key=lambda kv: (-kv[1]["total"], kv[0]),
    )
    for subject, item in subjects[:30]:
        acc = pct(item["correct"], item["labeled"])
        lines.append(
            f"  {subject}: accuracy={acc:.2f} "
            f"correct={item['correct']} labeled={item['labeled']} total={item['total']}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.load_in_4bit and args.load_in_8bit:
        raise ValueError("Use at most one of --load_in_4bit and --load_in_8bit")

    rows = load_rows(args.test_data, args.max_eval_samples, args.eval_seed)
    LOGGER.info("Loaded %d test rows from %s", len(rows), args.test_data)
    model, tokenizer = load_model_and_tokenizer(args)

    output_path = Path(args.output_predictions)
    report_path = Path(args.report_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, Any] = {
        "total": 0,
        "labeled": 0,
        "correct": 0,
        "parsed": 0,
        "unparseable": 0,
        "by_language": defaultdict(Counter),
        "by_subject": defaultdict(Counter),
    }

    with output_path.open("w", encoding="utf-8") as out_fp:
        progress = tqdm(range(0, len(rows), args.batch_size), desc="Student inference")
        for start in progress:
            batch_rows = rows[start:start + args.batch_size]
            prompts = [render_prompt(tokenizer, row) for row in batch_rows]
            generations = generate_batch(model, tokenizer, prompts, args)
            for offset, (row, generation) in enumerate(zip(batch_rows, generations)):
                index = start + offset
                valid_letters = valid_letters_for_row(row)
                prediction = parse_answer(generation, valid_letters)
                gold = gold_answer(row)
                correct = bool(gold and prediction == gold)
                update_metrics(metrics, row, prediction, gold)

                record = {
                    "id": row.get("id", index),
                    "line_number": row.get("_line_number"),
                    "question": row.get("question"),
                    "options": row.get("options"),
                    "language": row.get("language"),
                    "subject": row.get("subject"),
                    "gold_answer": gold,
                    "prediction": prediction,
                    "correct": correct,
                    "raw_generation": generation,
                }
                out_fp.write(json.dumps(record, ensure_ascii=False) + "\n")

            progress.set_postfix({
                "acc": f"{pct(metrics['correct'], metrics['labeled']):.2f}",
                "parsed": metrics["parsed"],
            })

    report = build_report(metrics, args)
    report_path.write_text(report, encoding="utf-8")
    LOGGER.info("Wrote predictions to %s", output_path)
    LOGGER.info("Wrote report to %s", report_path)


if __name__ == "__main__":
    main()
