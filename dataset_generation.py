from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import logging
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

if TYPE_CHECKING:
    from datasets import Dataset


LOGGER = logging.getLogger(__name__)
LANGUAGES = ["english", "hindi", "bengali", "kannada", "tamil"]
LANGUAGE_LABELS = {
    "en": "English",
    "english": "English",
    "hindi": "Hindi",
    "bengali": "Bengali",
    "kannada": "Kannada",
    "tamil": "Tamil",
}
MAX_TRAIN_SAMPLES = 10_000
ANSWER_RE = re.compile(
    r"####\s*ANSWER\s*:\s*\(?\s*([A-J])\s*\)?",
    re.IGNORECASE,
)
ANSWER_LINE_RE = re.compile(
    r"(?im)^\s*####\s*ANSWER\s*:\s*\(?\s*([A-J])\s*\)?\s*$",
    re.IGNORECASE,
)
ANSWER_FALLBACK_RE = re.compile(
    r"(?:final\s+answer|answer|option)(?:\s+is)?\s*[:\-]?"
    r"\s*\(?\s*([A-J])\s*\)?(?:\s*[.)]?\s*)$",
    re.IGNORECASE,
)
REASONING_BLOCK_RE = re.compile(
    r"<reasoning>(.*?)</reasoning>",
    re.IGNORECASE | re.DOTALL,
)


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def setup_logger(level: str) -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )


def _options_to_text(options: list[str]) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "\n".join(
        f"({letters[idx]}) {_clean_text_for_prompt(str(choice))}"
        for idx, choice in enumerate(options)
    )


def sample_datasets(
        samples_per_language: list[int],
        split: str = "test",
        seed: int = 42,
        include_subject_regex: str = "",
        exclude_subject_regex: str = "",
        subject_tier_regexes: str = "",
        include_source_regex: str = "",
        exclude_source_regex: str = "",
) -> Dataset:
    """Fetch and sample the requested number of rows for each language."""
    from datasets import concatenate_datasets

    from data.mmlupro import MMLUPro

    if len(samples_per_language) != len(LANGUAGES):
        raise ValueError(
            "--num_samples must contain 5 comma-separated integers for "
            "english,hindi,bengali,kannada,tamil"
        )
    if any(count < 0 for count in samples_per_language):
        raise ValueError("--num_samples values must be >= 0")
    if sum(samples_per_language) <= 0:
        raise ValueError("--num_samples must request at least one sample")
    if sum(samples_per_language) > MAX_TRAIN_SAMPLES:
        raise ValueError(
            f"--num_samples total must not exceed {MAX_TRAIN_SAMPLES}"
        )

    include_subject_re = (
        re.compile(include_subject_regex) if include_subject_regex else None
    )
    exclude_subject_re = (
        re.compile(exclude_subject_regex) if exclude_subject_regex else None
    )
    subject_tier_res = [
        re.compile(pattern.strip())
        for pattern in subject_tier_regexes.split(";;")
        if pattern.strip()
    ]
    include_source_re = (
        re.compile(include_source_regex) if include_source_regex else None
    )
    exclude_source_re = (
        re.compile(exclude_source_regex) if exclude_source_regex else None
    )

    def row_matches_filters(row: dict[str, Any]) -> bool:
        subject = str(row.get("subject", ""))
        source = str(row.get("source_dataset", row.get("source", "")))
        if include_subject_re and not include_subject_re.search(subject):
            return False
        if exclude_subject_re and exclude_subject_re.search(subject):
            return False
        if include_source_re and not include_source_re.search(source):
            return False
        if exclude_source_re and exclude_source_re.search(source):
            return False
        return True

    sampled_datasets = []
    language_counts = list(zip(LANGUAGES, samples_per_language))
    for language, count in tqdm(
        language_counts,
        desc="Loading/sampling languages",
        unit="lang",
    ):
        if count == 0:
            continue

        dataset = MMLUPro(
            language=language,
            split=split,
            logger=LOGGER,
        ).load_mmlu_pro(unified=True)

        if subject_tier_res:
            dataset = dataset.add_column("__sample_id", list(range(len(dataset))))

        if any((
            include_subject_re,
            exclude_subject_re,
            include_source_re,
            exclude_source_re,
        )):
            original_len = len(dataset)
            dataset = dataset.filter(row_matches_filters)
            LOGGER.info(
                "Filtered language=%s from %d to %d rows",
                language,
                original_len,
                len(dataset),
            )

        if subject_tier_res:
            selected_parts = []
            selected_ids = set()
            remaining = count
            for tier_index, tier_re in enumerate(subject_tier_res, start=1):
                if remaining == 0:
                    break

                def row_matches_tier(row: dict[str, Any]) -> bool:
                    if row["__sample_id"] in selected_ids:
                        return False
                    return bool(tier_re.search(str(row.get("subject", ""))))

                tier_dataset = dataset.filter(row_matches_tier)
                tier_available = len(tier_dataset)
                tier_take = min(remaining, tier_available)
                LOGGER.info(
                    "Tier %d for language=%s has %d available; taking %d",
                    tier_index,
                    language,
                    tier_available,
                    tier_take,
                )
                if tier_take == 0:
                    continue

                tier_sample = (
                    tier_dataset
                    .shuffle(seed=seed + tier_index)
                    .select(range(tier_take))
                )
                selected_ids.update(tier_sample["__sample_id"])
                selected_parts.append(tier_sample)
                remaining -= tier_take

            if remaining:
                raise ValueError(
                    f"Requested {count} {language} samples, but subject tiers "
                    f"provided only {count - remaining}; add a broader final "
                    "tier such as .* or reduce --num_samples"
                )

            if len(selected_parts) == 1:
                language_sample = selected_parts[0]
            else:
                language_sample = concatenate_datasets(selected_parts)
            language_sample = language_sample.remove_columns("__sample_id")
            language_sample = language_sample.shuffle(seed=seed)
        else:
            if count > len(dataset):
                raise ValueError(
                    f"Requested {count} {language} samples, "
                    f"but only {len(dataset)} are available"
                )

            language_sample = dataset.shuffle(seed=seed).select(range(count))
        sampled_datasets.append(language_sample)
        LOGGER.info("Sampled %d rows for language=%s", count, language)

    if len(sampled_datasets) == 1:
        return sampled_datasets[0]

    return concatenate_datasets(sampled_datasets).shuffle(seed=seed)


def sample_dataset_from_plan(
        sample_plan_file: str,
        split: str = "test",
        seed: int = 42,
) -> Dataset:
    """Sample exact language/subject counts from a JSON budget plan."""
    from datasets import concatenate_datasets

    from data.mmlupro import MMLUPro

    plan_path = Path(sample_plan_file)
    with plan_path.open("r", encoding="utf-8") as fp:
        plan = json.load(fp)

    language_subject_counts = plan.get("language_subject_counts")
    if not isinstance(language_subject_counts, dict):
        raise ValueError(
            "--sample_plan_file must contain a language_subject_counts object"
        )

    normalized_language_subject_counts: dict[str, dict[str, int]] = {}
    total_requested = 0
    for language, subject_counts in language_subject_counts.items():
        normalized_language = "english" if language == "en" else language
        if normalized_language not in LANGUAGES:
            raise ValueError(f"Unknown language in sample plan: {language}")
        if not isinstance(subject_counts, dict):
            raise ValueError(
                f"Sample plan for language={language} must be an object"
            )
        for subject, count in subject_counts.items():
            if not isinstance(count, int) or count < 0:
                raise ValueError(
                    f"Sample plan count for {language}/{subject} must be "
                    "a non-negative integer"
                )
            normalized_subject_counts = normalized_language_subject_counts.setdefault(
                normalized_language,
                {},
            )
            normalized_subject_counts[subject] = (
                normalized_subject_counts.get(subject, 0) + count
            )
            total_requested += count

    if total_requested <= 0:
        raise ValueError("--sample_plan_file must request at least one sample")
    if total_requested > MAX_TRAIN_SAMPLES:
        raise ValueError(
            f"--sample_plan_file total must not exceed {MAX_TRAIN_SAMPLES}"
        )

    sampled_parts = []
    for language in tqdm(
        LANGUAGES,
        desc="Loading/sampling languages",
        unit="lang",
    ):
        subject_counts = normalized_language_subject_counts.get(language, {})
        subject_counts = {
            subject: count
            for subject, count in subject_counts.items()
            if count > 0
        }
        if not subject_counts:
            continue

        dataset = MMLUPro(
            language=language,
            split=split,
            logger=LOGGER,
        ).load_mmlu_pro(unified=True)
        dataset = dataset.add_column("__sample_id", list(range(len(dataset))))

        for subject_index, (subject, count) in enumerate(
            sorted(subject_counts.items()),
            start=1,
        ):
            subject_dataset = dataset.filter(
                lambda row, subject=subject: row.get("subject") == subject
            )
            if count > len(subject_dataset):
                raise ValueError(
                    f"Requested {count} {language}/{subject} samples, "
                    f"but only {len(subject_dataset)} are available"
                )

            subject_sample = (
                subject_dataset
                .shuffle(seed=seed + subject_index)
                .select(range(count))
                .remove_columns("__sample_id")
            )
            sampled_parts.append(subject_sample)
            LOGGER.info(
                "Sampled %d rows for language=%s subject=%s",
                count,
                language,
                subject,
            )

    if len(sampled_parts) == 1:
        return sampled_parts[0]

    return concatenate_datasets(sampled_parts).shuffle(seed=seed)


def format_teacher_prompt(
    instruction: str,
    language: str,
    reasoning_language: str = "native",
    prompt_style: str = "standard",
) -> str:
    """Build a language-aware prompt that enforces reasoning and final answer."""
    question_language_label = LANGUAGE_LABELS.get(
        str(language).strip().lower(),
        str(language).strip() or "the question language",
    )
    if reasoning_language == "english":
        reasoning_language_label = "English"
    elif reasoning_language == "native":
        reasoning_language_label = question_language_label
    else:
        raise ValueError("--reasoning_language must be 'native' or 'english'")

    if prompt_style == "standard":
        style_rules = (
            f"1. Write concise reasoning in {reasoning_language_label}. Use at "
            "most 5 short sentences.\n"
            "2. Put all reasoning inside <reasoning> and </reasoning> tags.\n"
            "3. After </reasoning>, write exactly one final answer line in this "
            "format: #### ANSWER: <LETTER>\n"
            "4. <LETTER> must be one of the option letters shown in the question. "
            "Do not include the option text on the final answer line.\n"
            "5. If two options sound similar, choose the most precise option "
            "letter, not a vague paraphrase. Do not repeat phrases.\n"
        )
    elif prompt_style == "translate_solve":
        style_rules = (
            "1. If the question or options are not English, internally translate "
            "their meaning to English before solving.\n"
            f"2. Write concise reasoning in {reasoning_language_label}. Use at "
            "most 5 short sentences.\n"
            "3. Match your conclusion to the exact option text and choose the "
            "most specific correct option letter.\n"
            "4. Put all reasoning inside <reasoning> and </reasoning> tags.\n"
            "5. After </reasoning>, write exactly one final answer line in this "
            "format: #### ANSWER: <LETTER>\n"
            "6. Do not repeat phrases, do not include option text on the final "
            "answer line, and do not mention uncertainty.\n"
        )
    elif prompt_style == "direct":
        style_rules = (
            "1. Solve the MCQ directly. Use the options to identify the exact "
            "best answer, not just a plausible explanation.\n"
            f"2. Write only 1-3 short reasoning sentences in "
            f"{reasoning_language_label} inside <reasoning> tags.\n"
            "3. After </reasoning>, write exactly one final answer line in this "
            "format: #### ANSWER: <LETTER>\n"
            "4. Do not repeat phrases and do not include option text on the "
            "final answer line.\n"
        )
    else:
        raise ValueError(
            "--prompt_style must be 'standard', 'translate_solve', or 'direct'"
        )

    return (
        "You are a careful multilingual multiple-choice question solver.\n"
        f"The question is written in {question_language_label}.\n\n"
        "Follow these rules strictly:\n"
        f"{style_rules}\n"
        "Question:\n"
        f"{instruction}"
    )


def _compile_optional_regex(pattern: str) -> re.Pattern[str]:
    pattern = pattern.strip()
    if not pattern or pattern == "*":
        pattern = ".*"
    return re.compile(pattern)


def _parse_reasoning_language_overrides(
    raw_value: str,
) -> list[tuple[re.Pattern[str], re.Pattern[str], str]]:
    """Parse language:subject=reasoning rules used to route prompts."""
    overrides = []
    for raw_rule in raw_value.split(";;"):
        rule = raw_rule.strip()
        if not rule:
            continue

        if "=" not in rule or ":" not in rule.split("=", 1)[0]:
            raise ValueError(
                "--reasoning_language_overrides rules must look like "
                "language_regex:subject_regex=native_or_english"
            )

        selector, reasoning_language = rule.rsplit("=", 1)
        language_pattern, subject_pattern = selector.split(":", 1)
        reasoning_language = reasoning_language.strip().lower()
        if reasoning_language not in {"native", "english"}:
            raise ValueError(
                "--reasoning_language_overrides values must be native or english"
            )

        overrides.append((
            _compile_optional_regex(language_pattern),
            _compile_optional_regex(subject_pattern),
            reasoning_language,
        ))
    return overrides


def _reasoning_language_for_row(
    row: dict[str, Any],
    default_reasoning_language: str,
    overrides: list[tuple[re.Pattern[str], re.Pattern[str], str]],
) -> str:
    language = str(row.get("language", "")).strip().lower()
    language_label = LANGUAGE_LABELS.get(language, language).strip().lower()
    language_rule_text = f"{language} {language_label}".strip()
    subject = str(row.get("subject", ""))
    for language_re, subject_re, reasoning_language in overrides:
        if language_re.search(language_rule_text) and subject_re.search(subject):
            return reasoning_language
    return default_reasoning_language


def _extract_answer(raw_generation: str) -> str:
    answer_match = ANSWER_RE.search(raw_generation)
    if answer_match:
        return answer_match.group(1).upper()

    for line in reversed(raw_generation.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue

        fallback_match = ANSWER_FALLBACK_RE.search(stripped)
        if fallback_match:
            return fallback_match.group(1).upper()

        bare_letter_match = re.fullmatch(
            r"\(?\s*([A-J])\s*\)?\.?",
            stripped,
            flags=re.IGNORECASE,
        )
        if bare_letter_match:
            return bare_letter_match.group(1).upper()

    return ""


def _canonicalize_teacher_generation(
    raw_generation: str,
    final_answer: str,
) -> str:
    """Normalize accepted teacher text without changing the answer content."""
    text = str(raw_generation).strip()
    answer = str(final_answer).strip().upper()[:1]
    if not text or not answer:
        return text

    answer_matches = list(ANSWER_LINE_RE.finditer(text))
    canonical_answer_line = f"#### ANSWER: {answer}"
    if answer_matches:
        answer_match = answer_matches[-1]
        text = (
            text[:answer_match.start()]
            + canonical_answer_line
            + text[answer_match.end():]
        )
    else:
        text = text.rstrip() + f"\n{canonical_answer_line}"

    lower_text = text.lower()
    if "<reasoning>" in lower_text and "</reasoning>" not in lower_text:
        answer_matches = list(ANSWER_LINE_RE.finditer(text))
        if answer_matches:
            answer_match = answer_matches[-1]
            before_answer = text[:answer_match.start()].rstrip()
            answer_and_after = text[answer_match.start():].lstrip()
            text = f"{before_answer}\n</reasoning>\n{answer_and_after}"

    return text.strip()


def _is_bare_answer_line(line: str) -> bool:
    return bool(re.fullmatch(
        r"\(?\s*([A-J])\s*\)?\.?",
        line,
        flags=re.IGNORECASE,
    ))


def _extract_reasoning(raw_generation: str) -> str:
    reasoning_match = REASONING_BLOCK_RE.search(raw_generation)
    if reasoning_match:
        return reasoning_match.group(1).strip()

    reasoning_lines = []
    for line in raw_generation.splitlines():
        stripped = line.strip()
        if ANSWER_RE.search(stripped):
            continue
        if ANSWER_FALLBACK_RE.search(stripped):
            continue
        if _is_bare_answer_line(stripped):
            continue
        reasoning_lines.append(line)
    return "\n".join(reasoning_lines).strip()


def generate_and_parse(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
) -> dict[str, str]:
    """Query teacher model once and extract instruction/reasoning/final answer."""
    from utils import prompt_vllm

    generation = prompt_vllm(
        model,
        tokenizer,
        [[{"role": "user", "content": prompt}]],
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        use_tqdm=False,
    )[0].strip()

    final_answer = _extract_answer(generation)
    generation = _canonicalize_teacher_generation(generation, final_answer)
    return {
        "reasoning": _extract_reasoning(generation),
        "final_answer": final_answer,
        "raw_generation": generation,
    }


def _parse_generation(raw_generation: str) -> dict[str, str]:
    raw_generation = raw_generation.strip()
    final_answer = _extract_answer(raw_generation)
    raw_generation = _canonicalize_teacher_generation(
        raw_generation,
        final_answer,
    )
    return {
        "reasoning": _extract_reasoning(raw_generation),
        "final_answer": final_answer,
        "raw_generation": raw_generation,
    }


def _aggregate_self_consistency(
    raw_generations: list[str],
) -> dict[str, Any]:
    """Vote across k samples; return majority answer, margin, chosen sample."""
    from collections import Counter

    parsed_samples = [_parse_generation(gen) for gen in raw_generations]
    answers = [p["final_answer"] for p in parsed_samples]
    parsed_answers = [a for a in answers if a]

    if not parsed_answers:
        chosen = parsed_samples[0]
        return {
            "reasoning": chosen["reasoning"],
            "final_answer": "",
            "raw_generation": chosen["raw_generation"],
            "sc_majority": "",
            "sc_margin": 0,
            "sc_total": len(parsed_samples),
            "sc_answers": answers,
        }

    counts = Counter(parsed_answers)
    majority, majority_count = counts.most_common(1)[0]

    # Pick the shortest sample whose answer == majority (cleaner reasoning)
    chosen_idx = min(
        (i for i, p in enumerate(parsed_samples) if p["final_answer"] == majority),
        key=lambda i: len(parsed_samples[i]["raw_generation"]),
    )
    chosen = parsed_samples[chosen_idx]

    return {
        "reasoning": chosen["reasoning"],
        "final_answer": majority,
        "raw_generation": chosen["raw_generation"],
        "sc_majority": majority,
        "sc_margin": majority_count,
        "sc_total": len(parsed_samples),
        "sc_answers": answers,
    }


def _batched(items: list[dict[str, Any]], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def _clean_text_for_prompt(text: str) -> str:
    text = re.sub(r"([.\-_=])\1{20,}", r"\1\1\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _count_prompt_tokens(tokenizer, prompt: str) -> int:
    from utils import build_vllm_prompt

    rendered_prompt = build_vllm_prompt(
        tokenizer,
        [{"role": "user", "content": prompt}],
    )
    try:
        return len(tokenizer.encode(rendered_prompt, add_special_tokens=False))
    except TypeError:
        return len(tokenizer.encode(rendered_prompt))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query teacher and build train corpus JSONL"
    )
    parser.add_argument(
        "--teacher_model",
        required=True,
        help="Hugging Face path to the teacher model",
    )
    parser.add_argument(
        "--num_samples",
        type=str,
        default="",
        help=(
            "Comma-separated sample counts for english,hindi,bengali,"
            "kannada,tamil. Required unless --sample_plan_file is set."
        ),
    )
    parser.add_argument(
        "--sample_plan_file",
        default="",
        help=(
            "Optional JSON plan with exact language_subject_counts. When set, "
            "--num_samples and subject/source filters are ignored for sampling."
        ),
    )
    parser.add_argument(
        "--output_file",
        required=True,
        help="Output JSONL path for train corpus",
    )
    parser.add_argument(
        "--rejected_output_file",
        default="",
        help=(
            "Optional JSONL path for rows skipped as too_long, unparseable, "
            "or incorrect. Useful for prompt/debug pilots."
        ),
    )
    parser.add_argument("--split", default="test", help="Dataset split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--include_subject_regex",
        default="",
        help="Only sample rows whose subject matches this Python regex",
    )
    parser.add_argument(
        "--exclude_subject_regex",
        default="",
        help="Skip rows whose subject matches this Python regex",
    )
    parser.add_argument(
        "--subject_tier_regexes",
        default="",
        help=(
            "Ordered subject regex tiers separated by ';;'. When set, the "
            "sampler fills each language from tier 1 first, then tier 2, etc. "
            "Use a final .* tier to spend the full requested budget."
        ),
    )
    parser.add_argument(
        "--include_source_regex",
        default="",
        help="Only sample rows whose source/source_dataset matches this regex",
    )
    parser.add_argument(
        "--exclude_source_regex",
        default="",
        help="Skip rows whose source/source_dataset matches this regex",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Number of prompts to send to vLLM per generation call",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=2048,
        help=(
            "Maximum teacher tokens per generated sample. The assignment "
            "caps generation at 2048 tokens per question, so greedy (k=1) "
            "uses the full budget here; if you switch to SC k>1, lower this "
            "so max_new_tokens * k <= 2048."
        ),
    )
    parser.add_argument(
        "--min_new_tokens",
        type=int,
        default=128,
        help=(
            "Minimum generation budget required after tokenizing a prompt. "
            "Rows with less available room are skipped before teacher calls."
        ),
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=4096,
        help=(
            "Maximum vLLM context length. Qwen2.5 defaults to 32768, which "
            "can leave no KV-cache memory on smaller GPUs."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Teacher sampling temperature",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=1.0,
        help="Teacher nucleus sampling parameter",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.0,
        help="vLLM repetition penalty; values above 1.0 discourage loops",
    )
    parser.add_argument(
        "--reasoning_language",
        default="native",
        choices=["native", "english"],
        help=(
            "Language to use for teacher reasoning. Native may be a bonus "
            "signal, but English can improve teacher answer quality."
        ),
    )
    parser.add_argument(
        "--reasoning_language_overrides",
        default="",
        help=(
            "Optional ordered routing rules separated by ';;'. Each rule is "
            "language_regex:subject_regex=native_or_english and overrides "
            "--reasoning_language for matching rows. The language regex is "
            "matched against both dataset code and label, so 'english' also "
            "matches rows whose language is stored as 'en'. Use * as a "
            "wildcard."
        ),
    )
    parser.add_argument(
        "--prompt_style",
        default="standard",
        choices=["standard", "translate_solve", "direct"],
        help="Teacher prompting strategy",
    )
    parser.add_argument(
        "--filter_incorrect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Skip rows where the parsed teacher answer does not match gold. "
            "Use --no-filter_incorrect to keep them."
        ),
    )
    parser.add_argument(
        "--self_consistency_k",
        type=int,
        default=1,
        help=(
            "Number of teacher samples per question. k>1 enables self-"
            "consistency voting BUT each sample counts against the 10K "
            "teacher-call budget (Part A clarification 2026-04-26): SC@4 on "
            "10K questions = 40K calls = 4x over budget. Default k=1 (greedy) "
            "is the budget-compliant choice. Per-question total tokens stay "
            "<=2048 when max_new_tokens * k <= 2048."
        ),
    )
    parser.add_argument(
        "--sc_temperature",
        type=float,
        default=0.7,
        help="Sampling temperature used when --self_consistency_k > 1",
    )
    parser.add_argument(
        "--sc_top_p",
        type=float,
        default=0.95,
        help="Nucleus sampling top_p used when --self_consistency_k > 1",
    )
    parser.add_argument(
        "--sc_min_margin",
        type=int,
        default=0,
        help=(
            "Minimum number of votes the majority answer must receive to be "
            "accepted. 0 disables the threshold (any majority is kept)."
        ),
    )
    parser.add_argument(
        "--drop_low_margin",
        action="store_true",
        help=(
            "When set with --self_consistency_k>1, rows whose majority margin "
            "is below --sc_min_margin are written to the rejected file."
        ),
    )
    parser.add_argument(
        "--drop_unparseable",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Skip rows where no final answer can be parsed. Use "
            "--no-drop_unparseable to keep them."
        ),
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.85,
        help="Target fraction of GPU memory for vLLM; lower if startup fails",
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=1,
        help="vLLM tensor parallel size",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "half", "float16", "bfloat16", "float", "float32"],
        help="vLLM model dtype",
    )
    parser.add_argument(
        "--quantization",
        default="",
        help=(
            "Optional vLLM quantization method, e.g. bitsandbytes. "
            "Leave empty for normal loading."
        ),
    )
    parser.add_argument(
        "--load_format",
        default="auto",
        help=(
            "Optional vLLM load format. For bitsandbytes, use "
            "--load_format bitsandbytes."
        ),
    )
    parser.add_argument(
        "--cpu_offload_gb",
        type=float,
        default=0.0,
        help=(
            "GiB of model weights to offload to CPU. Useful when the 7B "
            "teacher does not leave enough GPU memory for KV cache."
        ),
    )
    parser.add_argument(
        "--enforce_eager",
        action="store_true",
        help="Disable CUDA graphs in vLLM to reduce extra memory overhead.",
    )
    parser.add_argument(
        "--model_cache_dir",
        default="models/hf_cache",
        help=(
            "Directory where vLLM/Hugging Face model files are cached. "
            "The script downloads here on the first run and automatically "
            "uses cached files on later runs."
        ),
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser.parse_args()


def _parse_num_samples(raw_value: str) -> list[int]:
    parts = [part.strip() for part in raw_value.split(",") if part.strip()]
    if len(parts) != len(LANGUAGES):
        raise ValueError(
            "--num_samples must contain exactly 5 comma-separated integers "
            "for english,hindi,bengali,kannada,tamil"
        )

    try:
        counts = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError(
            "--num_samples must contain only integers"
        ) from exc

    if any(count < 0 for count in counts):
        raise ValueError("--num_samples values must be >= 0")

    return counts


def _normalize_gold_answer(row: dict[str, Any]) -> str:
    return str(row.get("answer", "")).strip().upper()[:1]


def _build_instruction(row: dict[str, Any]) -> str:
    options = row["options"]
    if not isinstance(options, list):
        options = list(options)
    question = _clean_text_for_prompt(str(row["question"]))
    return f"{question}\n\n{_options_to_text(options)}"


def main() -> None:
    start_time = time.perf_counter()
    args = parse_args()
    setup_logger(args.log_level)

    if args.sample_plan_file:
        samples_per_language = []
    else:
        if not args.num_samples:
            raise ValueError(
                "--num_samples is required unless --sample_plan_file is set"
            )
        samples_per_language = _parse_num_samples(args.num_samples)
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be > 0")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be > 0")
    if args.min_new_tokens <= 0:
        raise ValueError("--min_new_tokens must be > 0")
    if args.max_model_len <= 0:
        raise ValueError("--max_model_len must be > 0")
    if args.max_model_len <= args.min_new_tokens:
        raise ValueError("--max_model_len must be greater than --min_new_tokens")
    if args.cpu_offload_gb < 0:
        raise ValueError("--cpu_offload_gb must be >= 0")
    if args.repetition_penalty <= 0:
        raise ValueError("--repetition_penalty must be > 0")
    if args.self_consistency_k < 1:
        raise ValueError("--self_consistency_k must be >= 1")
    use_sc = args.self_consistency_k > 1
    if use_sc and args.max_new_tokens * args.self_consistency_k > 2048:
        LOGGER.warning(
            "max_new_tokens * self_consistency_k = %d exceeds the 2048-token "
            "per-question budget; consider lowering --max_new_tokens",
            args.max_new_tokens * args.self_consistency_k,
        )
    reasoning_language_overrides = _parse_reasoning_language_overrides(
        args.reasoning_language_overrides
    )

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path = Path(args.rejected_output_file) if args.rejected_output_file else None
    if rejected_path is not None:
        rejected_path.parent.mkdir(parents=True, exist_ok=True)

    if args.sample_plan_file:
        if any((
            args.include_subject_regex,
            args.exclude_subject_regex,
            args.subject_tier_regexes,
            args.include_source_regex,
            args.exclude_source_regex,
        )):
            LOGGER.warning(
                "Ignoring subject/source sampling filters because "
                "--sample_plan_file is set"
            )
        sampled = sample_dataset_from_plan(
            sample_plan_file=args.sample_plan_file,
            split=args.split,
            seed=args.seed,
        )
    else:
        sampled = sample_datasets(
            samples_per_language=samples_per_language,
            split=args.split,
            seed=args.seed,
            include_subject_regex=args.include_subject_regex,
            exclude_subject_regex=args.exclude_subject_regex,
            subject_tier_regexes=args.subject_tier_regexes,
            include_source_regex=args.include_source_regex,
            exclude_source_regex=args.exclude_source_regex,
        )
    LOGGER.info("Collected %d samples", len(sampled))

    from utils import load_vllm_llm, prompt_vllm

    teacher, tokenizer = load_vllm_llm(
        model_id=args.teacher_model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
        quantization=args.quantization or None,
        load_format=args.load_format,
        cpu_offload_gb=args.cpu_offload_gb,
        enforce_eager=args.enforce_eager,
        model_cache_dir=args.model_cache_dir,
    )

    written = 0
    skipped_unparseable = 0
    skipped_incorrect = 0
    skipped_too_long = 0
    rows = list(sampled)

    with ExitStack() as stack:
        fp = stack.enter_context(output_path.open("w", encoding="utf-8"))
        rejected_fp = (
            stack.enter_context(rejected_path.open("w", encoding="utf-8"))
            if rejected_path is not None
            else None
        )

        def write_rejected(record: dict[str, Any]) -> None:
            if rejected_fp is not None:
                rejected_fp.write(json.dumps(record, ensure_ascii=False) + "\n")

        def build_rejection_record(
            row: dict[str, Any],
            question_with_choices: str,
            prompt: str,
            reason: str,
            reasoning_language: str,
            parsed: dict[str, str] | None = None,
            prompt_tokens: int | None = None,
            available_new_tokens: int | None = None,
        ) -> dict[str, Any]:
            record = {
                "rejection_reason": reason,
                "question": question_with_choices,
                "gold_answer": _normalize_gold_answer(row),
                "language": row["language"],
                "subject": row.get("subject"),
                "reasoning_language": reasoning_language,
                "prompt": prompt,
            }
            if prompt_tokens is not None:
                record["prompt_tokens"] = prompt_tokens
            if available_new_tokens is not None:
                record["available_new_tokens"] = available_new_tokens
            if parsed is not None:
                record.update({
                    "reasoning": parsed["reasoning"],
                    "final_answer": parsed["final_answer"],
                    "teacher_generation": parsed["raw_generation"],
                })
                for sc_key in ("sc_margin", "sc_total", "sc_answers"):
                    if sc_key in parsed:
                        record[sc_key] = parsed[sc_key]
            return record

        with tqdm(
            total=len(rows),
            desc="Teacher generation",
            unit="sample",
            dynamic_ncols=True,
        ) as progress:
            def update_progress() -> None:
                progress.set_postfix(
                    written=written,
                    too_long=skipped_too_long,
                    unparseable=skipped_unparseable,
                    incorrect=skipped_incorrect,
                    refresh=False,
                )
                progress.update(1)

            for batch_index, batch_rows in enumerate(
                _batched(rows, args.batch_size),
                start=1,
            ):
                prompts = []
                questions_with_choices = []
                prompt_reasoning_languages = []
                rows_to_generate = []
                available_new_tokens = []
                for row in batch_rows:
                    question_with_choices = _build_instruction(row)
                    row_reasoning_language = _reasoning_language_for_row(
                        row,
                        args.reasoning_language,
                        reasoning_language_overrides,
                    )
                    prompt = format_teacher_prompt(
                        question_with_choices,
                        row["language"],
                        reasoning_language=row_reasoning_language,
                        prompt_style=args.prompt_style,
                    )
                    prompt_tokens = _count_prompt_tokens(tokenizer, prompt)
                    max_available_tokens = args.max_model_len - prompt_tokens

                    if max_available_tokens < args.min_new_tokens:
                        skipped_too_long += 1
                        write_rejected(build_rejection_record(
                            row=row,
                            question_with_choices=question_with_choices,
                            prompt=prompt,
                            reason="too_long",
                            reasoning_language=row_reasoning_language,
                            prompt_tokens=prompt_tokens,
                            available_new_tokens=max_available_tokens,
                        ))
                        LOGGER.warning(
                            "Skipping row with prompt_tokens=%d and only %d "
                            "available generation tokens "
                            "(language=%s subject=%s)",
                            prompt_tokens,
                            max_available_tokens,
                            row.get("language"),
                            row.get("subject"),
                        )
                        update_progress()
                        continue

                    rows_to_generate.append(row)
                    questions_with_choices.append(question_with_choices)
                    prompt_reasoning_languages.append(row_reasoning_language)
                    prompts.append(prompt)
                    available_new_tokens.append(max_available_tokens)

                if not prompts:
                    LOGGER.info(
                        "Processed batch %d; written=%d skipped_too_long=%d "
                        "skipped_unparseable=%d skipped_incorrect=%d",
                        batch_index,
                        written,
                        skipped_too_long,
                        skipped_unparseable,
                        skipped_incorrect,
                    )
                    continue

                batch_max_new_tokens = min(
                    args.max_new_tokens,
                    min(available_new_tokens),
                )

                gen_temperature = args.sc_temperature if use_sc else args.temperature
                gen_top_p = args.sc_top_p if use_sc else args.top_p

                generations = prompt_vllm(
                    teacher,
                    tokenizer,
                    [
                        [{"role": "user", "content": prompt}]
                        for prompt in prompts
                    ],
                    max_new_tokens=batch_max_new_tokens,
                    temperature=gen_temperature,
                    top_p=gen_top_p,
                    repetition_penalty=args.repetition_penalty,
                    use_tqdm=False,
                    n=args.self_consistency_k,
                )

                for (
                    row,
                    question_with_choices,
                    prompt,
                    row_reasoning_language,
                    generation,
                ) in zip(
                    rows_to_generate,
                    questions_with_choices,
                    prompts,
                    prompt_reasoning_languages,
                    generations,
                ):
                    if use_sc:
                        parsed = _aggregate_self_consistency(generation)
                    else:
                        parsed = _parse_generation(generation)
                        parsed["sc_majority"] = parsed["final_answer"]
                        parsed["sc_margin"] = 1 if parsed["final_answer"] else 0
                        parsed["sc_total"] = 1
                        parsed["sc_answers"] = [parsed["final_answer"]]
                    gold_answer = _normalize_gold_answer(row)

                    if args.drop_unparseable and not parsed["final_answer"]:
                        skipped_unparseable += 1
                        write_rejected(build_rejection_record(
                            row=row,
                            question_with_choices=question_with_choices,
                            prompt=prompt,
                            reason="unparseable",
                            reasoning_language=row_reasoning_language,
                            parsed=parsed,
                        ))
                        update_progress()
                        continue

                    if (
                        args.drop_low_margin
                        and use_sc
                        and parsed["sc_margin"] < args.sc_min_margin
                    ):
                        skipped_unparseable += 1
                        write_rejected(build_rejection_record(
                            row=row,
                            question_with_choices=question_with_choices,
                            prompt=prompt,
                            reason="low_margin",
                            reasoning_language=row_reasoning_language,
                            parsed=parsed,
                        ))
                        update_progress()
                        continue

                    if (
                        args.filter_incorrect
                        and parsed["final_answer"] != gold_answer
                    ):
                        skipped_incorrect += 1
                        write_rejected(build_rejection_record(
                            row=row,
                            question_with_choices=question_with_choices,
                            prompt=prompt,
                            reason="incorrect",
                            reasoning_language=row_reasoning_language,
                            parsed=parsed,
                        ))
                        update_progress()
                        continue

                    record = {
                        "question": question_with_choices,
                        "final_answer": parsed["final_answer"],
                        "gold_answer": gold_answer,
                        "language": row["language"],
                        "subject": row.get("subject"),
                        "teacher_generation": parsed["raw_generation"],
                    }
                    if use_sc:
                        record["sc_margin"] = parsed["sc_margin"]
                        record["sc_total"] = parsed["sc_total"]
                    fp.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
                    update_progress()

                LOGGER.info(
                    "Processed batch %d; written=%d skipped_too_long=%d "
                    "skipped_unparseable=%d skipped_incorrect=%d",
                    batch_index,
                    written,
                    skipped_too_long,
                    skipped_unparseable,
                    skipped_incorrect,
                )

    LOGGER.info(
        "Saved %d rows to %s; skipped_too_long=%d skipped_unparseable=%d "
        "skipped_incorrect=%d; elapsed=%s",
        written,
        output_path,
        skipped_too_long,
        skipped_unparseable,
        skipped_incorrect,
        _format_duration(time.perf_counter() - start_time),
    )


if __name__ == "__main__":
    main()
