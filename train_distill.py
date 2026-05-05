from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup


LOGGER = logging.getLogger(__name__)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ANSWER_LINE_RE = re.compile(
    r"(?im)^\s*####\s*ANSWER\s*:\s*\(?\s*([A-J])\s*\)?\s*$",
    re.IGNORECASE,
)
LANGUAGE_NAMES = {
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


def setup_logger(level: str) -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distill teacher rationales into a student causal LM."
    )
    parser.add_argument("--student_model", required=True,
                        help="Base student model path")
    parser.add_argument("--teacher_model", required=False,
                        help="Teacher model path")
    parser.add_argument("--train_data", default="data/train.jsonl",
                        help="Path to train JSONL with prompt and teacher_generation")
    parser.add_argument("--output_dir", required=True,
                        help="Directory to save trained weights")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--epochs", type=int, default=5, help="Epoch count")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max_length", type=int,
                        default=2048, help="Max sequence length")
    parser.add_argument(
        "--mask_prompt_tokens",
        action="store_true",
        help="Mask prompt tokens so loss is only on reasoning + final answer",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="Stop after this many optimizer steps. 0 means full epochs.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=0,
        help="Use only this many JSONL rows for debugging. 0 means all rows.",
    )
    parser.add_argument(
        "--gold_data",
        default="",
        help=(
            "Optional labeled JSONL, such as data/dataset.jsonl. Rows without "
            "teacher_generation are converted into short gold-answer targets."
        ),
    )
    parser.add_argument(
        "--max_gold_samples",
        type=int,
        default=0,
        help="Limit optional --gold_data rows. 0 means use all labeled rows.",
    )
    parser.add_argument("--model_cache_dir", default="models/hf_cache")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use_lora", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target module names.",
    )
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument(
        "--save_merged",
        action="store_true",
        help="When using LoRA, merge adapter into the model before saving.",
    )
    parser.add_argument(
        "--prompt_style",
        default="distill",
        choices=["distill", "direct"],
        help="Student training prompt template.",
    )
    parser.add_argument(
        "--save_every_steps",
        type=int,
        default=0,
        help="Optional adapter checkpoint interval. 0 disables intermediate checkpoints.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_student_prompt(row: dict[str, Any], prompt_style: str = "distill") -> str:
    raw_language = str(row.get("language", "")).strip()
    language = LANGUAGE_NAMES.get(raw_language.lower(), raw_language) or "the question language"
    formatted_question = format_question(row)
    if prompt_style == "direct":
        return (
            "Answer the following multiple-choice question. Think briefly, then "
            "finish with exactly one line formatted as #### ANSWER: <LETTER>.\n\n"
            f"{formatted_question}"
        )
    return (
        "You are a careful multilingual multiple-choice question solver.\n"
        f"The question language is {language}.\n"
        "Write concise reasoning inside <reasoning> and </reasoning> tags, then "
        "finish with exactly one final line formatted as #### ANSWER: <LETTER>.\n\n"
        "Question:\n"
        f"{formatted_question}"
    )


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


def gold_answer(row: dict[str, Any]) -> str:
    for key in ("gold_answer", "answer", "final_answer"):
        value = str(row.get(key, "")).strip().upper()
        if value and value[0] in "ABCDEFGHIJ":
            return value[0]
    return ""


def gold_option_text(row: dict[str, Any], answer: str) -> str:
    options = row.get("options")
    if not isinstance(options, list) or not answer:
        return ""
    index = ord(answer) - ord("A")
    if 0 <= index < len(options):
        return str(options[index]).strip()
    return ""


def synthesize_gold_generation(row: dict[str, Any]) -> str:
    answer = gold_answer(row)
    option_text = gold_option_text(row, answer)
    if option_text:
        rationale = f"The correct option is ({answer}) {option_text}."
    else:
        rationale = f"The correct option is ({answer})."
    return f"<reasoning>\n{rationale}\n</reasoning>\n#### ANSWER: {answer}"


def _apply_prompt_template(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"User: {prompt}\nAssistant:"


def _apply_full_template(tokenizer, prompt: str, response: str) -> str:
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    return f"User: {prompt}\nAssistant: {response}"


def normalize_teacher_generation(row: dict[str, Any]) -> str:
    generation = str(row.get("teacher_generation", "")).strip()
    final_answer = gold_answer(row)
    if not final_answer:
        return generation.rstrip()

    canonical_line = f"#### ANSWER: {final_answer}"
    matches = list(ANSWER_LINE_RE.finditer(generation))
    if matches:
        match = matches[-1]
        generation = generation[:match.start()] + canonical_line + generation[match.end():]
    else:
        generation = generation.rstrip() + f"\n{canonical_line}"

    lower_generation = generation.lower()
    if "<reasoning>" in lower_generation and "</reasoning>" not in lower_generation:
        matches = list(ANSWER_LINE_RE.finditer(generation))
        if matches:
            match = matches[-1]
            before = generation[:match.start()].rstrip()
            after = generation[match.start():].lstrip()
            generation = f"{before}\n</reasoning>\n{after}"

    return generation.rstrip()


class DistillDataset(Dataset):
    def __init__(
        self,
        path: str,
        tokenizer,
        max_length: int,
        mask_prompt_tokens: bool,
        prompt_style: str,
        max_train_samples: int = 0,
        gold_data: str = "",
        max_gold_samples: int = 0,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mask_prompt_tokens = mask_prompt_tokens
        self.prompt_style = prompt_style
        self.examples: list[dict[str, Any]] = []
        self.truncated = 0
        self.teacher_examples = 0
        self.gold_examples = 0

        with Path(path).open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not row.get("question") or not row.get("teacher_generation"):
                    continue
                row["_target_kind"] = "teacher"
                self.examples.append(row)
                self.teacher_examples += 1
                if max_train_samples and len(self.examples) >= max_train_samples:
                    break

        if gold_data:
            loaded_gold = 0
            with Path(gold_data).open("r", encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if not row.get("question") or not gold_answer(row):
                        continue
                    row["_target_kind"] = "gold"
                    self.examples.append(row)
                    self.gold_examples += 1
                    loaded_gold += 1
                    if max_gold_samples and loaded_gold >= max_gold_samples:
                        break

        if not self.examples:
            raise ValueError(f"No usable training rows found in {path}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.examples[idx]
        prompt = build_student_prompt(row, self.prompt_style)
        if row.get("_target_kind") == "gold":
            response = synthesize_gold_generation(row)
        else:
            response = normalize_teacher_generation(row)

        prompt_text = _apply_prompt_template(self.tokenizer, prompt)
        full_text = _apply_full_template(self.tokenizer, prompt, response)
        if full_text.startswith(prompt_text):
            response_text = full_text[len(prompt_text):]
        else:
            response_text = "\n" + response

        prompt_ids = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
        )["input_ids"]
        response_ids = self.tokenizer(
            response_text,
            add_special_tokens=False,
        )["input_ids"]
        eos_id = self.tokenizer.eos_token_id
        if eos_id is not None:
            response_ids = response_ids + [eos_id]

        if len(prompt_ids) + len(response_ids) > self.max_length:
            self.truncated += 1
            max_response_len = max(1, min(len(response_ids), self.max_length // 2))
            response_ids = response_ids[-max_response_len:]
            max_prompt_len = self.max_length - len(response_ids)
            prompt_ids = prompt_ids[-max_prompt_len:] if max_prompt_len > 0 else []

        input_ids = prompt_ids + response_ids
        labels = list(input_ids)
        if self.mask_prompt_tokens:
            labels[:len(prompt_ids)] = [-100] * len(prompt_ids)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "language": row.get("language"),
            "subject": row.get("subject"),
        }


class DataCollator:
    def __init__(self, tokenizer) -> None:
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in features)
        input_ids = []
        labels = []
        attention_mask = []
        for item in features:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * pad_len)
            labels.append(item["labels"] + [-100] * pad_len)
            attention_mask.append([1] * len(item["input_ids"]) + [0] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def resolve_dtype(args: argparse.Namespace) -> torch.dtype | None:
    if not torch.cuda.is_available():
        return None
    if args.bf16:
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        LOGGER.warning("BF16 requested but not supported; using FP16 instead")
    if args.fp16 or args.bf16:
        return torch.float16
    return None


def load_model(args: argparse.Namespace, dtype: torch.dtype | None):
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
        args.student_model,
        cache_dir=args.model_cache_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
        quantization_config=quantization_config,
        device_map=device_map,
    )
    if quantization_config is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    if args.use_lora:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if args.load_in_4bit or args.load_in_8bit:
            model = prepare_model_for_kbit_training(model)
        target_modules = [
            module.strip()
            for module in args.lora_target_modules.split(",")
            if module.strip()
        ]
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    if args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    return model


def save_model_and_tokenizer(model, tokenizer, args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_to_save = model
    if args.use_lora and args.save_merged:
        LOGGER.info("Merging LoRA adapter before saving")
        model_to_save = model.merge_and_unload()

    model_to_save.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    summary = {
        "student_model": args.student_model,
        "teacher_model": args.teacher_model,
        "train_data": args.train_data,
        "gold_data": args.gold_data,
        "max_gold_samples": args.max_gold_samples,
        "use_lora": args.use_lora,
        "save_merged": args.save_merged,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "max_length": args.max_length,
        "mask_prompt_tokens": args.mask_prompt_tokens,
    }
    (output_dir / "training_config.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    setup_logger(args.log_level)
    set_seed(args.seed)

    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient_accumulation_steps must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.load_in_4bit and args.load_in_8bit:
        raise ValueError("Use at most one of --load_in_4bit and --load_in_8bit")

    tokenizer = AutoTokenizer.from_pretrained(
        args.student_model,
        cache_dir=args.model_cache_dir,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset = DistillDataset(
        path=args.train_data,
        tokenizer=tokenizer,
        max_length=args.max_length,
        mask_prompt_tokens=args.mask_prompt_tokens,
        prompt_style=args.prompt_style,
        max_train_samples=args.max_train_samples,
        gold_data=args.gold_data,
        max_gold_samples=args.max_gold_samples,
    )
    collator = DataCollator(tokenizer)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
    )

    dtype = resolve_dtype(args)
    model = load_model(args, dtype)
    model.train()
    device = next(model.parameters()).device

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters found")

    optimizer = AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation_steps)
    planned_steps = args.max_steps or (steps_per_epoch * args.epochs)
    warmup_steps = int(planned_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=planned_steps,
    )

    use_amp = torch.cuda.is_available() and dtype in {torch.float16, torch.bfloat16}
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and dtype == torch.float16)

    LOGGER.info(
        (
            "Training rows=%d teacher_rows=%d gold_rows=%d batch_size=%d "
            "grad_accum=%d planned_steps=%d device=%s"
        ),
        len(dataset),
        dataset.teacher_examples,
        dataset.gold_examples,
        args.batch_size,
        args.gradient_accumulation_steps,
        planned_steps,
        device,
    )

    global_step = 0
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(total=planned_steps, desc="Distillation training", unit="step")

    for epoch in range(args.epochs):
        if args.max_steps and global_step >= args.max_steps:
            break
        for batch_index, batch in enumerate(dataloader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(
                device_type="cuda" if torch.cuda.is_available() else "cpu",
                dtype=dtype or torch.float16,
                enabled=use_amp,
            ):
                outputs = model(**batch)
                loss = outputs.loss / args.gradient_accumulation_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            should_step = (
                (batch_index + 1) % args.gradient_accumulation_steps == 0
                or batch_index + 1 == len(dataloader)
            )
            if not should_step:
                continue

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)

            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            step_loss = loss.detach().float().item() * args.gradient_accumulation_steps
            running_loss += step_loss
            avg_loss = running_loss / global_step
            progress.update(1)
            progress.set_postfix({
                "epoch": epoch + 1,
                "loss": f"{step_loss:.4f}",
                "avg": f"{avg_loss:.4f}",
            })

            if args.save_every_steps and global_step % args.save_every_steps == 0:
                ckpt_dir = Path(args.output_dir) / f"checkpoint-{global_step}"
                model.save_pretrained(ckpt_dir)
                tokenizer.save_pretrained(ckpt_dir)

            if args.max_steps and global_step >= args.max_steps:
                break

    progress.close()
    save_model_and_tokenizer(model, tokenizer, args)

    if dataset.truncated:
        LOGGER.warning("Truncated %d examples to max_length=%d", dataset.truncated, args.max_length)
    LOGGER.info("Saved trained student artifacts to %s", args.output_dir)


if __name__ == "__main__":
    main()
