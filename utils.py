from __future__ import annotations
import logging
import os
from pathlib import Path
from typing import Iterable

LOGGER = logging.getLogger(__name__)
MMLU_TEMPLATE = '''Answer the following multiple choice question. The last line of your response should be of the following format: '#### ANSWER: [LETTER]' (without quotes) where [LETTER] is one of {letters}. Think step by step before answering.

{question}

{choices}'''
LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def format_mmlu(question, choices):
    choices_str = '\n'.join(
        f'({letter}) {choice}' for letter, choice in zip(LETTERS, choices)
    )
    return MMLU_TEMPLATE.format(question=question, choices=choices_str, letters=LETTERS[:len(choices)])


def build_vllm_prompt(tokenizer, messages):
    if hasattr(tokenizer, 'apply_chat_template'):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    rendered = []
    for message in messages:
        rendered.append(f"{message['role'].capitalize()}: {message['content']}")
    rendered.append('Assistant:')
    return '\n'.join(rendered)


def _looks_like_model_snapshot(snapshot_path: Path) -> bool:
    has_config = (snapshot_path / 'config.json').exists()
    has_weights = any(snapshot_path.glob('*.safetensors'))
    has_weights = has_weights or any(snapshot_path.glob('*.bin'))
    has_weight_index = (snapshot_path / 'model.safetensors.index.json').exists()
    has_weight_index = has_weight_index or (
        snapshot_path / 'pytorch_model.bin.index.json'
    ).exists()
    return (has_config and (has_weights or has_weight_index)) or (
        has_weights and has_weight_index
    )


def _cached_snapshot_path(model_id: str, cache_path: Path) -> Path | None:
    local_path = Path(model_id).expanduser()
    if local_path.exists() and _looks_like_model_snapshot(local_path):
        return local_path.resolve()

    cache_name = f"models--{model_id.replace('/', '--')}"
    for root in (cache_path, cache_path / 'hub'):
        snapshots_dir = root / cache_name / 'snapshots'
        if not snapshots_dir.exists():
            continue

        snapshots = sorted(
            (path for path in snapshots_dir.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for snapshot_path in snapshots:
            if _looks_like_model_snapshot(snapshot_path):
                return snapshot_path

    return None


def load_vllm_llm(
    model_id,
    tensor_parallel_size: int = 1,
    model_cache_dir: str | None = None,
    **kwargs,
):
    from vllm import LLM

    cached_snapshot = None
    if model_cache_dir:
        cache_path = Path(model_cache_dir).expanduser().resolve()
        cache_path.mkdir(parents=True, exist_ok=True)
        kwargs.setdefault('download_dir', str(cache_path))
        cached_snapshot = _cached_snapshot_path(str(model_id), cache_path)

    needs_hf_metadata = (
        kwargs.get('quantization') == 'bitsandbytes'
        or kwargs.get('load_format') == 'bitsandbytes'
    )

    if cached_snapshot is not None and not needs_hf_metadata:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        LOGGER.info('Using cached model snapshot at %s', cached_snapshot)
    elif cached_snapshot is not None:
        os.environ.pop('HF_HUB_OFFLINE', None)
        os.environ.pop('TRANSFORMERS_OFFLINE', None)
        LOGGER.info(
            'Using cached model snapshot at %s; allowing Hugging Face '
            'metadata lookup for this load format',
            cached_snapshot,
        )
    elif model_cache_dir:
        os.environ.pop('HF_HUB_OFFLINE', None)
        os.environ.pop('TRANSFORMERS_OFFLINE', None)
        LOGGER.info(
            'No cached model snapshot found for %s; downloading to %s',
            model_id,
            kwargs['download_dir'],
        )

    llm = LLM(
        model=model_id,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        **kwargs,
    )
    tokenizer = llm.get_tokenizer()
    return llm, tokenizer


def prompt_vllm(
    llm,
    tokenizer,
    batch_messages: Iterable[list[dict]],
    max_new_tokens: int = 16,
    temperature: float = 0.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    use_tqdm: bool = True,
    n: int = 1,
):
    from vllm import SamplingParams

    prompts = [build_vllm_prompt(tokenizer, messages) for messages in batch_messages]
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        max_tokens=max_new_tokens,
        n=n,
    )
    outputs = llm.generate(prompts, sampling_params, use_tqdm=use_tqdm)
    if n == 1:
        return [output.outputs[0].text if output.outputs else '' for output in outputs]
    return [
        [completion.text for completion in output.outputs]
        for output in outputs
    ]
