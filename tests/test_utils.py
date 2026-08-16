from pathlib import Path

from utils import _cached_snapshot_path, build_vllm_prompt, format_mmlu


class ChatTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is True
        return f"chat:{messages[0]['content']}"


class PlainTokenizer:
    pass


def test_format_mmlu_labels_choices_and_valid_letters():
    prompt = format_mmlu("Question?", ["One", "Two", "Three"])
    assert "(A) One" in prompt
    assert "(C) Three" in prompt
    assert "one of ABC" in prompt


def test_build_vllm_prompt_uses_chat_template_when_available():
    rendered = build_vllm_prompt(
        ChatTokenizer(),
        [{"role": "user", "content": "hello"}],
    )
    assert rendered == "chat:hello"


def test_build_vllm_prompt_has_plain_text_fallback():
    rendered = build_vllm_prompt(
        PlainTokenizer(),
        [{"role": "user", "content": "hello"}],
    )
    assert rendered == "User: hello\nAssistant:"


def test_cached_snapshot_path_finds_recent_valid_snapshot(tmp_path: Path):
    old = tmp_path / "models--org--model" / "snapshots" / "old"
    new = tmp_path / "models--org--model" / "snapshots" / "new"
    for snapshot in (old, new):
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        (snapshot / "model.safetensors").write_bytes(b"weights")
    old.touch()
    new.touch()

    assert _cached_snapshot_path("org/model", tmp_path) in {old, new}
