import pytest

from dataset_generation import (
    _aggregate_self_consistency,
    _extract_answer,
    _parse_num_samples,
    format_teacher_prompt,
)


def test_parse_num_samples_accepts_five_nonnegative_counts():
    assert _parse_num_samples("1, 2,0,4,5") == [1, 2, 0, 4, 5]


@pytest.mark.parametrize("value", ["1,2", "1,2,3,4,-1", "1,2,x,4,5"])
def test_parse_num_samples_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        _parse_num_samples(value)


def test_extract_answer_prefers_required_answer_marker():
    generation = (
        "<reasoning>Option B is tempting, but D follows from the premise.</reasoning>\n"
        "#### ANSWER: D"
    )
    assert _extract_answer(generation) == "D"


def test_self_consistency_selects_majority_and_shortest_matching_sample():
    generations = [
        "<reasoning>A longer explanation for B.</reasoning>\n#### ANSWER: B",
        "<reasoning>Short.</reasoning>\n#### ANSWER: B",
        "<reasoning>Alternative.</reasoning>\n#### ANSWER: C",
    ]
    result = _aggregate_self_consistency(generations)
    assert result["final_answer"] == "B"
    assert result["sc_margin"] == 2
    assert result["sc_total"] == 3
    assert "Short." in result["raw_generation"]


def test_teacher_prompt_describes_language_and_output_contract():
    prompt = format_teacher_prompt(
        "प्रश्न\n\n(A) एक\n(B) दो",
        "hindi",
        reasoning_language="english",
    )
    assert "written in Hindi" in prompt
    assert "reasoning in English" in prompt
    assert "#### ANSWER: <LETTER>" in prompt
