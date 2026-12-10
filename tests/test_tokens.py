import pytest

from nemo_transcribe_mcp.tokens import (
    CONTEXT_TOKENS,
    QA_AUDIO_BUDGET_TOKENS,
    QA_MAX_TOKENS,
    TOKEN_PAD,
    output_token_cap,
    question_span,
)


def test_ten_second_clip_reserves_transcript_room() -> None:
    # 10 s × 12.5 = 125 audio tokens. 65536 - 125 - 512 = 64899.
    assert output_token_cap(10) == 64899


def test_one_second_uses_the_audio_ceiling() -> None:
    # ceil(12.5) = 13. 65536 - 13 - 512 = 65011.
    assert output_token_cap(1) == 65011


def test_qa_audio_budget_uses_remaining_context_window() -> None:
    # 65536 - 20480 - 512 = 44544 audio tokens (~3563.52 s / ~59.3 min).
    assert QA_AUDIO_BUDGET_TOKENS == CONTEXT_TOKENS - QA_MAX_TOKENS - TOKEN_PAD == 44544


def test_a_question_uses_the_whole_file_when_it_fits() -> None:
    assert question_span(60, None, None) == (0.0, 60.0)
    # 45 min (2700 s -> 33750 audio tokens) fits within the 44544-token budget.
    assert question_span(2700, None, None) == (0.0, 2700.0)
    # Exact boundary: 44544 / 12.5 = 3563.52 s.
    assert question_span(3563.52, None, None) == (0.0, 3563.52)


def test_a_question_keeps_the_requested_part() -> None:
    assert question_span(4000, 10, 70) == (10.0, 70.0)
    assert question_span(4000, 0, 3563.52) == (0.0, 3563.52)


def test_a_question_clamps_end_past_the_file() -> None:
    assert question_span(100.0, 10.0, 999.0) == (10.0, 100.0)
    assert question_span(100.0, 0.0, 100.5) == (0.0, 100.0)


def test_a_question_rejects_start_past_the_file() -> None:
    with pytest.raises(ValueError, match="start is past the end"):
        question_span(100.0, 100.0, 120.0)
    with pytest.raises(ValueError, match="start is past the end"):
        question_span(100.0, 101.0, 120.0)


def test_a_question_about_a_long_file_asks_for_a_part() -> None:
    # 3564 s -> 44550 audio tokens > 44544 budget (and 60 min = 3600 s -> 45000).
    with pytest.raises(ValueError, match="start and end"):
        question_span(3564, None, None)
    with pytest.raises(ValueError, match="start and end"):
        question_span(3600, None, None)


def test_file_longer_than_the_context_window_does_not_fit() -> None:
    with pytest.raises(ValueError, match="too long"):
        output_token_cap(90 * 60)
