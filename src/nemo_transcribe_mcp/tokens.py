import math

CONTEXT_TOKENS = 65536
TOKEN_PAD = 512
AUDIO_TOKENS_PER_SECOND = 12.5
# Model-card reasoning preset for Audio Q&A: max_tokens=20480 covers the
# 16,384-token reasoning_budget plus 1,024-token finish allowance
# (thinking_token_budget=17408) and the final answer. Remaining input context
# for audio is 65536 - 20480 - 512 = 44,544 tokens (44544 / 12.5 = 3,563.52 s,
# about 59.3 minutes, which is also within the model's 1-hour audio limit).
QA_MAX_TOKENS = 20480
QA_AUDIO_BUDGET_TOKENS = CONTEXT_TOKENS - QA_MAX_TOKENS - TOKEN_PAD


def audio_token_count(duration_s: float) -> int:
    return math.ceil(duration_s * AUDIO_TOKENS_PER_SECOND)


def question_span(
    duration_s: float,
    start_s: float | None,
    end_s: float | None,
) -> tuple[float, float]:
    if (start_s is None) != (end_s is None):
        raise ValueError("Pass both start and end, or neither.")
    if start_s is None:
        start, end = 0.0, duration_s
    else:
        start, end = float(start_s), float(end_s)
        if start < 0:
            raise ValueError("start must be 0 or more")
        if start >= duration_s:
            raise ValueError("start is past the end of the file")
        if end > duration_s:
            end = duration_s
        if end <= start:
            raise ValueError("end must be after start")
    if audio_token_count(end - start) > QA_AUDIO_BUDGET_TOKENS:
        raise ValueError(
            "This recording is too long to answer in one pass. Pass start and end for the part you want."
        )
    return start, end


def output_token_cap(duration_s: float) -> int:
    audio_tokens = audio_token_count(duration_s)
    room = CONTEXT_TOKENS - audio_tokens - TOKEN_PAD
    if room <= 0:
        raise ValueError(
            f"audio is too long for one request ({duration_s:.1f} s, {audio_tokens} audio tokens)"
        )
    return room
