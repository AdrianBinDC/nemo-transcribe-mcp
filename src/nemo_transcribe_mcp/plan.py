import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import count, permutations

from nemo_transcribe_mcp.logsetup import get_logger

_SPEAKER = re.compile(r"<spk:(\d+)>")
_EDGE_PUNCT = re.compile(r"^\W+|\W+$")
_LOW_CONFIDENCE = 0.6
_OVERLAP_WINDOW = 100
_FUZZY_MIN_MATCHES = 3
_FUZZY_MIN_SIMILARITY = 0.75
_DP_MATCH = 2
_DP_GAP = -3
log = get_logger("plan")


@dataclass(frozen=True)
class Silence:
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def mid_s(self) -> float:
        return (self.start_s + self.end_s) / 2


@dataclass(frozen=True)
class Piece:
    start_s: float
    end_s: float
    follows_hard_cut: bool = False


def speech_window(
    duration_s: float,
    silences: list[Silence],
    *,
    length_s: float = 10,
) -> tuple[float, float]:
    if duration_s <= 0:
        raise ValueError("clip has no audio")
    spans: list[tuple[float, float]] = []
    cursor = 0.0
    for silence in silences:
        if silence.start_s > cursor:
            spans.append((cursor, min(silence.start_s, duration_s)))
        cursor = max(cursor, silence.end_s)
    if cursor < duration_s:
        spans.append((cursor, duration_s))
    usable = [span for span in spans if span[1] - span[0] >= 1]
    start, end = (usable or spans or [(0.0, duration_s)])[0]
    return start, min(end, start + length_s)


def plan_pieces(
    duration_s: float,
    silences: list[Silence],
    *,
    hard_max_s: float,
    speakers: bool,
) -> list[Piece]:
    cuts: list[tuple[float, str]] = []
    start = 0.0
    while duration_s - start > hard_max_s:
        window_lo = start + 0.8 * hard_max_s
        window_hi = start + hard_max_s
        window = [item for item in silences if window_lo <= item.mid_s <= window_hi]
        if window:
            cut = max(window, key=lambda item: item.duration_s).mid_s
            kind = "silence"
        else:
            cut = start + 0.9 * hard_max_s
            kind = "hard"
        cuts.append((cut, kind))
        start = cut
    edges = [0.0, *[cut for cut, _ in cuts], duration_s]
    pieces: list[Piece] = []
    for index in range(len(edges) - 1):
        piece_start = edges[index]
        hard = index > 0 and cuts[index - 1][1] == "hard"
        if hard:
            piece_start -= 5
        elif index > 0 and speakers:
            piece_start -= 10
        pieces.append(Piece(max(0.0, piece_start), edges[index + 1], hard))
    return pieces


@dataclass(frozen=True)
class _Overlap:
    pairs: tuple[tuple[int, int], ...]
    right_cut: int


def _normalize(word: str) -> str:
    lowered = word.lower()
    stripped = _EDGE_PUNCT.sub("", lowered)
    return stripped or lowered


def _fuzzy_overlap(
    left_tail: list[str],
    right_head: list[str],
    left_offset: int,
) -> _Overlap | None:
    m = len(left_tail)
    n = len(right_head)
    if m < _FUZZY_MIN_MATCHES or n < _FUZZY_MIN_MATCHES:
        return None
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    trace = [[0] * (n + 1) for _ in range(m + 1)]
    for j in range(1, n + 1):
        dp[0][j] = _DP_GAP * j
        trace[0][j] = 3
    for i in range(1, m + 1):
        left_word = left_tail[i - 1]
        prev_row = dp[i - 1]
        curr_row = dp[i]
        curr_trace = trace[i]
        for j in range(1, n + 1):
            best = prev_row[j] + _DP_GAP
            move = 2
            from_left = curr_row[j - 1] + _DP_GAP
            if from_left > best:
                best = from_left
                move = 3
            if left_word == right_head[j - 1]:
                from_diag = prev_row[j - 1] + _DP_MATCH
                if from_diag >= best:
                    best = from_diag
                    move = 1
            curr_row[j] = best
            curr_trace[j] = move

    best_overlap: _Overlap | None = None
    best_key: tuple[int, float, int] = (0, 0.0, -1)
    last_row = dp[m]
    last_trace = trace[m]
    for end_j in range(1, n + 1):
        score = last_row[end_j]
        if score < 0 or last_trace[end_j] == 3:
            continue
        i, j = m, end_j
        matched: list[tuple[int, int]] = []
        while j > 0:
            move = trace[i][j]
            if move == 1:
                matched.append((i - 1, j - 1))
                i -= 1
                j -= 1
            elif move == 2:
                i -= 1
            else:
                j -= 1
        if len(matched) < _FUZZY_MIN_MATCHES:
            continue
        matched.reverse()
        first_left, first_right = matched[0]
        last_left, last_right = matched[-1]
        max_edge_gap = min(3, len(matched) // 2)
        if m - 1 - last_left > max_edge_gap or first_right > max_edge_gap:
            continue
        suffix_len = m - first_left
        prefix_len = last_right + 1
        similarity = (2 * len(matched)) / (suffix_len + prefix_len)
        if similarity < _FUZZY_MIN_SIMILARITY:
            continue
        key = (len(matched), similarity, score)
        if key > best_key:
            best_key = key
            best_overlap = _Overlap(
                pairs=tuple((left_offset + li, ri) for li, ri in matched),
                right_cut=last_right + 1,
            )
    return best_overlap


def _find_overlap(left: list[str], right: list[str]) -> _Overlap:
    if not left or not right:
        return _Overlap((), 0)
    left_offset = max(0, len(left) - _OVERLAP_WINDOW)
    left_tail = [_normalize(word) for word in left[left_offset:]]
    right_head = [_normalize(word) for word in right[:_OVERLAP_WINDOW]]
    limit = min(len(left_tail), len(right_head))
    exact = _Overlap((), 0)
    for size in range(limit, 0, -1):
        if left_tail[-size:] == right_head[:size]:
            start_left = len(left) - size
            exact = _Overlap(
                pairs=tuple((start_left + idx, idx) for idx in range(size)),
                right_cut=size,
            )
            break
    if exact.right_cut == limit:
        return exact
    fuzzy = _fuzzy_overlap(left_tail, right_head, left_offset)
    if fuzzy is not None and len(fuzzy.pairs) > len(exact.pairs):
        return fuzzy
    return exact


def stitch_transcripts(parts: Iterable[str]) -> str:
    joined = ""
    for part in parts:
        text = part.strip()
        if not text:
            continue
        if not joined:
            joined = text
            continue
        if _SPEAKER.search(joined) and _SPEAKER.search(text):
            joined = _stitch_speakers(joined, text)
            continue
        left = joined.split()
        right = text.split()
        overlap = _find_overlap(left, right)
        if overlap.right_cut:
            rest = " ".join(right[overlap.right_cut :])
            joined = f"{joined} {rest}".rstrip()
        else:
            joined = f"{joined}\n{text}"
    return joined


def _stream(text: str) -> list[tuple[str | None, str]]:
    speaker: str | None = None
    rows: list[tuple[str | None, str]] = []
    for index, chunk in enumerate(_SPEAKER.split(text)):
        if index % 2 == 1:
            speaker = chunk
            continue
        for word in chunk.split():
            rows.append((speaker, word))
    return rows


def _assignment(
    left: list[tuple[str | None, str]],
    right: list[tuple[str | None, str]],
    pairs: tuple[tuple[int, int], ...],
) -> tuple[dict[str, str] | None, float]:
    if not pairs:
        return None, 0.0
    counts: dict[tuple[str, str], int] = {}
    for left_index, right_index in pairs:
        left_speaker = left[left_index][0]
        right_speaker = right[right_index][0]
        if left_speaker is None or right_speaker is None:
            continue
        key = (right_speaker, left_speaker)
        counts[key] = counts.get(key, 0) + 1
    total = sum(counts.values())
    if total == 0:
        return None, 0.0
    rights = sorted({pair[0] for pair in counts})
    lefts = sorted({pair[1] for pair in counts})
    best_score = -1
    best_maps: list[dict[str, str]] = []
    if len(lefts) >= len(rights):
        choices = permutations(lefts, len(rights))
        for choice in choices:
            mapping = dict(zip(rights, choice, strict=True))
            score = sum(counts.get((speaker, mapping[speaker]), 0) for speaker in rights)
            if score > best_score:
                best_score = score
                best_maps = [mapping]
            elif score == best_score:
                best_maps.append(mapping)
    else:
        for chosen in permutations(rights, len(lefts)):
            mapping = dict(zip(chosen, lefts, strict=True))
            score = sum(counts.get((speaker, mapping[speaker]), 0) for speaker in chosen)
            if score > best_score:
                best_score = score
                best_maps = [mapping]
            elif score == best_score:
                best_maps.append(mapping)
    if len(best_maps) != 1:
        return None, 0.0
    mapping = {
        speaker: partner
        for speaker, partner in best_maps[0].items()
        if counts.get((speaker, partner), 0)
    }
    if set(mapping) != set(rights):
        settled = sum(counts[(speaker, mapping[speaker])] for speaker in mapping)
        return None, settled / total
    for speaker, partner in mapping.items():
        chosen = counts[(speaker, partner)]
        if any(counts.get((speaker, other), 0) >= chosen for other in lefts if other != partner):
            return None, 0.0
    confidence = sum(counts[(speaker, mapping[speaker])] for speaker in mapping) / total
    if confidence < _LOW_CONFIDENCE:
        return None, confidence
    return mapping, confidence


def _fresh(used: set[str], mapping: dict[str, str]) -> str:
    taken = used | set(mapping.values())
    return next(str(number) for number in count() if str(number) not in taken)


def _render(
    stream: list[tuple[str | None, str]],
    mapping: dict[str, str] | None,
    used: set[str],
    *,
    initial_speaker: str | None = None,
) -> str:
    tokens: list[str] = []
    current = initial_speaker
    for speaker, word in stream:
        if speaker is None:
            tokens.append(word)
            current = None
            continue
        if mapping is None:
            label = speaker
        else:
            label = mapping.get(speaker)
            if label is None:
                label = _fresh(used, mapping)
                mapping[speaker] = label
        if label != current:
            tokens.append(f"<spk:{label}>")
            current = label
        tokens.append(word)
    return " ".join(tokens)


def _stitch_speakers(left_text: str, right_text: str) -> str:
    left = _stream(left_text)
    right = _stream(right_text)
    overlap = _find_overlap([word for _, word in left], [word for _, word in right])
    mapping, confidence = _assignment(left, right, overlap.pairs)
    remainder = right[overlap.right_cut :]
    if mapping is None:
        log.warning("speaker_join_uncertain", confidence=round(confidence, 2))
        rest = _render(remainder, None, set())
        marker = f"[speaker-join-uncertain {confidence:.2f}]"
        if rest:
            return f"{left_text}\n{marker}\n{rest}"
        return f"{left_text}\n{marker}"
    log.info("speaker_map", confidence=round(confidence, 2))
    trailing_speaker = left[-1][0] if left else None
    rest = _render(
        remainder,
        dict(mapping),
        set(_SPEAKER.findall(left_text)),
        initial_speaker=trailing_speaker,
    )
    if not rest:
        return left_text
    return f"{left_text} {rest}".rstrip()
