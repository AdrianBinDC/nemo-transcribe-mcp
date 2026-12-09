from nemo_transcribe_mcp.plan import (
    Silence,
    plan_pieces,
    speech_window,
    stitch_transcripts,
)


def test_language_sample_skips_the_opening_pause_and_keeps_ten_seconds() -> None:
    window = speech_window(80, [Silence(0, 12)], length_s=10)

    assert window == (12, 22)


def test_language_sample_uses_the_start_when_speech_is_already_there() -> None:
    assert speech_window(40, [], length_s=10) == (0, 10)


def test_cuts_at_the_longest_pause_in_the_last_fifth() -> None:
    # 55 min cap. The window is 44:00–55:00 (2640–3300 s).
    silences = [
        Silence(2490, 2510),  # before the window
        Silence(2690, 2710),  # 20 s, inside the window
        Silence(3060, 3140),  # 80 s, the longest inside the window
    ]

    pieces = plan_pieces(6000, silences, hard_max_s=3300, speakers=False)

    assert [(piece.start_s, piece.end_s) for piece in pieces] == [
        (0, 3100),
        (3100, 6000),
    ]


def test_hard_cut_repeats_five_seconds_when_no_pause_is_in_the_window() -> None:
    pieces = plan_pieces(6000, [], hard_max_s=3300, speakers=False)

    # 0.9 × 3300 = 2970. The next piece starts 5 s earlier.
    assert [(piece.start_s, piece.end_s) for piece in pieces] == [
        (0, 2970),
        (2965, 6000),
    ]


def test_speaker_job_repeats_ten_seconds_at_the_join() -> None:
    silences = [Silence(3060, 3140)]

    pieces = plan_pieces(6000, silences, hard_max_s=3300, speakers=True)

    assert [(piece.start_s, piece.end_s) for piece in pieces] == [
        (0, 3100),
        (3090, 6000),
    ]


def test_stitch_drops_words_repeated_at_the_join() -> None:
    assert (
        stitch_transcripts(["alpha bravo charlie", "bravo charlie delta"])
        == "alpha bravo charlie delta"
    )


def test_stitch_keeps_a_newline_when_the_join_does_not_repeat() -> None:
    assert stitch_transcripts(["first piece.", "second piece."]) == "first piece.\nsecond piece."


def test_speaker_tags_follow_the_same_voice_across_the_join() -> None:
    first = stitch_transcripts(
        [
            "<spk:0> alpha bravo <spk:1> charlie delta",
            "<spk:4> charlie delta <spk:5> echo foxtrot",
        ]
    )

    assert first == "<spk:0> alpha bravo <spk:1> charlie delta <spk:2> echo foxtrot"

    second = stitch_transcripts([first, "<spk:0> foxtrot <spk:1> golf"])

    assert second == ("<spk:0> alpha bravo <spk:1> charlie delta <spk:2> echo foxtrot <spk:3> golf")


def test_an_uncertain_speaker_join_is_marked_and_not_remapped() -> None:
    assert stitch_transcripts(["<spk:0> alpha bravo", "<spk:1> charlie delta"]) == (
        "<spk:0> alpha bravo\n[speaker-join-uncertain 0.00]\n<spk:1> charlie delta"
    )

    tied = stitch_transcripts(
        [
            "<spk:0> alpha alpha",
            "<spk:1> alpha <spk:2> alpha extra",
        ]
    )

    assert tied == "<spk:0> alpha alpha\n[speaker-join-uncertain 0.00]\n<spk:2> extra"


def test_stitch_handles_overlaps_longer_than_thirty_words() -> None:
    overlap = [f"word{i}" for i in range(45)]
    left = " ".join(["lead0", "lead1", *overlap])
    right = " ".join([*overlap, "tail0", "tail1"])

    assert stitch_transcripts([left, right]) == " ".join(
        ["lead0", "lead1", *overlap, "tail0", "tail1"]
    )


def test_stitch_ignores_case_and_punctuation_at_the_join() -> None:
    left = "Welcome back, everyone! How are you?"
    right = "everyone how are you doing today."

    assert stitch_transcripts([left, right]) == "Welcome back, everyone! How are you? doing today."


def test_fuzzy_overlap_handles_clipped_leading_word_and_asr_edit() -> None:
    left = "Today we welcome everyone to the podcast about neural networks"
    right = "come everyone to a podcast about neural networks and speech models"

    assert (
        stitch_transcripts([left, right])
        == "Today we welcome everyone to the podcast about neural networks and speech models"
    )


def test_fuzzy_overlap_beats_spurious_single_word_exact_match() -> None:
    left = "we talked about the quick brown fox jumps over the"
    right = "the quick brown fox jumped over the fence"

    assert (
        stitch_transcripts([left, right])
        == "we talked about the quick brown fox jumps over the fence"
    )


def test_fuzzy_overlap_does_not_false_match_unrelated_chunks_with_stopwords() -> None:
    left = "the man went to the store and bought bread for dinner"
    right = "the woman went to the park and watched birds in trees"

    assert stitch_transcripts([left, right]) == f"{left}\n{right}"


def test_fuzzy_overlap_aligns_speakers_across_asr_edit_without_duplicate_tag() -> None:
    left = "<spk:0> Welcome back to the show, <spk:1> thanks for having me on today."
    right = "<spk:3> welcome back to a show <spk:2> thanks for having me on today it is great"

    stitched = stitch_transcripts([left, right])

    assert stitched == (
        "<spk:0> Welcome back to the show, <spk:1> thanks for having me on today. it is great"
    )


def test_attached_speaker_tags_are_parsed_and_stitched() -> None:
    left = "<spk:0>Hello there.<spk:1>How are you?"
    right = "<spk:3>How are you?<spk:4>Doing well."

    assert (
        stitch_transcripts([left, right])
        == "<spk:0>Hello there.<spk:1>How are you? <spk:2> Doing well."
    )


def test_continuing_speaker_across_join_does_not_repeat_speaker_tag() -> None:
    left = "<spk:0> alpha bravo <spk:1> charlie delta"
    right = "<spk:4> charlie delta echo <spk:5> foxtrot"

    assert stitch_transcripts([left, right]) == (
        "<spk:0> alpha bravo <spk:1> charlie delta echo <spk:2> foxtrot"
    )


def test_more_than_eight_cumulative_speakers_allocates_new_labels() -> None:
    first = " ".join(f"<spk:{i}> voice{i} word{i}" for i in range(8))
    second = "<spk:0> voice7 word7 <spk:1> voice8 word8 <spk:2> voice9 word9"
    third = "<spk:0> voice9 word9 <spk:1> voice10 word10"

    stitched = stitch_transcripts([first, second, third])

    assert "<spk:8> voice8 word8" in stitched
    assert "<spk:9> voice9 word9" in stitched
    assert "<spk:10> voice10 word10" in stitched
    assert "[speaker-join-uncertain" not in stitched
