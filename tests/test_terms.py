from pathlib import Path

from clean_mp3.models import RecognizedWord
from clean_mp3.terms import load_terms, normalize_token, select_explicit_words


def test_normalize_token_uses_casefold_and_trims_punctuation():
    assert normalize_token("  SHIT!, ") == "shit"


def test_select_explicit_words_matches_complete_tokens_only():
    words = [
        RecognizedWord("class", 0.0, 0.3, 0.99),
        RecognizedWord("ASS!", 0.4, 0.7, 0.95),
    ]

    cues = select_explicit_words(words, {"ass"})

    assert [cue.selected for cue in cues] == [False, True]
    assert cues[1].text == "ASS!"
    assert cues[1].confidence == 0.95
    assert cues[1].needs_review is False


def test_low_or_missing_confidence_marks_selected_word_for_review():
    words = [
        RecognizedWord("fuck", 0.0, 0.2, 0.4),
        RecognizedWord("shit", 0.3, 0.6, None),
    ]

    cues = select_explicit_words(words, {"fuck", "shit"})

    assert all(cue.selected for cue in cues)
    assert all(cue.needs_review for cue in cues)


def test_timestamp_repair_marks_word_for_review():
    cues = select_explicit_words(
        [RecognizedWord("shit", 0.2, 0.28, 0.9, needs_review=True)], {"shit"}
    )

    assert cues[0].selected is True
    assert cues[0].needs_review is True


def test_custom_term_file_extends_builtin_terms(tmp_path: Path):
    term_file = tmp_path / "custom.txt"
    term_file.write_text("# user terms\nheck\n", encoding="utf-8")

    terms = load_terms(term_file)

    assert "heck" in terms
    assert "shit" in terms


def test_builtin_terms_cover_plural_and_song_explicit_words():
    words = [
        RecognizedWord("bitches", 0.0, 0.3, 0.99),
        RecognizedWord("niggas,", 0.4, 0.7, 0.95),
        RecognizedWord("pussy", 0.8, 1.1, 0.95),
        RecognizedWord("fucking,", 1.2, 1.5, 0.95),
    ]

    cues = select_explicit_words(words, load_terms())

    assert [cue.selected for cue in cues] == [True, True, True, True]

