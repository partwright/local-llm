"""coderote's WordFixTest and ListedTest one for one, under the Kotlin names, plus the Python side's
offsets, files and seed."""

from pathlib import Path

from local_llm.asr import listed
from local_llm.asr.listed import Listed, with_entry, with_heard
from local_llm.asr.protocols import Fixed, Span
from local_llm.asr.wordfix import WordFix, sound

LIST = WordFix.of(
    """
# names
Coderote = кодрот | квадрот | код рот
drawer = дровер
slash command = слэш-команда
Herdr = хердр | хердер
action keyboard = экшн кейборд | экшн-клавиатура
action = экшн
merge = мерч
view = вью
"""
)


def fixed(text: str) -> str:
    return LIST.apply(text).text


# WordFixTest


def test_a_listed_mishearing_is_replaced_and_marked_exact():
    f = LIST.apply("давай поправим хердр сейчас")
    assert f.text == "давай поправим Herdr сейчас"
    assert f.spans == (Span(15, 20, "хердр", False),)


def test_a_case_ending_is_dropped_with_the_heard_word():
    assert fixed("у Хердра знаешь") == "у Herdr знаешь"
    assert fixed("в кодроте") == "в Coderote"


def test_the_longest_form_wins_and_may_span_a_hyphen():
    assert fixed("экшн-клавиатура и вопросы") == "action keyboard и вопросы"
    assert fixed("экшн кейборд") == "action keyboard"
    assert fixed("Экшн, enter") == "Action, enter"


def test_the_rest_of_a_hyphenated_word_stays():
    assert fixed("если будут мерч-конфликты") == "если будут merge-конфликты"


def test_a_sound_alike_matches_and_is_marked_so():
    f = LIST.apply("чинить внутри кводрота")
    assert f.text == "чинить внутри Coderote"
    (span,) = f.spans
    assert span.sound
    assert span.heard == "кводрота"


def test_plain_russian_stays():
    text = "вот код работает, кодировка и вьюга, хорошо"
    assert LIST.apply(text) == Fixed(text, ())


def test_a_sentence_start_keeps_its_capital_a_capital_inside_does_not():
    assert fixed("Вью сверху. И Вью") == "View сверху. И view"


def test_a_listed_form_beats_a_sound_alike_of_another():
    (span,) = LIST.apply("кодрот").spans
    assert not span.sound


def test_an_ending_replaces_the_forms_own_last_vowel():
    (span,) = LIST.apply("слэш-команды").spans
    assert not span.sound


def test_a_sound_alike_must_share_its_first_and_last_sound():
    text = "проверь подряд Квадратные"
    assert LIST.apply(text) == Fixed(text, ())


def test_devoicing_and_reduced_vowels_meet():
    assert sound("кадрот") == sound("кодрод")


# ListedTest

TEXT = "# Names\nHerdr = хердр | хердер\nnot an entry\n\n# Terms\ndrawer = дровер # a comment\n"


def test_entries_come_in_order_comments_and_stray_lines_skipped():
    assert listed.listed(TEXT) == [
        Listed("Herdr", ("хердр", "хердер")),
        Listed("drawer", ("дровер",)),
    ]


def test_an_edited_entry_keeps_its_line_and_every_other_line_its_forms_sorted_case_aside():
    edited = with_entry(TEXT, Listed("Herdr", ("хердр", " Херд,  эр ", "Хердр")))
    assert edited == TEXT.replace("хердр | хердер", "Херд эр | хердр")


def test_a_renamed_entry_replaces_the_old_spellings_line():
    edited = with_entry(TEXT, Listed("herdr", ("хердр",)), replacing="Herdr")
    assert edited == TEXT.replace("Herdr = хердр | хердер", "herdr = хердр")


def test_a_new_entry_goes_after_the_last_line_one_without_forms_goes_away():
    assert with_heard(TEXT, "GigaAM", ["гига", "|"]) == TEXT.rstrip() + "\nGigaAM = гига\n"
    assert with_entry(TEXT, Listed("drawer", ())) == TEXT.replace(
        "drawer = дровер # a comment\n", ""
    )


def test_heard_forms_add_to_the_entry_without_repeats():
    assert listed.listed(with_heard(TEXT, "drawer", ["Дровер", "дравер"]))[-1] == Listed(
        "drawer", ("дравер", "дровер")
    )


# Python side: offsets, several spans, files, the seed


def test_spans_index_the_fixed_text_after_earlier_replacements():
    f = LIST.apply("хердр и экшн кейборд, потом кводрота")
    assert f.text == "Herdr и action keyboard, потом Coderote"
    for s in f.spans:
        assert f.text[s.start : s.end] in {"Herdr", "action keyboard", "Coderote"}
    assert [(s.heard, s.sound) for s in f.spans] == [
        ("хердр", False),
        ("экшн кейборд", False),
        ("кводрота", True),
    ]


def test_ё_reads_as_е_and_digits_are_words():
    fix = WordFix.of("Yolka = ёлка\nH2O = аш 2 о")
    assert fix.apply("Елка и аш 2 о").text == "Yolka и H2O"


def test_the_thresholds_are_options():
    loose = WordFix.of("Herdr = хердр", min_sound=6)
    assert loose.apply("хертр").spans == ()
    assert WordFix.of("Herdr = хердр").apply("хертр").spans[0].sound


def test_the_seed_rules_until_the_owner_has_a_copy(tmp_path: Path):
    path = tmp_path / "state" / "replacements.txt"
    fix = WordFix(str(path))
    assert fix.size == len(listed.listed(listed.SEED.read_text(encoding="utf-8")))
    assert fix.apply("в хердре").text == "в Herdr"

    listed.add(path, "Herdr", ["хёрдер"])
    assert "хёрдер" in listed.entries(path)[1].heard
    listed.add(path, "Quiet", ["квайт"])
    assert fix.apply("открой квайт").text == "открой Quiet"
    assert listed.entries(path)[-1] == Listed("Quiet", ("квайт",))
    assert not list(path.parent.glob(".*"))  # the atomic write left no temp file

    assert listed.remove(path, "Quiet", ["КВАЙТ"])
    assert fix.apply("открой квайт").text == "открой квайт"
    assert not listed.remove(path, "Nothing")

    listed.edit(path, Listed("herdr", ("хердр",)), replacing="Herdr")
    assert fix.apply("в хердре").text == "в herdr"

    listed.reset(path)
    assert not path.exists()
    assert fix.apply("в хердре").text == "в Herdr"


def test_a_hand_edit_is_read_on_the_next_apply(tmp_path: Path):
    path = tmp_path / "replacements.txt"
    path.write_text("Herdr = хердр\n", encoding="utf-8")
    fix = WordFix(str(path))
    assert fix.size == 1
    path.write_text("Herdr = хердр\nQuiet = квайт\n", encoding="utf-8")
    assert fix.apply("квайт").text == "Quiet"
    assert fix.size == 2


def test_a_long_text_against_the_seed_list_stays_well_inside_a_streaming_frame():
    import time

    seeded = WordFix()  # the shipped list: ~100 entries, as a phone's
    text = "Сейчас я диктую через гигаам и смотрю как кодрот работает с локальной моделью. " * 20
    start = time.perf_counter()
    seeded.apply(text)
    # 1580 chars took 317 ms before forms were indexed by first word, 4 ms after (S26)
    assert time.perf_counter() - start < 0.1
