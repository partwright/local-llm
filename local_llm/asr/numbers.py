"""Russian number words as digits, so engines that spell a number and engines that write it agree
in a merge: Yandex's «двадцать пять минут» against GigaAM's «25 минут»."""

from __future__ import annotations

from .protocols import Word

THOUSAND = 1000
_HUNDREDS, _TENS, _UNITS = 3, 2, 1  # a number's words go from larger to smaller
_ANY = 4


def _forms(table: dict[int, str]) -> dict[str, int]:
    """Each value's forms, space-separated: the cases a recogniser writes after a preposition."""
    return {form: value for value, forms in table.items() for form in forms.split()}


_VALUES = _forms(
    {
        0: "ноль нуль нуля нуле нулю",
        1: "один одна одно одну одного одной одному одним одном",
        2: "два две двух двум двумя",
        3: "три трех трем тремя",
        4: "четыре четырех четырем четырьмя",
        5: "пять пяти пятью",
        6: "шесть шести шестью",
        7: "семь семи семью",
        8: "восемь восьми восемью восьмью",
        9: "девять девяти девятью",
        10: "десять десяти десятью",
        11: "одиннадцать одиннадцати одиннадцатью",
        12: "двенадцать двенадцати двенадцатью",
        13: "тринадцать тринадцати тринадцатью",
        14: "четырнадцать четырнадцати четырнадцатью",
        15: "пятнадцать пятнадцати пятнадцатью",
        16: "шестнадцать шестнадцати шестнадцатью",
        17: "семнадцать семнадцати семнадцатью",
        18: "восемнадцать восемнадцати восемнадцатью",
        19: "девятнадцать девятнадцати девятнадцатью",
        20: "двадцать двадцати двадцатью",
        30: "тридцать тридцати тридцатью",
        40: "сорок сорока",
        50: "пятьдесят пятидесяти пятьюдесятью",
        60: "шестьдесят шестидесяти шестьюдесятью",
        70: "семьдесят семидесяти семьюдесятью",
        80: "восемьдесят восьмидесяти восемьюдесятью",
        90: "девяносто девяноста",
        100: "сто ста",
        200: "двести двухсот двумстам",
        300: "триста трехсот тремстам",
        400: "четыреста четырехсот четыремстам",
        500: "пятьсот пятисот пятистам",
        600: "шестьсот шестисот шестистам",
        700: "семьсот семисот семистам",
        800: "восемьсот восьмисот восьмистам",
        900: "девятьсот девятисот девятистам",
    }
)
_THOUSANDS = frozenset(["тысяча", "тысячи", "тысяч", "тысячу", "тысячей", "тысячам"])


def _plain(word: str) -> str:
    return "".join(c for c in word.lower().replace("ё", "е") if c.isalnum())


def value(words: list[str]) -> int | None:
    """The number these words spell together, or None when they are not one number."""
    total, current, last = 0, 0, _ANY
    for raw in words:
        word = _plain(raw)
        if word in _THOUSANDS:
            if total or current >= THOUSAND:
                return None
            total, current, last = max(current, 1) * THOUSAND, 0, _ANY
            continue
        v = _VALUES.get(word)
        if v is None or (v == 0 and len(words) > 1):
            return None
        order = _HUNDREDS if v >= 100 else _TENS if v >= 20 else _UNITS
        if order >= last:
            return None
        current, last = current + v, order
    return total + current if words else None


def group(words: list[Word]) -> list[Word]:
    """Each run of words that spells one number joined into one word, longest first."""
    out: list[Word] = []
    i = 0
    while i < len(words):
        end = i
        while end < len(words) and value([w.text for w in words[i : end + 1]]) is not None:
            end += 1
        if end == i:
            out.append(words[i])
            i += 1
            continue
        run = words[i:end]
        doubts = [w.logp for w in run if w.logp is not None]
        text = " ".join(w.text for w in run)
        doubt = min(doubts) if doubts else None
        out.append(Word(text, run[0].start, run[-1].end, doubt, run[-1].cut))
        i = end
    return out
