"""The alisa bench builds requests whose prefix every turn shares."""

import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location(
    "bench", pathlib.Path(__file__).parents[1] / "probes" / "bench" / "bench.py"
)
assert _spec and _spec.loader
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

MEMORY = f"{bench.MEMORY_HEAD}, файл за файлом:\n/memories/a.md\nкороче"
STATE = "Сейчас 2026-12-21 17:29.\nЛампы: Office top: включено"


def _items(heard: str) -> list[dict]:
    return [
        {"role": "system", "content": MEMORY},
        {"role": "system", "content": STATE},
        {"role": "user", "content": "Как дела"},
        {"role": "assistant", "content": "Хорошо."},
        {"role": "user", "content": heard},
    ]


def test_context_rides_on_the_last_user_turn() -> None:
    msgs = bench.messages_of("SYS", _items("Выключи свет"))
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[1]["content"] == "Как дела"
    assert msgs[-1]["content"] == f"{MEMORY}\n\n{STATE}\n\nВыключи свет"


def test_memory_in_prefix_drops_the_turns_copy() -> None:
    msgs = bench.messages_of("SYS", _items("Выключи свет"), memory_in_prefix=True)
    assert msgs[-1]["content"] == f"{STATE}\n\nВыключи свет"


def test_common_prefix_stops_at_the_first_difference() -> None:
    assert bench.common_prefix("<s>sys</s><u>MARK", "<s>sys</s><u>QZQZ") == "<s>sys</s><u>"
    assert bench.common_prefix("abc", "abc") == "abc"


def test_gpt_move_names_the_first_tool_or_talk() -> None:
    assert bench.gpt_move([{"type": "web_search_call"}, {"type": "message"}]) == "web_search"
    assert bench.gpt_move([{"type": "function_call", "name": "set_lamp"}]) == "set_lamp"
    assert bench.gpt_move([{"type": "message", "content": []}]) == bench.TALK


def test_hosted_search_becomes_a_function_tool() -> None:
    prompt = {"tools": [{"type": "web_search"}, {"name": "set_lamp", "parameters": {}}]}
    names = [t["function"]["name"] for t in bench.tools_of(prompt)]
    assert names == ["web_search", "set_lamp"]
