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


def _row(heard: str, lamps: str, turn: list[dict]) -> dict:
    now = f"Сейчас 2026-12-21 17:29.\nТаймеров нет.\n{lamps}"
    items = [{"role": "system", "content": MEMORY}, {"role": "system", "content": now}]
    return {"heard": heard, "input": [*items, {"role": "user", "content": heard}], "turn": turn}


def test_a_conversation_only_appends() -> None:
    call = {"type": "function_call", "call_id": "c1", "name": "set_lamp", "arguments": "{}"}
    done = {"type": "function_call_output", "call_id": "c1", "output": "Принято."}
    said = {"role": "assistant", "content": [{"type": "output_text", "text": "Принято."}]}
    rows = [
        _row("Выключи свет", "Лампы:\nOffice: включено", [call, done, said]),
        _row("Как дела", "Лампы:\nOffice: включено", [said]),
        _row("Включи", "Лампы:\nOffice: выключено", [said]),
    ]
    (first, _), (second, _), (third, _) = bench.conversation("SYS", rows)
    assert second[: len(first)] == first
    assert third[: len(second)] == second
    assert [m["role"] for m in second[2:]] == ["assistant", "tool", "assistant", "user"]
    assert second[2]["tool_calls"][0]["function"]["name"] == "set_lamp"
    # Unchanged lamps are not repeated; changed ones are.
    assert second[-1]["content"] == "Сейчас 2026-12-21 17:29.\n\nКак дела"
    assert third[-1]["content"] == "Сейчас 2026-12-21 17:29.\nЛампы:\nOffice: выключено\n\nВключи"


def test_examples_follow_the_system_turn_as_turns() -> None:
    call = {
        "type": "function_call",
        "call_id": "example_1",
        "name": "set_volume",
        "arguments": "{}",
    }
    done = {"type": "function_call_output", "call_id": "example_1", "output": "Готово."}
    items = [
        {"role": "user", "content": "Тише"},
        call,
        done,
        {"role": "assistant", "content": "Да."},
    ]
    examples = bench.chat_of(items)
    assert [m["role"] for m in examples] == ["user", "assistant", "tool", "assistant"]
    rows = [_row("Как дела", "Лампы:\nOffice: включено", [])]
    ((msgs, _),) = bench.conversation("SYS", rows, examples)
    assert msgs[1:5] == examples
    assert bench.messages_of("SYS", _items("Свет"), examples=examples)[1:5] == examples
