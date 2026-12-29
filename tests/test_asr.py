"""Speech: plugins by name and in a list, the overlay merge, pinned speech models, hotword pieces,
WAV input, the postprocess chain, load on demand and idle release, the pipe helper, words and their
merge, the routes."""

import asyncio
import hashlib
import json
import struct
import sys
import wave
from array import array
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from local_llm.app import create_app
from local_llm.asr import numbers
from local_llm.asr.audio import AudioError, frame, mono, read_wav, resample, to_speech
from local_llm.asr.merge import NOTHING, collapsed, lead, notation, text_words
from local_llm.asr.models import ModelError, NotDownloaded, Pins
from local_llm.asr.pieces import Pieces, clean, hotwords
from local_llm.asr.pipe import Pipe, PipeError
from local_llm.asr.protocols import Fixed, Samples, Span, Word
from local_llm.asr.sherpa import words_of
from local_llm.asr.speech import Settings, Speech, SpeechError, chain
from local_llm.asr.wordfix import WordFix
from local_llm.config import Config, merge
from local_llm.plugins import BUILTIN, Kind, PluginError, Plugins, build, build_list, build_named
from tests.fakes import Counting, FakeBudget, FakeEngine, Gated, Pacing, config

ROOT = Path(__file__).resolve().parent.parent
REMOTE = {"x-forwarded-for": "100.64.0.1"}


def pins_file(tmp: Path, files: dict[str, bytes]) -> Path:
    lines = ['hosts = ["models.test"]', '[models."m"]', "files = ["]
    for name, data in files.items():
        sha = hashlib.sha256(data).hexdigest()
        url = f"https://models.test/m/{name}"
        lines.append(
            f'  {{ name = "{name}", bytes = {len(data)}, sha256 = "{sha}", url = "{url}" }},'
        )
    lines.append("]")
    path = tmp / "speech.toml"
    path.write_text("\n".join(lines) + "\n")
    return path


def served(files: dict[str, bytes]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[1]
        return httpx.Response(200, content=files[name]) if name in files else httpx.Response(404)

    return httpx.MockTransport(handle)


def app_with(tmp: Path, asr: Settings, plugins: Plugins | None = None, transport=None):
    cfg = replace(config(tmp), asr=asr)
    plugins = plugins or Plugins()
    plugins = replace(plugins, engine=FakeEngine(), budget=FakeBudget())
    return create_app(cfg, hub_transport=transport, plugins=plugins)


def counting(model: bool = False, idle: float = 30, **more) -> Settings:
    table = {"use": "tests.fakes:Counting"} | ({"model": "m"} if model else {})
    return Settings(idle_unload_s=idle, default="c", recognisers={"c": table}, **more)


def wav_bytes(samples: list[int], rate: int, channels: int) -> bytes:
    out = BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(array("h", samples).tobytes())
    return out.getvalue()


def float_wav(samples: list[float], rate: int) -> bytes:
    body = array("f", samples).tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(body))
    return b"RIFF" + struct.pack("<I", 4 + len(chunks) + len(body)) + b"WAVE" + chunks + body


# plugins


def test_speech_builtins_are_registered() -> None:
    assert set(BUILTIN[Kind.RECOGNISER]) == {"sherpa-onnx", "pipe"}
    assert "wordfix" in BUILTIN[Kind.POSTPROCESS]


def test_named_and_listed_builds_name_their_table_and_take_context(tmp_path: Path) -> None:
    built = build_named(
        Kind.RECOGNISER,
        {"a": {"use": "tests.fakes:Counting"}},
        "asr.recognisers",
        {"state": tmp_path},
    )
    assert built["a"].state == tmp_path  # the constructor names it, the table does not set it
    steps = build_list(Kind.POSTPROCESS, [{"use": "tests.fakes:Upper"}], "[asr] postprocess", {})
    assert steps[0].apply("a").text == "A"
    with pytest.raises(PluginError, match=r"\[asr.recognisers.a\] use = .*'speed'"):
        build_named(
            Kind.RECOGNISER,
            {"a": {"use": "tests.fakes:Counting", "speed": 2}},
            "asr.recognisers",
            {},
        )
    with pytest.raises(PluginError, match=r"\[asr\] postprocess\[0\]: no `use`"):
        build_list(Kind.POSTPROCESS, [{}], "[asr] postprocess", {})
    explicit = build(
        Kind.RECOGNISER, {"use": "tests.fakes:Counting", "state": None}, None, {"state": tmp_path}
    )
    assert explicit.state is None  # the table wins over the context


def test_an_overlay_tunes_a_recogniser_or_replaces_it_and_the_list() -> None:
    raw = {"asr": {"recognisers": {"g": {"use": "sherpa-onnx", "model": "m", "threads": 4}}}}
    merge(raw, {"asr": {"recognisers": {"g": {"threads": 2}, "t": {"use": "pipe"}}}})
    assert raw["asr"]["recognisers"] == {
        "g": {"use": "sherpa-onnx", "model": "m", "threads": 2},
        "t": {"use": "pipe"},
    }
    merge(raw, {"asr": {"recognisers": {"g": {"use": "pipe", "model": "x"}}, "postprocess": []}})
    assert raw["asr"]["recognisers"]["g"] == {"use": "pipe", "model": "x"}
    assert raw["asr"]["postprocess"] == []
    assert "t" in raw["asr"]["recognisers"]


@pytest.mark.parametrize("platform", ["mac", "android"])
def test_each_platform_builds_its_recognisers(tmp_path: Path, platform: str) -> None:
    cfg = Config.load(ROOT / "config.toml", tmp_path, "llama-server", platform)
    speech = Speech(cfg.asr, tmp_path)
    assert cfg.asr.default in speech.names()
    assert all(speech.state(n)["downloaded"] is False for n in speech.names())
    assert speech.replacements() == tmp_path / "replacements.txt"
    assert "sherpa_onnx" not in sys.modules or platform == "mac"


def test_an_unknown_model_or_default_fails_at_start(tmp_path: Path) -> None:
    pins = pins_file(tmp_path, {"a.bin": b"a"})
    bad = Settings(models=pins, recognisers={"c": {"use": "tests.fakes:Counting", "model": "x"}})
    with pytest.raises(ModelError, match="no model 'x'; known: m"):
        Speech(bad, tmp_path)
    with pytest.raises(SpeechError, match="default"):
        Speech(replace(counting(), default="nope"), tmp_path)


# speech models


def test_the_pins_file_is_checked_whole(tmp_path: Path) -> None:
    pins = Pins.load(ROOT / "platforms/speech/models.toml")
    assert "gigaam-v4" in pins.models and "tinyasr-en-ru-uk" in pins.models
    assert [f.name for f in pins.models["tinyasr-en-ru-uk"]] == [
        "en-ru-uk.tzf.gz",
        "silero_vad.onnx.gz",
        "tinylid.bin.gz",
    ]
    for name, files in pins.models.items():  # several languages need the model that picks one
        if name.startswith("tinyasr-"):
            several = "-" in name.removeprefix("tinyasr-")
            assert (files[-1].name == "tinylid.bin.gz") == several, name
    (tmp_path / "bad.toml").write_text('[models.m]\nfiles = [{ name = "a" }]\n')
    with pytest.raises(ModelError, match="a file needs"):
        Pins.load(tmp_path / "bad.toml")


def test_a_model_downloads_checked_and_is_removed(tmp_path: Path) -> None:
    files = {"a.bin": b"alpha" * 100, "b.bin": b"beta"}
    asr = counting(model=True, models=pins_file(tmp_path, files))
    with TestClient(app_with(tmp_path, asr, transport=served(files))) as c:
        [state] = c.get("/admin/recognisers").json()
        assert state["downloaded"] is False and state["total_bytes"] == 504
        r = c.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav_bytes([0], 16000, 1))})
        assert r.status_code == 409 and "not downloaded" in r.json()["detail"]
        assert c.post("/admin/recognisers/c/download").status_code == 202
        for _ in range(100):
            state = c.get("/admin/recognisers").json()[0]
            if state["downloaded"]:
                break
            asyncio.run(asyncio.sleep(0.01))
        assert state["download"]["state"] == "ready" and state["bytes_on_disk"] == 504
        assert (
            c.post(
                "/v1/audio/transcriptions", files={"file": ("a.wav", wav_bytes([0] * 10, 16000, 1))}
            ).json()["text"]
            == "10."
        )
        assert c.delete("/admin/recognisers/c").json() == {"freed_bytes": 504}
        assert c.get("/admin/recognisers").json()[0]["downloaded"] is False
        assert c.delete("/admin/recognisers/nope").status_code == 404


def test_a_corrupt_file_never_takes_its_name(tmp_path: Path) -> None:
    pins = pins_file(tmp_path, {"a.bin": b"alpha"})
    with TestClient(
        app_with(
            tmp_path, counting(model=True, models=pins), transport=served({"a.bin": b"alpha"[::-1]})
        )
    ) as c:
        c.post("/admin/recognisers/c/download")
        for _ in range(100):
            state = c.get("/admin/recognisers").json()[0]
            if state["download"]["state"] != "downloading":
                break
            asyncio.run(asyncio.sleep(0.01))
        assert state["download"]["state"] == "failed" and "sha256" in state["download"]["error"]
        assert not (tmp_path / ".cache/speech/m/a.bin").exists()


# pieces


def test_words_are_spelled_by_merge_rank() -> None:
    pieces = Pieces.parse(
        ["<blk> 0", "▁ 1", "h 2", "e 3", "r 4", "d 5", "H 6", "▁h 7", "er 8", "▁her 9", "▁H 10"]
    )
    assert pieces.encode("herd") == ["▁her", "d"]
    assert pieces.encode("xyz") is None
    spelled = hotwords(["herd", "  herd ", "zz"], pieces)
    assert spelled.lines == ["▁her d", "▁H er d"]
    assert spelled.unspellable == ["zz"]
    assert spelled.joined() == "▁her d/▁H er d"
    assert clean(["a/b", "a  b", "x\x00"]) == ["ab", "a b", "x"]


# audio


def test_wav_in_any_rate_and_channels_becomes_16k_mono() -> None:
    stereo = wav_bytes([16384, -16384] * 8000, 8000, 2)  # 1 s at 8 kHz, channels cancel
    speech = to_speech(stereo)
    assert len(speech) == 16000 and max(abs(x) for x in speech) == 0
    wav = read_wav(float_wav([0.5, -0.5], 16000))
    assert list(wav.samples) == [0.5, -0.5]
    assert list(mono(Samples("f", [1, 0, 0.5, 0.5]), 2)) == [0.5, 0.5]
    assert list(resample(Samples("f", [0, 1]), 8000)) == [0, 0.5, 1, 1]
    with pytest.raises(AudioError, match="RIFF"):
        read_wav(b"nope")
    with pytest.raises(AudioError, match="16-bit PCM"):
        read_wav(float_wav([0.5], 16000).replace(b"\x03\x00\x01\x00", b"\x06\x00\x01\x00", 1))
    with pytest.raises(AudioError, match="whole f32"):
        frame(b"abc")


# postprocess


def test_earlier_spans_move_with_a_later_step() -> None:
    class Swap:
        def __init__(self, heard: str, fixed: str) -> None:
            self.heard, self.fixed = heard, fixed

        def apply(self, text: str) -> Fixed:
            at = text.find(self.heard)
            if at < 0:
                return Fixed(text)
            out = text[:at] + self.fixed + text[at + len(self.heard) :]
            return Fixed(out, (Span(at, at + len(self.fixed), self.heard, False),))

    fixed = chain([Swap("cc", "C"), Swap("aa", "AAAA")], "aa bb cc")
    assert fixed.text == "AAAA bb C"
    assert [(s.start, s.end, s.heard) for s in fixed.spans] == [(0, 4, "aa"), (8, 9, "cc")]
    covered = chain([Swap("bb", "B"), Swap("a B", "x")], "a bb")
    assert [(s.start, s.end, s.heard) for s in covered.spans] == [(0, 1, "a B")]


# load and release


def test_a_recogniser_loads_on_demand_and_is_released_when_idle(tmp_path: Path) -> None:
    async def run() -> None:
        speech = Speech(counting(idle=0.05), tmp_path)
        rec = speech.held("c").recogniser
        u = await speech.open(None, ("w",))
        assert speech.state("c")["loaded"] and speech.state("c")["utterances"] == 1
        await speech.done(None, u)
        u = await speech.open("c")  # within the idle time: the pending release is called off
        await asyncio.sleep(0.1)
        assert speech.state("c")["loaded"] and rec.closes == 0
        await speech.done("c", u)
        await asyncio.sleep(0.1)
        assert not speech.state("c")["loaded"] and rec.closes == 1
        assert rec.starts == [("w",), ()]
        await speech.aclose()

    asyncio.run(run())


def test_code_instances_win_over_config(tmp_path: Path) -> None:
    mine = Counting(suffix="!")
    speech = Speech(
        counting(postprocess=[{"use": "tests.fakes:Upper"}]),
        tmp_path,
        Plugins(recognisers={"c": mine}, postprocess=[]),
    )
    assert speech.held("c").recogniser is mine and speech.postprocess == []
    assert speech.state("c")["model"] is None
    with pytest.raises(SpeechError, match="from code"):
        speech.download("c")


# pipe

HELPER = """#!{python}
import struct, sys
args = sys.argv[1:]
if "fail" in args:
    sys.stderr.write("no such language")
    sys.exit(1)
print("ready", flush=True)
total = 0
while True:
    head = sys.stdin.buffer.read(4)
    if len(head) < 4:
        break
    n = struct.unpack("<I", head)[0]
    if n == 0:
        print(f"end {{total}} {{' '.join(args)}}", flush=True)
        if args[-1] == "words":
            print('[{{"text": "т", "start": 0.0, "end": 0.5, "logp": -0.1}}]', flush=True)
        break
    data = sys.stdin.buffer.read(4 * n)
    total += sum(struct.unpack(f"<{{n}}f", data))
    print(f"{{total:g}}", flush=True)
"""


def pipe(tmp: Path, **options) -> Pipe:
    helper = tmp / "helper"
    helper.write_text(HELPER.format(python=sys.executable))
    helper.chmod(0o755)
    pins = pins_file(tmp, {"asr.gz": b"a", "vad.gz": b"v"})
    model = Pins.load(pins).files("m", tmp / "speech")
    model.folder.mkdir(parents=True, exist_ok=True)
    (model.folder / "asr.gz").write_bytes(b"a")
    (model.folder / "vad.gz").write_bytes(b"v")
    return Pipe(model, command=str(helper), **options)


def test_the_pipe_speaks_tinyasr_pipes_protocol(tmp_path: Path) -> None:
    rec = pipe(tmp_path, languages=["ru", "en"], start="ru", threads=2)
    u = rec.start()
    assert u.accept(Samples("f", [1.0, 2.0])) == "3"
    assert u.accept(Samples("f")) == "3"  # nothing to send
    assert u.accept(Samples("f", [0.5])) == "3.5"
    end = f"end 3.5 {tmp_path}/speech/m/asr.gz {tmp_path}/speech/m/vad.gz ru,en ru 2 words"
    assert u.finish() == end
    assert u.words() == (Word("т", 0.0, 0.5, -0.1),)
    u.close()
    rec.want(timestamps=True, probabilities=False)  # times alone still need the words line
    assert rec.words
    # neither wanted: no words argument, which a helper built before words cannot take
    rec.want(timestamps=False, probabilities=False)
    old = rec.start()
    text = old.finish()
    assert text.endswith(" 2") and "words" not in text
    assert old.words() == tuple(text_words(text))  # the text's, for the merge's keys
    old.close()


def test_two_recognisers_merge_into_agreed_words_and_disputes_with_chances() -> None:
    def said(text: str, logp: float = -0.1) -> list[Word]:
        return [Word(w, i, i + 1, logp) for i, w in enumerate(text.split())]

    a = said("Включи свет в спальне.")
    b = said("включи цвет в спальни", -0.9)
    assert notation([a, b]) == "Включи <свет|цвет> в <спальне.|спальни>"
    assert notation([said("ну да"), said("да")]) == f"<ну|{NOTHING}> да"
    assert notation([said("Ёлка, да"), said("елка да")]) == "Ёлка, да"  # case, ё, commas aside
    assert notation([[], []]) == "" and notation([]) == ""
    # a text-only engine, such as Yandex's: a variant without a chance; one dissent is a dispute
    yandex = text_words("включи свет в спальне")
    assert notation([a, b, yandex]) == ("Включи <свет|цвет|свет> в <спальне.|спальни|спальне>")
    assert notation([a, a, text_words("включи свет в спальне сейчас")]) == (
        f"Включи свет в спальне. <{NOTHING}|{NOTHING}|сейчас>"
    )


def test_gigaam_tokens_become_words_doubted_by_their_letters() -> None:
    tokens, times = [" Я", " Вла", "ди", "мир", ","], [0.0, 0.3, 0.4, 0.5, 0.6]
    words = words_of(tokens, times, [-0.2, -0.1, -0.7, -0.3, -5.0], offset=10.0)
    assert words == [Word("Я", 10.0, 10.0, -0.2), Word("Владимир,", 10.3, 10.6, -0.7)]
    assert words_of([" а"], [0.0], [], 0.0) == [Word("а", 0.0, 0.0, 0.0)]  # no log-probs given


def test_a_failing_helper_reports_its_stderr(tmp_path: Path) -> None:
    with pytest.raises(PipeError, match="no such language"):
        pipe(tmp_path, languages=["fail"]).start()
    with pytest.raises(PipeError, match="no `command`"):
        Pipe(pipe(tmp_path).model).start()
    missing = pipe(tmp_path)
    (missing.model.folder / "vad.gz").unlink()
    with pytest.raises(NotDownloaded, match="lacks vad.gz"):
        missing.start()


def test_sherpa_without_its_model_says_so_before_importing(tmp_path: Path) -> None:
    from local_llm.asr.sherpa import Sherpa

    model = Pins.load(ROOT / "platforms/speech/models.toml").files("gigaam-v4", tmp_path)
    with pytest.raises(NotDownloaded, match="gigaam-v4 not downloaded"):
        Sherpa(model).start()


class Segment:
    def __init__(self, samples: list[float], start: int = 0) -> None:
        self.samples, self.start = samples, start


class Detector:
    """Silero as sherpa shows it: every sample is speech, and a part closes at `closes` samples."""

    def __init__(self, closes: int) -> None:
        self.closes, self.open, self.done = closes, [], []

    def accept_waveform(self, window) -> None:
        self.open += list(window)
        if len(self.open) >= self.closes:
            self.done.append(Segment(self.open))
            self.open = []

    def is_speech_detected(self) -> bool:
        return bool(self.open)

    @property
    def current_segment(self) -> Segment:
        return Segment(self.open)

    def empty(self) -> bool:
        return not self.done

    @property
    def front(self) -> Segment:
        return self.done[0]

    def pop(self) -> None:
        self.done.pop(0)

    def flush(self) -> None:
        if self.open:
            self.done.append(Segment(self.open))
            self.open = []


class Decoder:
    """GigaAM as sherpa shows it: a part decodes to its length in samples."""

    def __init__(self) -> None:
        self.decoded: list[int] = []

    def create_stream(self, hotwords: str = ""):
        decoder = self

        class Stream:
            def accept_waveform(self, rate: int, samples: list[float]) -> None:
                decoder.decoded.append(len(samples))
                n = len(samples)
                self.result = SimpleNamespace(
                    text=f"w{n}", tokens=[f"▁w{n}"], timestamps=[0.0], ys_log_probs=[-0.1]
                )

        return Stream()

    def decode_stream(self, stream) -> None:
        pass


def test_gigaam_drafts_its_open_part_and_the_close_replaces_the_draft() -> None:
    from local_llm.asr.sherpa import WINDOW, Dictating

    pauses: list[float] = []

    class Owner:
        def voice(self, pause: float = 0.3) -> Detector:
            pauses.append(pause)
            return Detector(closes=WINDOW * 4)

    decoder = Decoder()
    u = Dictating(Owner(), decoder, "")
    u.pace(0.15, WINDOW / 16000)  # a draft every window of open part
    window = array("f", [0.1] * WINDOW)
    assert pauses == [0.3, 0.15]
    assert u.accept(window) == f"w{WINDOW}"
    assert u.accept(window) == f"w{WINDOW * 2}"
    u.accept(window)
    assert u.accept(window) == f"w{WINDOW * 4}"  # closed: the part's own text, no draft
    assert u.accept(window) == f"w{WINDOW * 4} w{WINDOW}"
    assert u.finish() == f"w{WINDOW * 4} w{WINDOW}"
    assert [w.text for w in u.words()] == [f"w{WINDOW * 4}", f"w{WINDOW}"]  # drafts give no words
    quiet = Dictating(Owner(), Decoder(), "")
    quiet.accept(window)
    assert quiet.accept(window) == ""  # no draft asked: nothing until the part closes


class Silero:
    """Silero with its parts given, in samples; each closes once the audio passes its end."""

    def __init__(self, parts: list[tuple[int, int]]) -> None:
        self.parts, self.heard = list(parts), 0

    def accept_waveform(self, window) -> None:
        self.heard += len(window)

    def empty(self) -> bool:
        return not self.parts or self.parts[0][1] > self.heard

    @property
    def front(self) -> Segment:
        start, end = self.parts[0]
        return Segment([0.1] * (end - start), start)

    def pop(self) -> None:
        self.parts.pop(0)

    def flush(self) -> None:
        self.heard = 10**9


def test_gigaams_near_parts_are_recognised_again_as_one() -> None:
    from local_llm.asr.sherpa import LONGEST_S, PAD_S, Dictating

    s, pad = 16000, int(PAD_S * 16000)
    # 1 s apart: one stretch; 3 s of silence: another; and one that would pass 20 s starts anew
    long = int(LONGEST_S * s)
    parts = [(s, 2 * s), (3 * s, 4 * s), (7 * s, 8 * s), (9 * s, 7 * s + long + 1)]

    class Owner:
        def voice(self, pause: float = 0.3) -> Silero:
            return Silero(parts)

    decoder = Decoder()
    u = Dictating(Owner(), decoder, "", join=2.0)
    u.accept(array("f", bytes(4 * 30 * s)))
    text = u.finish()
    alone = [f"w{s}", f"w{parts[3][1] - parts[3][0]}"]
    assert text.split() == [f"w{3 * s + 2 * pad}", *alone]
    words = u.words()
    assert [w.text for w in words] == text.split() and all(w.cut for w in words)
    assert words[0].start == 1 - PAD_S
    u.close()
    apart = Dictating(Owner(), Decoder(), "")  # no join asked: each part as it was
    apart.accept(array("f", bytes(4 * 30 * s)))
    assert apart.finish().split() == [f"w{s}", f"w{s}", *alone]
    apart.close()


def test_a_cuts_full_stop_stays_only_where_another_engine_stops() -> None:
    def said(text: str, cut: tuple[int, ...] = ()) -> list[Word]:
        return [Word(w, i, i, -0.1, i in cut) for i, w in enumerate(text.split())]

    first = "Fix the. Reflow of it. Please."
    assert notation([said(first, (1, 4, 5)), said("Fix the reflow of it. Please.")]) == (
        "Fix the reflow of it. Please."
    )
    # not a cut's stop, or no engine that punctuates: as the first wrote it
    assert notation([said(first), said("Fix the reflow of it. Please.")]) == first
    assert notation([said(first, (1, 4)), said("fix the reflow of it please")]) == first
    # a name keeps its capital: the other engine writes it so too
    assert notation([said("Ask. Anna.", (0,)), said("Ask Anna.")]) == "Ask Anna."


def test_a_dispute_the_list_settles_is_written_once() -> None:
    fixer = WordFix.of("Coderote = код рот | codrad\nZig = зиг")
    fixed = collapsed(fixer.apply("в <код рот|codrad> на <зиг|∅> и <свет|цвет>"))
    assert fixed.text == "в Coderote на <Zig|∅> и <свет|цвет>"
    assert [fixed.text[s.start : s.end] for s in fixed.spans] == ["Coderote", "Zig"]


def test_the_lists_spellings_are_favoured_beside_a_streams_words(tmp_path: Path) -> None:
    (tmp_path / ".cache").mkdir(exist_ok=True)
    (tmp_path / ".cache/list.txt").write_text("Herdr = хердр\nZig = зиг\n", encoding="utf-8")
    steps = [{"use": "wordfix", "path": "list.txt"}]
    with TestClient(app_with(tmp_path, counting(postprocess=steps))) as c:
        with c.websocket_connect("/v1/audio/stream?word=Anna&word=Zig") as ws:
            ws.send_text("finish")
            ws.receive_json()
        assert Counting.instances[-1].starts == [("Anna", "Zig", "Herdr")]
    with TestClient(app_with(tmp_path, counting(postprocess=steps, favour_list=False))) as c:
        with c.websocket_connect("/v1/audio/stream?word=Anna") as ws:
            ws.send_text("finish")
            ws.receive_json()
        assert Counting.instances[-1].starts == [("Anna",)]


# routes


def post_wav(c: TestClient, data: bytes, **form: str) -> httpx.Response:
    return c.post("/v1/audio/transcriptions", files={"file": ("a.wav", data)}, data=form)


def test_a_stream_hands_its_pause_and_draft_to_a_paced_recogniser(tmp_path: Path) -> None:
    says = {"p": {"use": "tests.fakes:Pacing"}, "c": {"use": "tests.fakes:Counting"}}
    with TestClient(app_with(tmp_path, Settings(default="p", recognisers=says))) as c:
        with c.websocket_connect("/v1/audio/stream?recogniser=p&pause=0.15&draft=1") as ws:
            ws.send_text("finish")
            ws.receive_json()
        with c.websocket_connect("/v1/audio/stream?recogniser=p") as ws:
            ws.send_text("finish")
            ws.receive_json()
        with c.websocket_connect("/v1/audio/stream?recogniser=c&pause=0.15") as ws:
            ws.send_text("finish")
            assert ws.receive_json()["text"] == "0."  # one without a pause ignores it
    assert Pacing.paced == [(0.15, 1.0), (None, None)]


def test_a_stream_answers_every_frame_then_finishes(tmp_path: Path) -> None:
    asr = counting(postprocess=[{"use": "tests.fakes:Upper"}])
    with TestClient(app_with(tmp_path, asr)) as c:
        with c.websocket_connect("/v1/audio/stream?recogniser=c&word=a&word=b") as ws:
            ws.send_bytes(array("f", [0.0] * 1600).tobytes())
            assert ws.receive_json() == {
                "text": "1600",
                "done": False,
                "spans": [{"start": 0, "end": 4, "heard": "1600", "sound": False}],
            }
            ws.send_text("finish")
            assert ws.receive_json()["text"] == "1600."
        assert Counting.instances[-1].starts == [("a", "b")]
        state = c.get("/admin/recognisers").json()[0]
        assert state["utterances"] == 0 and state["loaded"]


def test_frames_that_queue_behind_a_slow_reply_get_one_answer_in_order(tmp_path: Path) -> None:
    Gated.calls.clear()
    Gated.opened.clear()
    asr = counting(postprocess=[{"use": "tests.fakes:Gated"}])
    with (
        TestClient(app_with(tmp_path, asr)) as c,
        c.websocket_connect("/v1/audio/stream?recogniser=c") as ws,
    ):
        for _ in range(4):
            ws.send_bytes(array("f", [0.0] * 1600).tobytes())
        ws.send_text("finish")
        Gated.opened.set()
        first = ws.receive_json()
        replies = [first]
        while not replies[-1]["done"]:
            replies.append(ws.receive_json())
    assert first["text"] == "1600"
    # the three frames read while the first reply waited: one answer, nothing lost or reordered
    assert [r["text"] for r in replies[1:]] == ["6400", "6400."]


def test_a_stream_error_is_a_message_then_a_close(tmp_path: Path) -> None:
    with TestClient(app_with(tmp_path, counting())) as c:
        with c.websocket_connect("/v1/audio/stream?recogniser=nope") as ws:
            assert "no recogniser 'nope'; known: c" in ws.receive_json()["error"]
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()
        with c.websocket_connect("/v1/audio/stream") as ws:
            ws.send_bytes(b"abc")
            assert "whole f32" in ws.receive_json()["error"]
        with c.websocket_connect("/v1/audio/stream") as ws:
            ws.send_text("stop")
            assert "{engine, text}" in ws.receive_json()["error"]
        assert c.get("/admin/recognisers").json()[0]["utterances"] == 0


def test_a_remote_stream_needs_the_token(tmp_path: Path) -> None:
    with TestClient(app_with(tmp_path, counting())) as c:
        with (
            pytest.raises(WebSocketDisconnect) as refused,
            c.websocket_connect("/v1/audio/stream", headers=REMOTE),
        ):
            pass
        assert refused.value.code == 1008
        token = (tmp_path / ".cache/token").read_text().strip()
        with c.websocket_connect(
            "/v1/audio/stream", headers=REMOTE | {"authorization": f"Bearer {token}"}
        ) as ws:
            ws.send_text("finish")
            assert ws.receive_json()["done"] is True
        assert post_wav(c, wav_bytes([0], 16000, 1), model="c").status_code == 200
        assert c.post("/v1/audio/transcriptions", headers=REMOTE).status_code == 401


def test_a_transcription_takes_openais_form(tmp_path: Path) -> None:
    with TestClient(app_with(tmp_path, counting())) as c:
        clip = wav_bytes([0] * 8000, 8000, 1)  # 1 s at 8 kHz: 16000 samples once resampled
        assert post_wav(c, clip, model="c").json() == {"text": "16000.", "spans": []}
        r = post_wav(c, clip, response_format="text")
        assert r.text == "16000." and r.headers["content-type"].startswith("text/plain")
        assert post_wav(c, clip, response_format="srt").status_code == 400
        assert post_wav(c, b"nope").status_code == 400
        assert post_wav(c, clip, model="whisper-1").status_code == 404


def test_a_spelled_number_agrees_with_its_digits() -> None:
    assert [
        numbers.value(t.split())
        for t in ("пятнадцать", "двадцать пять", "две тысячи двадцать шесть", "сто", "тысяча")
    ] == [15, 25, 2026, 100, 1000]
    assert [
        numbers.value(t.split()) for t in ("пять пять", "двадцать сто", "ноль пять", "свет", "")
    ] == [None] * 5
    assert numbers.value(["Пятнадцати,"]) == 15  # case, punctuation, an oblique form

    def said(text: str) -> list[Word]:
        return [Word(w, i, i + 1, -0.1) for i, w in enumerate(text.split())]

    gigaam = said("Поставь таймер на 25 минут.")
    yandex = text_words("поставь таймер на двадцать пять минут")
    assert notation([gigaam, yandex]) == "Поставь таймер на 25 минут."
    assert notation([said("на 15 минут"), text_words("на пять минут")]) == "на <15|пять> минут"
    assert notation([said("пять пять"), said("5 5")]) == "пять пять"


def test_a_dispute_that_enough_engines_settle_alike_is_their_words() -> None:
    def said(text: str) -> list[Word]:
        return [Word(w, i, i + 1, -0.1) for i, w in enumerate(text.split())]

    gigaam, tinyasr = said("выключи свет в офисе"), said("выпивший свет в офисе")
    yandex = text_words("Выключи свет в офисе")
    assert notation([gigaam, tinyasr, yandex]) == "<выключи|выпивший|Выключи> свет в офисе"
    assert notation([gigaam, tinyasr, yandex], agree=2) == "выключи свет в офисе"
    assert notation([gigaam, tinyasr, yandex], agree=3) == "<выключи|выпивший|Выключи> свет в офисе"
    # Nothing heard settles nothing: what one engine heard stays for the model to weigh.
    late = text_words("выключи свет в офисе сейчас")
    assert (
        notation([gigaam, gigaam, late], agree=2)
        == f"выключи свет в офисе <{NOTHING}|{NOTHING}|сейчас>"
    )
    assert notation([[], [], text_words("выключи свет")], agree=2) == (
        f"<{NOTHING}|{NOTHING}|выключи свет>"
    )
    # A tie stays a dispute; so do two engines, which can only tie or agree.
    four = [said("свет"), said("свет"), said("цвет"), said("цвет")]
    assert notation(four, agree=2) == "<свет|свет|цвет|цвет>"
    assert notation([said("свет"), said("цвет")], agree=2) == "<свет|цвет>"


def test_a_wake_word_is_cut_from_every_engine_before_the_merge(tmp_path: Path) -> None:
    def said(text: str) -> list[Word]:
        return [Word(w, i, i + 1, -0.1) for i, w in enumerate(text.split())]

    skip = frozenset({"алиса", "алис"})
    assert [w.text for w in lead(said("Алиса, Алис выключи свет"), skip)] == ["выключи", "свет"]
    assert lead(said("свет Алиса"), skip) == said("свет Алиса")[:2]  # only at the start
    says = {
        "a": {"use": "tests.fakes:Saying", "says": "Алиса, выключи свет", "logp": -0.1},
        "b": {"use": "tests.fakes:Saying", "says": "алиса выпивший свет", "logp": -0.5},
    }
    with TestClient(app_with(tmp_path, Settings(default="a", recognisers=says))) as c:
        with c.websocket_connect("/v1/audio/stream?recogniser=a&recogniser=b&skip=Алиса") as ws:
            ws.send_text(json.dumps({"engine": "yandex", "text": "Выключи свет"}))
            ws.send_text("finish")
            done = ws.receive_json()
            # Merged without it; each engine's own text stays as heard.
            assert done["text"] == "<выключи|выпивший|Выключи> свет"
            assert done["engines"]["a"]["text"] == "Алиса, выключи свет"
        with c.websocket_connect(
            "/v1/audio/stream?recogniser=a&recogniser=b&skip=Алиса&agree=2"
        ) as ws:
            ws.send_text(json.dumps({"engine": "yandex", "text": "Выключи свет"}))
            ws.send_text("finish")
            done = ws.receive_json()
            assert done["text"] == "выключи свет"
            assert done["engines"]["b"]["text"] == "алиса выпивший свет"
        with c.websocket_connect("/v1/audio/stream?recogniser=a&skip=алиса") as ws:
            ws.send_text("finish")
            assert ws.receive_json()["text"] == "выключи свет"


def test_two_recognisers_merge_on_the_stream_and_the_file_route(tmp_path: Path) -> None:
    says = {
        "a": {"use": "tests.fakes:Saying", "says": "свет в спальне", "logp": -0.1},
        "b": {"use": "tests.fakes:Saying", "says": "цвет в спальне", "logp": -0.5},
        "c": {"use": "tests.fakes:Counting"},
    }
    asr = Settings(default="a", recognisers=says)
    merged = "<свет|цвет> в спальне"

    def words(text: str, logp: float) -> list[dict[str, Any]]:
        return [
            {"text": w, "start": i, "end": i + 1, "logp": logp} for i, w in enumerate(text.split())
        ]

    with TestClient(app_with(tmp_path, asr)) as c:
        with c.websocket_connect("/v1/audio/stream?recogniser=a&recogniser=b") as ws:
            ws.send_bytes(array("f", [0.0] * 1600).tobytes())
            assert ws.receive_json()["text"] == "1600"  # the first's text until the end
            ws.send_text(json.dumps({"engine": "yandex", "text": "свет в спальне"}))
            ws.send_text("finish")
            engines = {
                "a": {"text": "свет в спальне", "words": words("свет в спальне", -0.1)},
                "b": {"text": "цвет в спальне", "words": words("цвет в спальне", -0.5)},
                "yandex": {"text": "свет в спальне"},
            }
            done = {"text": "<свет|цвет|свет> в спальне", "done": True, "spans": []}
            assert ws.receive_json() == done | {"engines": engines}
        with c.websocket_connect("/v1/audio/stream?recogniser=a") as ws:  # one: its own text
            ws.send_text("finish")
            assert ws.receive_json()["text"] == "свет в спальне"
        with c.websocket_connect("/v1/audio/stream?recogniser=a") as ws:
            ws.send_text(json.dumps({"engine": "a", "text": "twice"}))
            assert "already" in ws.receive_json()["error"]
        clip = wav_bytes([0] * 1600, 16000, 1)
        assert post_wav(c, clip, model="a+b").json()["text"] == merged
        assert post_wav(c, clip, model="a+c").status_code == 422  # Counting gives no words
        assert post_wav(c, clip, model="a+x").status_code == 404


def test_the_replacement_list_is_edited_line_by_line(tmp_path: Path) -> None:
    asr = counting(postprocess=[{"use": "wordfix", "path": "replacements.txt"}])
    with TestClient(app_with(tmp_path, asr)) as c:
        seed = c.get("/admin/replacements").json()
        assert seed and {"canonical", "heard"} <= seed[0].keys()
        listed = c.post("/admin/replacements", json={"canonical": "Partlab", "heard": ["партлаб"]})
        assert {"canonical": "Partlab", "heard": ["партлаб"]} in listed.json()
        assert (tmp_path / ".cache/replacements.txt").exists()
        clip = wav_bytes([0], 16000, 1)
        assert post_wav(c, clip).json()["text"] == "1."
        edited = c.put(
            "/admin/replacements/Partlab",
            json={"canonical": "PartLab", "heard": ["партлаб", "парт лаб"]},
        )
        assert {"canonical": "PartLab", "heard": ["парт лаб", "партлаб"]} in edited.json()
        assert (
            c.delete("/admin/replacements/PartLab", params={"heard": ["парт лаб"]}).status_code
            == 200
        )
        assert c.delete("/admin/replacements/Nobody").status_code == 404
        assert c.post("/admin/replacements/reset").json() == seed
    with TestClient(app_with(tmp_path, counting())) as c:
        assert c.get("/admin/replacements").status_code == 404


def test_a_kept_recogniser_loads_stays_past_idle_and_outlives_a_restart(tmp_path: Path) -> None:
    async def run() -> None:
        speech = Speech(counting(idle=0.05), tmp_path)
        rec = speech.held("c").recogniser
        state = await speech.keep("c", True)
        assert state["loaded"] and state["kept"] and rec.starts == [()]
        await speech.done("c", await speech.open("c"))
        await asyncio.sleep(0.1)
        assert speech.state("c")["loaded"] and rec.closes == 0
        await speech.aclose()

        again = Speech(counting(idle=0.05), tmp_path)
        assert again.state("c")["kept"] and not again.state("c")["loaded"]
        await again.load_kept()
        assert again.state("c")["loaded"]
        await again.keep("c", False)
        await asyncio.sleep(0.1)
        assert not again.state("c")["loaded"]
        await again.aclose()

    asyncio.run(run())


def test_the_keep_route_answers_for_recognisers(tmp_path: Path) -> None:
    with TestClient(app_with(tmp_path, counting())) as c:
        assert c.put("/admin/recognisers/nope/keep", json={"keep": True}).status_code == 404
        r = c.put("/admin/recognisers/c/keep", json={"keep": True})
        assert r.status_code == 200 and r.json()["kept"] and r.json()["loaded"]
        assert [s["kept"] for s in c.get("/admin/recognisers").json()] == [True]


def test_a_pipes_languages_come_from_its_file_and_change_from_the_next_utterance(
    tmp_path: Path,
) -> None:
    rec = pipe(tmp_path, languages=["ru", "en"], start="en")
    assert rec.languages() == ("en", "ru")
    assert rec.known_languages() == ()  # asr.gz is no tinyasr name: nothing settable
    with pytest.raises(ValueError, match="one or more of"):
        rec.set_languages(("ru",))
    pins = pins_file(tmp_path, {"en-ru-uk.tzf.gz": b"a", "vad.gz": b"v"})
    named = Pipe(Pins.load(pins).files("m", tmp_path / "s"), command="x", languages=["ru", "en"])
    assert named.known_languages() == ("en", "ru", "uk")
    named.set_languages(("ru",))
    assert named.languages() == ("ru",) and named.start_language == "ru"
    with pytest.raises(ValueError):
        named.set_languages(("de",))


def test_the_languages_route_sets_a_lingual_recogniser_and_outlives_a_restart(
    tmp_path: Path,
) -> None:
    table = {"use": "tests.fakes:Lingual"}
    settings = Settings(default="l", recognisers={"l": table, "c": {"use": "tests.fakes:Counting"}})
    with TestClient(app_with(tmp_path, settings)) as c:
        assert (
            c.put("/admin/recognisers/nope/languages", json={"languages": ["ru"]}).status_code
            == 404
        )
        assert (
            c.put("/admin/recognisers/c/languages", json={"languages": ["ru"]}).status_code == 422
        )
        assert (
            c.put("/admin/recognisers/l/languages", json={"languages": ["de"]}).status_code == 422
        )
        assert c.put("/admin/recognisers/l/languages", json={"languages": []}).status_code == 422
        r = c.put("/admin/recognisers/l/languages", json={"languages": ["en", "ru"]})
        assert r.status_code == 200 and r.json()["languages"] == ["en", "ru"]
        states = {s["name"]: s for s in c.get("/admin/recognisers").json()}
        assert states["l"]["known_languages"] == ["en", "ru", "uk"]
        assert states["c"]["languages"] is None
    with TestClient(app_with(tmp_path, settings)) as c:
        states = {s["name"]: s for s in c.get("/admin/recognisers").json()}
        assert states["l"]["languages"] == ["en", "ru"]


def test_each_recogniser_hands_the_client_only_the_word_fields_it_is_set_to(
    tmp_path: Path,
) -> None:
    says = {
        "a": {"use": "tests.fakes:Saying", "says": "свет в спальне", "logp": -0.1},
        "b": {
            "use": "tests.fakes:Saying",
            "says": "цвет в спальне",
            "logp": -0.5,
            "timestamps": False,
        },
        "c": {
            "use": "tests.fakes:Saying",
            "says": "свет в спальне",
            "timestamps": False,
            "probabilities": False,
        },
    }
    asr = Settings(default="a", recognisers=says)

    def finished(c: TestClient) -> dict[str, Any]:
        with c.websocket_connect("/v1/audio/stream?recogniser=a&recogniser=b&recogniser=c") as ws:
            ws.send_text("finish")
            return ws.receive_json()

    with TestClient(app_with(tmp_path, asr)) as c:
        done = finished(c)
        assert done["text"] == "<свет|цвет|свет> в спальне"  # the merge keeps every engine
        engines = done["engines"]
        assert engines["a"]["words"][0] == {"text": "свет", "start": 0, "end": 1, "logp": -0.1}
        assert engines["b"]["words"][0] == {"text": "цвет", "logp": -0.5}  # absent, not null
        assert engines["c"] == {"text": "свет в спальне"}  # neither: the text alone
        states = {s["name"]: s for s in c.get("/admin/recognisers").json()}
        assert (states["b"]["timestamps"], states["b"]["probabilities"]) == (False, True)

        assert c.put("/admin/recognisers/x/words", json={"timestamps": True}).status_code == 404
        assert c.put("/admin/recognisers/a/words", json={}).status_code == 422
        assert c.put("/admin/recognisers/a/words", json={"timestamps": "no"}).status_code == 422
        r = c.put("/admin/recognisers/a/words", json={"probabilities": False})
        assert r.status_code == 200
        assert (r.json()["timestamps"], r.json()["probabilities"]) == (True, False)
        c.put("/admin/recognisers/c/words", json={"timestamps": True})
        engines = finished(c)["engines"]
        assert engines["a"]["words"][0] == {"text": "свет", "start": 0, "end": 1}
        assert engines["c"]["words"][0] == {"text": "свет", "start": 0, "end": 1}
    with TestClient(app_with(tmp_path, asr)) as c:  # the choices outlive a restart
        states = {s["name"]: s for s in c.get("/admin/recognisers").json()}
        assert (states["a"]["timestamps"], states["a"]["probabilities"]) == (True, False)
        assert (states["c"]["timestamps"], states["c"]["probabilities"]) == (True, False)


def test_a_recogniser_that_saves_work_hears_which_word_fields_are_wanted(tmp_path: Path) -> None:
    table = {"use": "tests.fakes:Saying", "says": "да", "probabilities": False}
    speech = Speech(Settings(recognisers={"s": table}), tmp_path)
    rec = speech.held("s").recogniser
    assert rec.wanted == [(True, False)]
    speech.set_words("s", False, None)
    assert rec.wanted[-1] == (False, False)
    with pytest.raises(SpeechError, match="true or false"):
        Speech(Settings(recognisers={"s": table | {"timestamps": "yes"}}), tmp_path)
