"""Checks of a written report against its sources: subject, numbers, main options, false statements."""
import json
import time
from types import SimpleNamespace

import pytest

from app.services.answer_synthesizer import AnswerSynthesizer, Passage, _SourceCheck, split_passages
from app.services.claim_extractor import ClaimExtractor
from app.services.report_checks import about_subject, doubtful_numbers, facts_about, frequent_names, units_of
from app.services.scraper import ScraperService, _plain_markdown

BENCH = """# Voice benchmarks
## RTX 3090 (24GB VRAM)
| Model | RTF | Latency |
| --- | --- | --- |
| Alpha-TTS | 0.52 | 78 ms |
| Beta Voice | 0.95 | 140 ms |

## RTX 4090 (24GB VRAM)
| Model | RTF | Latency |
| --- | --- | --- |
| Alpha-TTS | 0.38 | 52 ms |

Alpha-TTS scored 1281 and Beta Voice scored 1175 in December. Alpha-TTS speaks 30 languages. Beta Voice is released under the MIT license."""
NAMES = ["Alpha-TTS", "Beta Voice"]


def _page(url, content, title="", id=1):
    return SimpleNamespace(id=id, url=url, title=title, content=content)


PAGE = _page("https://bench.com/a", BENCH)
UNITS = {PAGE.url: units_of(BENCH)}


class FakeLLM:
    def __init__(self, **replies):
        self.replies, self.stages = replies, []

    async def generate_response(self, prompt, schema=None, stage="", **_):
        self.stages.append(stage)
        reply = self.replies[stage]
        reply = reply(prompt) if callable(reply) else reply
        return reply if isinstance(reply, str) else json.dumps(reply)


def _check(llm, pages=(PAGE,), facts=None):
    sources = [Passage(page_id=p.id, url=p.url, title="", text="") for p in pages]
    facts = facts or {n: [(PAGE, f"{n} fact")] for n in NAMES}
    units = {p.url: units_of(p.content) for p in pages}
    return _SourceCheck(AnswerSynthesizer(llm), pages, facts, units, sources, lambda passage: [s.url for s in sources].index(passage.url) + 1)


@pytest.mark.parametrize("statement, doubted", [
    ("| Alpha-TTS | RTX 4090 | 0.38 | 52 ms |", None),
    ("| Alpha-TTS | RTX 4090 | 0.52 | 78 ms |", ["0.52", "78"]),
    ("Alpha-TTS scored 1281.", None),
    ("Alpha-TTS scored 1,175.", ["1175"]),
    ("Alpha-TTS scored 1175 and Beta Voice scored 1281.", ["1175", "1281"]),
    ("Alpha-TTS takes 78 ms on a CPU.", ["78"]),
    ("It came out in 2026.", None),
    ("Alpha-TTS speaks 30 languages on a CPU.", None),
])
def test_a_number_must_belong_to_what_the_statement_names(statement, doubted):
    doubt = doubtful_numbers(statement, [PAGE], NAMES, UNITS)
    assert (doubt and doubt.numbers) == doubted


def test_a_name_may_be_shortened_in_the_source():
    page = _page("https://a.com/", "Kokoro scores 1060, below Phonon at 1105.")
    units = {page.url: units_of(page.content)}
    assert doubtful_numbers("Kokoro scores 1105.", [page], ["Kokoro", "Phonon 31M"], units).numbers == ["1105"]
    assert doubtful_numbers("Kokoro scores 1060.", [page], ["Kokoro", "Phonon 31M"], units) is None


def test_pages_about_something_else_are_left_out():
    voices = [_page(f"https://v{i}.com/", "A TTS model. This TTS is fast.") for i in range(4)]
    chat = _page("https://chat.com/", "A chat model that writes code. No speech.")
    assert about_subject([*voices, chat], ["text-to-speech", "TTS"]) == voices
    singular = [_page(f"https://m{i}.com/", "", title="mRNA vaccine") for i in range(4)]
    assert about_subject([*singular, chat], ["mRNA vaccines"]) == singular
    # Names that fit almost nothing are the wrong names
    assert about_subject([*voices, chat], ["phoneme"]) == [*voices, chat]


def test_names_and_facts_come_from_several_sites():
    pages = [_page(f"https://s{i}.com/", f"We tried Alpha-TTS again. {BENCH}", id=i) for i in range(3)]
    units = {p.url: units_of(p.content) for p in pages}
    assert ("Alpha-TTS", 3) in frequent_names(pages)
    facts = facts_about("Alpha-TTS", pages, units, ["latency"])
    assert len({p.url for p, _ in facts}) == 3 and "Model: Alpha-TTS; RTF: 0.52; Latency: 78 ms" in [t for _, t in facts]


def test_passages_keep_their_heading_and_table_header():
    table = "## RTX 3090\n| Model | RTF |\n| --- | --- |\n" + "\n".join(f"| Model {i} | 0.{i} |" for i in range(10, 60))
    parts = split_passages(table, 400)
    assert len(parts) > 1 and all("| Model | RTF |\n| --- | --- |" in p and p.startswith("## RTX 3090") for p in parts)


def test_reading_a_page_keeps_headings_and_tables():
    rows = "".join(f"<tr><td>Alpha {i}</td><td>0.{i}</td></tr>" for i in range(10, 20))
    body = "".join(f"<h2>RTX {n}</h2><p>{'These numbers were measured by us on this card with long and short text. ' * 4}</p>"
                   f"<table><tr><th>Model</th><th>RTF</th></tr>{rows}</table>" for n in (3090, 4090))
    text = ScraperService._extract_content(f"<html><body><article><h1>Benchmarks</h1>{body}</article></body></html>", "https://a.com/")
    text = text if isinstance(text, str) else text[0]
    assert "## RTX 3090" in text and "## RTX 4090" in text and "| Alpha 10 | 0.10 |" in text


@pytest.mark.parametrize("hostile", [
    "|" + "-" * 200_000 + "x", "| " + "- " * 100_000 + "x", "1," * 100_000 + "x", "1" * 200_000 + "x", "1.1," * 50_000,
    "**a " * 50_000, "__a" * 60_000, "*a " * 60_000, "`a" * 90_000, " " * 200_000 + "x\n|", "\n" * 200_000, "# " * 90_000, "#\n" * 90_000,
    "| a" * 60_000 + " |\n|" + " --- |" * 30_000 + "\n" + "| Alpha | 1 |\n" * 5_000, "## " + "h" * 100_000 + "\n" + "word one. " * 10_000,
], ids=lambda page: f"{page[:6]!r}")
def test_a_hostile_page_is_handled_quickly_and_within_limits(hostile):
    started = time.perf_counter()
    page = _page("https://bad.com/", hostile)
    units = {page.url: units_of(hostile)}
    facts_about("Alpha", [page], units, [])
    _plain_markdown(hostile)
    assert all(len(p) <= 2 * 1200 for p in split_passages(hostile, 1200))
    assert all(len(c) <= 4000 + 210 for _, c in ClaimExtractor("", "").chunk_text(hostile))
    assert time.perf_counter() - started < 5


def test_many_small_cells_under_long_headings_stay_small():
    headings = "\n".join(f"{'#' * level} {'h' * 5_000}" for level in range(1, 7))
    for cells in ("|" * 7_000, "| a" * 2_000 + " |"):
        units = units_of(f"{headings}\n" + f"{cells}\n" * 60)
        assert len(units) <= 20_000 and sum(len(u.context) + len(u.text) for u in units) < 13_000_000
    assert len(units_of("| a | b |\n" * 50_000)) == 20_000


@pytest.mark.parametrize("text", ["--- | ---", "A sentence to keep.\n--- | ---", "Name | Size\n--- | ---\nAlpha | 5"])
def test_a_divider_without_a_table_removes_nothing(text):
    assert AnswerSynthesizer._clean_markdown_tables(text) == text


async def test_only_the_wrong_sentence_of_an_entry_goes():
    llm = FakeLLM(answer_number_check={"belongs_to": "Beta Voice", "supported": False})
    text = "- **Alpha-TTS**: It scored 1175 [1]. It takes 52 ms on an RTX 4090 [1].\n- **Beta Voice**: It scored 1175 [1]."
    assert await _check(llm).keep_supported(text) == (
        "- **Alpha-TTS**: It takes 52 ms on an RTX 4090 [1].\n- **Beta Voice**: It scored 1175 [1].")
    assert llm.stages == ["answer_number_check"]


async def test_a_number_found_on_another_page_gets_that_citation():
    other = _page("https://other.com/", "Nothing about it here.", id=2)
    assert await _check(FakeLLM(), [other, PAGE]).keep_supported("Alpha-TTS scored 1281 [1].") == "Alpha-TTS scored 1281 [2]."


async def test_a_false_row_goes_without_splitting_the_table():
    llm = FakeLLM(
        answer_fact_sheet=lambda p: {"false": [1] if "Statements from a report:\n1. Beta Voice" in p else []},
        answer_fact_check={"line": "MIT", "verdict": "contradicted"})
    table = "| Model | License |\n| --- | --- |\n| Beta Voice | Non-commercial [1] |\n| Alpha-TTS | Apache [1] |"
    assert await _check(llm).drop_false_claims([("Licenses", table)]) == [
        ("Licenses", "| Model | License |\n| --- | --- |\n| Alpha-TTS | Apache [1] |")]


async def test_what_a_removed_sentence_was_about_is_not_passed_on():
    no = FakeLLM(answer_number_check={"belongs_to": "", "supported": False})
    prose = "Beta Voice is small [1]. Alpha-TTS scored 1175 [1]. It is free [1]. Beta Voice is old [1]."
    assert await _check(no).keep_supported(prose) == "Beta Voice is small [1]. Beta Voice is old [1]."
    entry = "- **Alpha-TTS**: It is free [1]. It is fast [1]."
    assert _SourceCheck._statements([("A", entry)]) == ["Alpha-TTS: It is free [1].", "Alpha-TTS: It is fast [1]."]
    assert _SourceCheck._without(entry, {"Alpha-TTS: It is free [1]."}) == "- **Alpha-TTS**: It is fast [1]."
    assert _SourceCheck._without(entry, {"Alpha-TTS: It is free [1].", "Alpha-TTS: It is fast [1]."}) == ""


async def test_a_failed_check_removes_nothing():
    def broken(_):
        raise RuntimeError("no reply")
    sections = [("A", "Alpha-TTS is fast [1]. Alpha-TTS is slow [1]. Beta Voice is fast [1]. Beta Voice is slow [1].")]
    check = _check(FakeLLM(answer_fact_sheet=broken, answer_contradictions=broken))
    assert await check.drop_false_claims(sections) == sections
    assert await check.drop_contradictions(sections) == sections


async def test_the_unsupported_side_of_a_contradiction_goes():
    llm = FakeLLM(answer_contradiction_check=lambda p: {"shared_property": "license", "one_must_be_wrong": "MIT" in p},
                  answer_statement_check=lambda p: {"stated": "Statement: Beta Voice is MIT" in p})
    sections = [("A", "Beta Voice is MIT licensed [1]. Alpha-TTS is quick [1]."), ("B", "Beta Voice is non-commercial [1]. Alpha-TTS is small [1].")]
    llm.replies["answer_contradictions"] = {"pairs": [[1, 3], [2, 4], [2, 2], [9, 1]]}
    assert await _check(llm).drop_contradictions(sections) == [sections[0], ("B", "Alpha-TTS is small [1].")]


async def test_options_use_the_name_that_has_the_subject_in_it():
    text = "We ran Qwen3 today. We ran Qwen3-TTS with 97 ms latency today. We ran Qwen3-TTS-12Hz today. We ran Kokoro-82M on 1 CPU today."
    pages = [_page(f"https://s{i}.com/", text, id=i) for i in range(3)]

    def pick(prompt):
        names = prompt.split("\n\n")[0].splitlines()[1:]
        return {"chosen": [int(n.split(".")[0]) for n in names if n.split(". ")[1] in ("Qwen3", "Qwen3-TTS-12Hz", "Kokoro-82M")]}

    llm = FakeLLM(answer_names=pick, answer_name_check={"what_it_is": "a model", "is_one": True})
    units = {p.url: units_of(p.content) for p in pages}
    options = await AnswerSynthesizer(llm)._main_options("TTS models", pages, units, "Which TTS model?", ["TTS"])
    assert set(options) == {"Qwen3-TTS", "Kokoro-82M"}


def test_a_chunk_starts_with_the_heading_it_is_under():
    chunks = ClaimExtractor("", "").chunk_text("## RTX 3090\n\n" + "Alpha takes 78 ms here. " * 30, max_chunk_size=300, overlap=50)
    assert len(chunks) > 2 and all(text.startswith("## RTX 3090\n\n") for _, text in chunks)
