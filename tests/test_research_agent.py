import base64
import hashlib
import json

import pytest

from app.core.config import settings
from app.models.fetched_page import FetchedPage
from app.models.search import SearchCandidate
from app.services import research_agent
from app.services.agent_runner import run_agent_session
from app.services.ollama_utils import to_openai_request
from app.services.research_agent import ResearchAgent
from benchmarks import public


class FakeLLM:
    """Replies by stage. A reply may be a value, or a function of the prompt; the last one repeats."""

    model_name = "fake"

    def __init__(self, **replies):
        self.replies = {stage: value if isinstance(value, list) else [value] for stage, value in replies.items()}
        self.prompts = []
        self.last_llm_metrics = []

    async def generate_response(self, prompt, schema=None, stage="", **_):
        self.prompts.append((stage, prompt))
        queue = self.replies.get(stage)
        if queue is None:
            raise RuntimeError(f"no reply for {stage}")
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        reply = reply(prompt) if callable(reply) else reply
        return reply if isinstance(reply, str) else json.dumps(reply)

    def asked(self, stage):
        return [p for s, p in self.prompts if s == stage]


class FakePipeline:
    def __init__(self, pages):
        self.content, self.searches, self.fetched = pages, [], []

    async def warm_up(self):
        pass

    async def search(self, query, question, top_k=10):
        self.searches.append(query)
        return [SearchCandidate(url=u, title=u, snippet="", source="s", connector="c", generated_query=query)
                for u in self.content]

    async def fetch(self, candidates, telemetry=None, session_id=None):
        self.fetched += [c.url for c in candidates]
        return [FetchedPage(search_result_id="00000000-0000-0000-0000-000000000001", url=c.url, title=c.title,
                            content=self.content[c.url], content_hash="h", fetch_status="success")
                for c in candidates if self.content[c.url]]

    def score_pairs(self, pairs):
        return None


class FakeValidator:
    def __init__(self, reject=()):
        self.reject, self.last_llm_metrics = reject, []

    async def validate_claims_batch(self, items):
        return [{"support_score": 0.0 if c in self.reject else 0.9, "reason": "r",
                 "validation_status": "UNSUPPORTED" if c in self.reject else "SUPPORTED"} for c, _ in items]


PAGE = "Kaiming He and three colleagues introduced ResNet in December 2015. It won the ILSVRC competition that year."
CLAIM = "Kaiming He introduced ResNet in 2015."
FOUND = {"findings": [{"claim": CLAIM, "quote": PAGE.split(". ")[0] + "."}], "answers_task": True}


def _fact_llm(**changes):
    return FakeLLM(**{
        "agent_plan": {"kind": "fact", "tasks": ["Who introduced ResNet?"]},
        "agent_query": {"query": "ResNet authors"},
        "agent_step": {"missing": "", "action": "finish", "open": [], "query": ""},
        "agent_choose": {"open": [1]},
        "agent_read": FOUND,
        "agent_review": {"status": ["answered"], "new_tasks": []},
        "agent_needed": {"needed": [1, 2, 3, 4]},
        "agent_answer": {"why": "Stated in [1].", "answer": "Kaiming He", "confidence": 95, "missing": ""},
        **changes})


async def test_fact_question_gets_a_short_cited_answer():
    pipeline = FakePipeline({"https://a.com/": PAGE})
    result = await ResearchAgent(_fact_llm(), pipeline, FakeValidator()).run("Who introduced ResNet?")
    assert (result.short_answer, result.confidence, result.stopped_reason) == ("Kaiming He", 95, "answered")
    assert "**Kaiming He**" in result.answer_markdown and "[1]" in result.answer_markdown
    assert [c["url"] for c in result.citations] == ["https://a.com/"]
    assert pipeline.searches == ["ResNet authors"]


async def test_unsure_answer_sends_the_agent_out_again():
    llm = _fact_llm(agent_answer=[
        {"why": "", "answer": "Kaiming He", "confidence": 40, "missing": "Which paper first described ResNet?"},
        {"why": "Both agree [1].", "answer": "Kaiming He", "confidence": 90, "missing": ""}])
    pipeline = FakePipeline({"https://a.com/": PAGE})
    result = await ResearchAgent(llm, pipeline, FakeValidator()).run("Who introduced ResNet?")
    assert result.rounds == 2 and result.confidence == 90
    assert [t.question for t in result.tasks] == ["Who introduced ResNet?", "Which paper first described ResNet?"]
    assert pipeline.fetched == ["https://a.com/"], "a page is only fetched once"


async def test_invented_quotes_and_unsupported_facts_are_dropped():
    invented = {"findings": [{"claim": "ResNet was made by Google.", "quote": "Google engineers built it in secret over many years."},
                             {"claim": "ResNet won ILSVRC 2015.", "quote": "It won the ILSVRC competition that year."},
                             *FOUND["findings"]], "answers_task": True}
    agent = ResearchAgent(_fact_llm(agent_read=invented), FakePipeline({"https://a.com/": PAGE}), FakeValidator(reject=[CLAIM]))
    result = await agent.run("Who introduced ResNet?")
    assert [f.claim_text for f in result.findings] == ["ResNet won ILSVRC 2015."]


async def test_no_facts_means_no_answer_and_missing_coverage():
    llm = _fact_llm(agent_read={"findings": [], "answers_task": False})
    agent = ResearchAgent(llm, FakePipeline({}), FakeValidator())
    result = await agent.run("Who introduced ResNet?", max_rounds=1)
    assert result.short_answer == "" and result.coverage == 0.0
    # The review claimed "answered" without a single fact
    assert result.tasks[0].status == "missing"


async def test_repeated_search_opens_another_result_instead():
    llm = _fact_llm(agent_read={"findings": [], "answers_task": False},
                    agent_step={"missing": "all", "action": "search", "open": [], "query": "ResNet authors"})
    pipeline = FakePipeline({f"https://{n}.com/": PAGE for n in "abcdefgh"})
    await ResearchAgent(llm, pipeline, FakeValidator()).run("Who introduced ResNet?", max_rounds=1)
    assert pipeline.searches == ["ResNet authors"]
    assert len(pipeline.fetched) == len(set(pipeline.fetched)) > 1


async def test_a_broken_model_still_gives_what_was_found():
    llm = _fact_llm(agent_review="not json", agent_choose="not json", agent_query="not json", agent_step="not json")
    result = await ResearchAgent(llm, FakePipeline({"https://a.com/": PAGE}), FakeValidator()).run("Who introduced ResNet?")
    assert result.short_answer == "Kaiming He"


async def test_time_limit_stops_new_searches(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_TIME_LIMIT_MINUTES", 0)
    pipeline = FakePipeline({"https://a.com/": PAGE})
    result = await ResearchAgent(_fact_llm(), pipeline, FakeValidator()).run("Who introduced ResNet?")
    assert result.stopped_reason == "time_limit" and not pipeline.searches


async def test_unfinished_task_is_tried_again_without_repeating_itself():
    second = {"findings": [*FOUND["findings"], {"claim": "ResNet won ILSVRC 2015.", "quote": "It won the ILSVRC competition that year."}],
              "answers_task": True}
    llm = _fact_llm(agent_plan={"kind": "report", "tasks": ["Who introduced ResNet?"]},
                    agent_query=[{"query": "ResNet authors"}, {"query": "ILSVRC 2015 winner"}],
                    agent_read=[FOUND, FOUND, second],
                    agent_review=[{"status": ["partial"], "new_tasks": []}, {"status": ["partial"], "new_tasks": []}])

    class Writer:
        async def synthesize(self, **_):
            return {"answer_markdown": "", "citations": []}

    pipeline = FakePipeline({f"https://{n}.com/": PAGE for n in "abcdef"})
    result = await ResearchAgent(llm, pipeline, FakeValidator(), Writer()).run("Explain ResNet")
    assert [s for s in pipeline.searches if s != "Explain ResNet"] == ["ResNet authors", "ILSVRC 2015 winner"]
    assert "ResNet authors" in llm.asked("agent_query")[1]
    assert len(pipeline.fetched) == len(set(pipeline.fetched))
    assert [f.claim_text for f in result.findings] == [CLAIM, "ResNet won ILSVRC 2015."]
    assert (result.rounds, result.stopped_reason) == (2, "no_new_tasks"), "two attempts, then the gap is accepted"


async def test_tasks_beyond_the_question_are_dropped():
    llm = _fact_llm(agent_needed={"needed": [2]})
    agent = ResearchAgent(llm, FakePipeline({}), FakeValidator())
    agent.question = "Who introduced ResNet?"
    assert await agent._needed(["What will replace ResNet?", "Which paper introduced ResNet?"]) == ["Which paper introduced ResNet?"]
    broken = ResearchAgent(_fact_llm(agent_needed="no"), FakePipeline({}), FakeValidator())
    assert await broken._needed(["a b"]) == ["a b"]


async def test_a_stuck_search_does_not_hold_up_the_task(monkeypatch):
    import asyncio

    monkeypatch.setattr(settings, "AGENT_SEARCH_TIMEOUT_SECONDS", 0.05)
    pipeline = FakePipeline({"https://a.com/": PAGE})

    async def stuck(query, question, top_k=10):
        await asyncio.sleep(30)

    pipeline.search = stuck
    result = await asyncio.wait_for(
        ResearchAgent(_fact_llm(), pipeline, FakeValidator()).run("Who introduced ResNet?", max_rounds=1), 5)
    assert result.short_answer == ""


async def test_report_question_uses_the_report_writer_and_fills_gaps():
    class Writer:
        async def synthesize(self, question, sub_questions, pages, validated_claims, sub_question_status):
            self.got = (sub_questions, len(pages), [s["status"] for s in sub_question_status])
            return {"answer_markdown": "Report [1]", "citations": [{"number": 1}], "sources_considered": 1}

    llm = _fact_llm(agent_plan={"kind": "report", "tasks": ["Who introduced ResNet?", "who introduced resnet"]},
                    agent_review=[{"status": ["partial"], "new_tasks": ["How does a residual block work?", "Who introduced ResNet?"]},
                                  {"status": ["answered", "answered"], "new_tasks": []}])
    writer = Writer()
    result = await ResearchAgent(llm, FakePipeline({"https://a.com/": PAGE}), FakeValidator(), writer).run("Explain ResNet")
    assert writer.got == (["Who introduced ResNet?", "How does a residual block work?"], 1, ["answered", "answered"])
    assert (result.rounds, result.coverage, result.stopped_reason) == (2, 1.0, "answered")


async def test_session_is_saved_and_readable_through_the_api(client, db_session):
    from app.repositories.session import SessionRepository

    session = await SessionRepository(db_session).create_session(question="Who introduced ResNet?")
    await run_agent_session(db_session, session.question, session.id, FakePipeline({"https://a.com/": PAGE}),
                            llm_service=_fact_llm(), validator=FakeValidator())
    answer = (await client.get(f"/api/v1/research/{session.id}/answer")).json()
    assert answer["answer_markdown"].startswith("**Kaiming He**") and len(answer["citations"]) == 1
    sources = (await client.get(f"/api/v1/research/{session.id}/sources")).json()
    assert "https://a.com/" in json.dumps(sources) and CLAIM in json.dumps(sources)
    assert (await SessionRepository(db_session).get_session(session.id)).status == "completed"


def test_thinking_setting_reaches_openai_servers(monkeypatch):
    payload = {"prompt": "p", "options": {"num_predict": 100}}
    assert "chat_template_kwargs" not in to_openai_request(payload)
    monkeypatch.setattr(settings, "LLM_THINKING", True)
    request = to_openai_request(payload)
    assert request["chat_template_kwargs"] == {"enable_thinking": True}
    assert request["max_tokens"] == 100 + settings.LLM_THINKING_TOKENS


# --- Public benchmarks ---

def _encrypt(text, password):
    key = hashlib.sha256(password.encode()).digest()
    return base64.b64encode(bytes(b ^ key[i % len(key)] for i, b in enumerate(text.encode()))).decode()


def test_question_sets_load_and_sample_the_same_way(tmp_path, monkeypatch):
    monkeypatch.setattr(public, "DATA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        public.load_questions("simpleqa")
    (tmp_path / "simpleqa.csv").write_text("problem,answer\n" + "".join(f"q{i},a{i}\n" for i in range(50)), encoding="utf-8")
    (tmp_path / "browsecomp.csv").write_text(
        f"problem,answer,canary\n{_encrypt('Which é?', 'pw')},{_encrypt('This', 'pw')},pw\n", encoding="utf-8")
    assert public.load_questions("simpleqa", 5, 1) == public.load_questions("simpleqa", 5, 1) != public.load_questions("simpleqa", 5, 2)
    assert [(q.question, q.answer) for q in public.load_questions("browsecomp")] == [("Which é?", "This")]


async def test_grading():
    item = public.Question("1", "Who?", "Kaiming He")
    llm = FakeLLM(grading={"answer_given": "x", "verdict": "incorrect"})
    assert await public.grade(llm, item, "kaiming he.") == "correct" and not llm.prompts
    assert await public.grade(llm, item, "") == "not_attempted"
    assert await public.grade(llm, item, "Yann LeCun") == "incorrect"


async def test_benchmark_resumes_and_retries_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(public, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(public, "load_questions", lambda *a: [public.Question(str(i), f"q{i}", "yes") for i in range(3)])
    asked = []

    async def answer(self, question):
        asked.append(question)
        if question == "q1" and asked.count("q1") == 1:
            raise RuntimeError("search down")
        return "yes", {}

    monkeypatch.setattr(public.Systems, "answer", answer)
    first = await public.run("simpleqa", "agent", 3, 0, None, "g")
    assert (first["correct"], first["errors"]) == (2, 1)
    second = await public.run("simpleqa", "agent", 3, 0, None, "g")
    assert (second["correct"], second["errors"], asked) == (3, 0, ["q0", "q1", "q2", "q1"])


def test_margin_is_wide_for_small_samples():
    low, high = public.margin(10, 20)
    assert low < 0.31 and high > 0.69
