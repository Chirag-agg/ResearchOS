"""GitHub and Hugging Face match names, so a question has to be turned into words they can find."""
import time

import httpx
import pytest

from app.services.connectors.github import GitHubConnector
from app.services.connectors.huggingface import HuggingFaceConnector
from app.services.connectors.keywords import keywords

QUESTION = "What are the best open source vector databases in 2026?"


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(GitHubConnector, "min_interval", 0)
    monkeypatch.setattr(HuggingFaceConnector, "min_interval", 0)


def test_keywords_name_the_subject():
    assert keywords(QUESTION, 4) == ["vector", "databases"]
    assert keywords("Whisper large-v3 versus whisper turbo", 4) == ["Whisper", "large-v3", "turbo"]
    assert keywords("how does it work?", 4) == [] == keywords("", 4)


async def test_github_tries_fewer_words_and_keeps_details():
    asked = []

    def serve(request):
        asked.append(request.url.params["q"])
        found = [{"html_url": "https://github.com/a/b", "full_name": "a/b", "description": "Fast", "stargazers_count": 1200,
                  "license": {"spdx_id": "MIT"}, "pushed_at": "2026-01-02T00:00:00Z"}, {"full_name": "no url"}, "junk"]
        return httpx.Response(200, json={"items": found if len(asked) > 1 else []})

    results = await GitHubConnector(transport=httpx.MockTransport(serve)).search("vector databases recall benchmark numbers")
    assert asked == ["vector databases recall benchmark", "vector databases"]
    assert [(r.url, r.source_metadata["year"]) for r in results] == [("https://github.com/a/b", "2026")]
    assert "1,200 stars" in results[0].snippet and "MIT" in results[0].snippet


async def test_github_stops_asking_once_limited():
    calls = []

    def serve(request):
        calls.append(1)
        return httpx.Response(403, headers={"x-ratelimit-reset": str(int(time.time()) + 50)})

    connector = GitHubConnector(transport=httpx.MockTransport(serve))
    assert await connector.search("vector databases") == [] == await connector.search("graph databases")
    assert len(calls) == 1


async def test_hugging_face_uses_the_kind_of_model_when_named():
    asked = []

    def serve(request):
        asked.append(dict(request.url.params))
        return httpx.Response(200, json=[{"id": "org/voice", "pipeline_tag": "text-to-speech", "downloads": 5}])

    connector = HuggingFaceConnector(transport=httpx.MockTransport(serve))
    assert [r.url for r in await connector.search("best open source text-to-speech models")] == ["https://huggingface.co/org/voice"]
    await connector.search("Whisper large accuracy")
    assert asked[0]["pipeline_tag"] == "text-to-speech" and "search" not in asked[0]
    assert asked[1]["search"] == "Whisper large accuracy"


@pytest.mark.parametrize("connector", [GitHubConnector, HuggingFaceConnector])
async def test_a_broken_api_gives_no_results(connector):
    for reply in (httpx.Response(500), httpx.Response(200, text="<html>"), httpx.Response(200, json={"unexpected": 1})):
        assert await connector(transport=httpx.MockTransport(lambda request: reply)).search("vector databases") == []
