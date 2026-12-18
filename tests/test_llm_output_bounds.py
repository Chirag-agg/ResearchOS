"""
Guards against unbounded LLM output. Schema-constrained generation with an unbounded list
lets a small model append items until the request times out (seen live: page summaries
running for 3 minutes), so every request needs an output cap and every list a size limit.
"""
import ast
import pathlib

import pytest

SERVICES = pathlib.Path("app/services")
SERVICE_FILES = sorted(
    p for p in SERVICES.glob("*.py") if "ollama_options" in p.read_text(encoding="utf-8") and p.name != "ollama_utils.py"
)


@pytest.mark.parametrize("path", SERVICE_FILES, ids=lambda p: p.name)
def test_every_ollama_request_caps_its_output(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "ollama_options"
    ]
    assert calls, f"{path.name} imports ollama_options but never calls it"
    for call in calls:
        assert any(kw.arg == "max_tokens" for kw in call.keywords), (
            f"{path.name}:{call.lineno} calls ollama_options() without max_tokens"
        )


def _arrays_without_max_items(node, path=""):
    """Yield the path of every JSON-schema array literal lacking maxItems."""
    if isinstance(node, ast.Dict):
        keys = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
        type_node = keys.get("type")
        if isinstance(type_node, ast.Constant) and type_node.value == "array" and "maxItems" not in keys:
            yield path or "<root>"
        for key, value in keys.items():
            yield from _arrays_without_max_items(value, f"{path}.{key}")
    elif isinstance(node, (ast.List, ast.Tuple)):
        for item in node.elts:
            yield from _arrays_without_max_items(item, path)


@pytest.mark.parametrize("path", SERVICE_FILES, ids=lambda p: p.name)
def test_every_schema_list_has_a_size_limit(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    missing = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "schema" for t in node.targets):
            missing += list(_arrays_without_max_items(node.value))
    assert not missing, f"{path.name}: schema arrays without maxItems: {missing}"


# --- OpenAI-compatible backend (vLLM / SGLang) ---

def test_ollama_payload_translates_to_openai_chat_request():
    from app.services.ollama_utils import to_openai_request

    schema = {"type": "object", "properties": {"x": {"type": "array", "maxItems": 2, "items": {"type": "string"}}}}
    request = to_openai_request({
        "model": "qwen2.5:72b", "prompt": "Hello", "stream": False, "format": schema,
        "options": {"num_ctx": 32768, "temperature": 0.0, "num_predict": 300},
    })
    assert request["model"] == "qwen2.5:72b"
    assert request["messages"] == [{"role": "user", "content": "Hello"}]
    assert request["max_tokens"] == 300 and request["temperature"] == 0.0
    assert request["response_format"] == {"type": "json_schema", "json_schema": {"name": "output", "schema": schema}}
    assert to_openai_request({"prompt": "p", "format": "json"})["response_format"] == {"type": "json_object"}
    assert "response_format" not in to_openai_request({"prompt": "p"})


async def test_openai_reply_is_reshaped_like_ollama(monkeypatch):
    import httpx
    from app.core.config import settings
    from app.services import ollama_utils

    monkeypatch.setattr(settings, "LLM_BACKEND", "openai")
    monkeypatch.setattr(settings, "OPENAI_BASE_URL", "http://vllm:8000/v1")
    sent = {}

    class FakeClient:
        async def post(self, url, json=None, headers=None, timeout=None):
            sent["url"] = url
            return httpx.Response(200, request=httpx.Request("POST", url), json={
                "model": "m", "choices": [{"message": {"content": '{"x": ["a"]}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5},
            })

    response = await ollama_utils.post_generate(FakeClient(), "http://ollama/api/generate", {"prompt": "p"}, 30.0)
    data = response.json()
    assert sent["url"] == "http://vllm:8000/v1/chat/completions"
    assert data["response"] == '{"x": ["a"]}'
    assert (data["prompt_eval_count"], data["eval_count"]) == (12, 5)
    response.raise_for_status()


# --- Hardware profiles ---

def test_profile_supplies_defaults_but_explicit_settings_win(monkeypatch):
    from app.core.config import Settings

    for name in ("RESEARCH_PROFILE", "PAGES_PER_ROUND", "LLM_MODEL", "OLLAMA_NUM_CTX", "MIN_RESEARCH_ROUNDS"):
        monkeypatch.delenv(name, raising=False)

    laptop = Settings(_env_file=None)
    assert (laptop.OLLAMA_NUM_CTX, laptop.PAGES_PER_ROUND, laptop.LLM_CONCURRENCY) == (8192, 20, 2)

    monkeypatch.setenv("RESEARCH_PROFILE", "h100")
    h100 = Settings(_env_file=None)
    assert (h100.OLLAMA_NUM_CTX, h100.PAGES_PER_ROUND, h100.LLM_CONCURRENCY) == (16384, 40, 8)
    assert h100.RERANKER_MODEL == "BAAI/bge-reranker-v2-m3"
    assert h100.LLM_MODEL == "qwen2.5:72b"

    monkeypatch.setenv("PAGES_PER_ROUND", "25")
    monkeypatch.setenv("LLM_MODEL", "llama3.3:70b")
    custom = Settings(_env_file=None)
    assert (custom.PAGES_PER_ROUND, custom.LLM_MODEL, custom.OLLAMA_NUM_CTX) == (25, "llama3.3:70b", 16384)
