"""Shared helpers for building Ollama /api/generate payloads."""
from typing import Any, Dict, Optional, Union

from app.core.config import settings


def ollama_format(schema: Optional[Dict[str, Any]]) -> Union[Dict[str, Any], str]:
    """
    Return the value for the payload's "format" key.

    With structured output enabled, Ollama constrains decoding to the JSON schema,
    which guarantees required keys and enum values. Plain "json" mode only guarantees
    syntactically valid JSON, so keep it as a fallback for Ollama builds older than 0.5.
    """
    if schema is not None and settings.OLLAMA_STRUCTURED_OUTPUT:
        return schema
    return "json"


def ollama_options(max_tokens: Optional[int] = None) -> Dict[str, Any]:
    """
    Generation options sent with every request. Ollama's default context window is small
    and silently truncates longer prompts, so it is set explicitly.

    max_tokens caps the output. Schema-constrained generation can otherwise keep appending
    list items or repeating text until the request times out.
    """
    options = {
        "num_ctx": settings.OLLAMA_NUM_CTX,
        "temperature": settings.OLLAMA_TEMPERATURE,
    }
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    # Every request must send identical options, or Ollama reloads the model between calls
    if settings.OLLAMA_NUM_GPU is not None:
        options["num_gpu"] = settings.OLLAMA_NUM_GPU
    return options


async def post_generate(client, url: str, payload: Dict[str, Any], timeout, attempt: int = 0):
    """
    POST to Ollama's /api/generate with a hard wall-clock deadline.

    A schema-constrained generation can occasionally stall inside Ollama (seen live: 0.01
    tokens/s for two hours on one request) without the HTTP read timeout ever firing, which
    blocks the whole research run. Each try is bounded with asyncio.wait_for; a stalled try is
    abandoned and retried once at a slightly higher temperature, because with deterministic
    decoding an identical retry would follow the same path into the stall. `attempt` is the
    caller's own retry count, so its retries are varied too.
    """
    import asyncio
    import logging

    import httpx

    _warn_if_prompt_overflows(payload)
    if settings.LLM_BACKEND == "ollama":
        # Thinking models (qwen3, deepseek-r1...) otherwise write everything to a separate "thinking"
        # field and return an empty "response". Models without thinking accept the flag too.
        payload = {"think": False, **payload}
    seconds = getattr(timeout, "read", None) or (timeout if isinstance(timeout, (int, float)) else 180.0)
    deadline = float(seconds) + 15.0
    for inner in range(2):
        variation = attempt * 2 + inner
        body = payload
        if variation:
            options = {**payload.get("options", {}), "temperature": min(0.2 * variation, 0.8)}
            body = {**payload, "options": options}
        try:
            if settings.LLM_BACKEND == "openai":
                request = _post_openai(client, body, timeout)
            else:
                request = client.post(url, json=body, timeout=timeout)
            return await asyncio.wait_for(request, timeout=deadline)
        except asyncio.TimeoutError:
            logging.getLogger(__name__).warning(
                f"Ollama gave no response within {deadline:.0f}s (try {variation + 1}); retrying with varied sampling"
            )
    raise httpx.ReadTimeout(f"Ollama gave no response within {deadline:.0f}s")



def to_openai_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Translate an Ollama /api/generate payload into an OpenAI chat-completions request.
    The JSON schema becomes response_format, which vLLM and SGLang enforce with guided decoding.
    """
    options = payload.get("options") or {}
    request: Dict[str, Any] = {
        "model": payload.get("model") or settings.LLM_MODEL,
        "messages": [{"role": "user", "content": payload.get("prompt", "")}],
        "temperature": options.get("temperature", settings.OLLAMA_TEMPERATURE),
        "stream": False,
    }
    if "num_predict" in options:
        request["max_tokens"] = options["num_predict"]
        if settings.LLM_THINKING:
            request["max_tokens"] += settings.LLM_THINKING_TOKENS
    if settings.LLM_THINKING is not None:
        request["chat_template_kwargs"] = {"enable_thinking": settings.LLM_THINKING}
    fmt = payload.get("format")
    if isinstance(fmt, dict):
        request["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": fmt}}
    elif fmt == "json":
        request["response_format"] = {"type": "json_object"}
    return request


async def _post_openai(client, payload: Dict[str, Any], timeout):
    """
    Send an Ollama-style payload to an OpenAI-compatible server and return an httpx.Response
    shaped like Ollama's reply ({"response", "prompt_eval_count", "eval_count", ...}), so callers
    need no backend-specific code.
    """
    import time

    import httpx

    headers = {"Authorization": f"Bearer {settings.OPENAI_API_KEY}"} if settings.OPENAI_API_KEY else {}
    started = time.perf_counter_ns()
    response = await client.post(
        f"{settings.OPENAI_BASE_URL.rstrip('/')}/chat/completions",
        json=to_openai_request(payload),
        headers=headers,
        timeout=timeout,
    )
    if response.status_code >= 400:
        return response  # the caller's raise_for_status reports it
    data = response.json()
    elapsed = time.perf_counter_ns() - started
    usage = data.get("usage") or {}
    choices = data.get("choices") or [{}]
    content = ((choices[0].get("message") or {}).get("content")) or ""
    return httpx.Response(
        200,
        json={
            "model": data.get("model"),
            "response": content,
            "done": True,
            "prompt_eval_count": usage.get("prompt_tokens", 0),
            "eval_count": usage.get("completion_tokens", 0),
            "total_duration": elapsed,
            "eval_duration": elapsed,
        },
        request=response.request,
    )



def _warn_if_prompt_overflows(payload: Dict[str, Any]) -> None:
    """
    Warn when a prompt probably exceeds the context window. Ollama then silently drops the start
    of the prompt (the instructions), which shows up only as strangely poor output. The estimate
    is rough (about 3.5 characters per token for English).
    """
    if settings.LLM_BACKEND != "ollama":
        return  # the server enforces its own limit and returns an error instead
    options = payload.get("options") or {}
    budget = options.get("num_ctx", settings.OLLAMA_NUM_CTX) - options.get("num_predict", 0)
    estimated = len(payload.get("prompt", "")) / 3.5
    if estimated > budget:
        import logging

        logging.getLogger(__name__).warning(
            f"Prompt of ~{estimated:.0f} tokens may exceed the {budget}-token context budget; "
            "its beginning would be truncated. Raise OLLAMA_NUM_CTX or lower the prompt budgets."
        )
