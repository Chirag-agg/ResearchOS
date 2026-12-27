# Configuration

[Back to the README](../README.md)

Settings go in a file named `.env` in the project folder, which git ignores. Restart the API after a change. Every setting has a default, but set `LLM_MODEL` to a model you have downloaded:

```env
LLM_MODEL="qwen3.5:4b-q4_K_M"
```

The defaults below suit a laptop with a 6 GB graphics card. [`app/core/config.py`](../app/core/config.py) has the full list.

- [Model](#model)
- [Speed](#speed)
- [Search](#search)
- [Research rounds](#research-rounds)
- [Agent](#agent)
- [Large GPUs](#large-gpus)
- [A website of recorded runs](#a-website-of-recorded-runs)

## Model

| Setting | Default | What it does |
|---|---|---|
| `LLM_MODEL` | `llama3` | Model used for every step |
| `LLM_BACKEND` | `ollama` | `ollama`, or `openai` for any OpenAI-compatible server such as vLLM or SGLang |
| `OLLAMA_API_URL` | `http://localhost:11434` | Where Ollama runs |
| `OLLAMA_NUM_CTX` | `8192` | Context window. Ollama's own default can be too small and cuts long prompts without warning |
| `OLLAMA_TEMPERATURE` | `0.0` | 0 keeps runs as repeatable as possible |
| `OLLAMA_STRUCTURED_OUTPUT` | `true` | Holds the model to each step's JSON format (Ollama 0.5+) |
| `PLANNER_LLM_MODEL` | unset | Another model for planning and finding gaps in research rounds. On a small GPU, switching between two models costs time |
| `SYNTHESIS_LLM_MODEL` | unset | Another model for writing the report, in every mode |
| `OPENAI_BASE_URL` | `http://localhost:8000/v1` | Server address when `LLM_BACKEND=openai` |
| `OPENAI_API_KEY` | empty | Key for that server, if it needs one |
| `LLM_THINKING` | unset | For reasoning models on an OpenAI-compatible server: `true` or `false` turns thinking on or off |

A larger or newer model that is good at following JSON formats gives better answers, if your hardware can run it.

## Speed

| Setting | Default | What it does |
|---|---|---|
| `OLLAMA_NUM_GPU` | unset | Model layers on the GPU; `99` puts the whole model there |
| `LLM_CONCURRENCY` | `2` | Model requests at once. Raise it together with `OLLAMA_NUM_PARALLEL` on the Ollama server |
| `MAX_CONCURRENT_FETCHES` | `5` | Pages opened at once |

Run `ollama ps` during a run. If the PROCESSOR column shows part of the model on the CPU, such as `32%/68% CPU/GPU`, set `OLLAMA_NUM_GPU=99`. On an RTX 3050 with `llama3.1:8b` that raised speed from about 10 to 30 tokens per second. If requests then fail with out-of-memory errors, remove it.

## Search

| Setting | Default | What it does |
|---|---|---|
| `SEARXNG_URL` | `http://localhost:8080` | Where SearXNG runs |
| `SEARXNG_CATEGORIES` | `general,science` | Web engines and research-paper indexes |
| `MENTION_EXTRA_ENGINES` | `mwmbl,yandex,boardreader,fynd,brave,wiby,naver` | Extra engines used only by the mention finder. Each one receives your search term |
| `ENABLE_ARXIV` | `false` | Ask arXiv's own API as well. SearXNG already covers it, with fewer limits |
| `ENABLE_SEMANTIC_SCHOLAR` | `false` | The same for Semantic Scholar |
| `SEMANTIC_SCHOLAR_API_KEY` | empty | Optional key; without one, requests are often refused |
| `ENABLE_GITHUB` | `false` | Also search GitHub repositories. Useful for software questions. Search terms are sent to GitHub |
| `GITHUB_TOKEN` | empty | Optional; raises GitHub's limit of 10 searches a minute |
| `ENABLE_HUGGINGFACE` | `false` | Also search models on Hugging Face. Useful for AI questions. Search terms are sent to Hugging Face |
| `HUGGINGFACE_TOKEN` | empty | Optional |
| `DOMAIN_COOLDOWN_HOURS` | `24.0` | How long to skip a site after it refuses two visits; `0` never skips |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-12-v2` | Orders results by relevance. Downloaded on first use; empty turns it off |
| `RERANKER_DEVICE` | empty | `cuda` or `cpu`; empty picks the GPU when PyTorch supports it |

`docker compose up -d` starts SearXNG with the engines in [`searxng/settings.yml`](../searxng/settings.yml), reachable only from your computer. Many engines are enabled because each one refuses requests now and then, and the others keep answering.

How much each site is trusted when ranking is set in [`credibility.yaml`](../credibility.yaml).

## Research rounds

Used by Quick, Deep and Technical. The interface sets the number of rounds and the coverage goal itself, so `MAX_RESEARCH_ROUNDS` and `CONFIDENCE_THRESHOLD` apply only to API requests that leave them out.

| Setting | Default | What it does |
|---|---|---|
| `PAGES_PER_ROUND` | `20` | Pages read per round |
| `MAX_CLAIM_EXTRACTION_PAGES` | `6` | Most relevant pages per round that the model studies for facts |
| `CLAIM_CHUNKS_PER_PAGE` | `2` | Parts of each of those pages it studies |
| `MIN_RESEARCH_ROUNDS` | `2` | Rounds before it may stop early |
| `MAX_RESEARCH_ROUNDS` | `3` | Most rounds |
| `CONFIDENCE_THRESHOLD` | `0.8` | Stop when this share of sub-questions is answered (partly answered counts as half) |
| `ANSWER_MAX_PASSAGES` | `12` | Source passages given to the model when writing |

## Agent

| Setting | Default | What it does |
|---|---|---|
| `AGENT_PARALLEL_TASKS` | `2` | Tasks worked on at once |
| `AGENT_MAX_TASKS` | `12` | Most tasks in one run |
| `AGENT_ROUNDS` | `3` | Times it may review its work and go out again |
| `AGENT_STEPS_PER_TASK` | `4` | Decisions to search or open pages, per task |
| `AGENT_PAGES_PER_STEP` | `2` | Pages opened at each of those |
| `AGENT_SURVEY_PAGES` | `10` | For reports: pages found by searching the whole question |
| `AGENT_SKIMMED_PAGES` | `3` | For reports: extra pages fetched with each search |
| `AGENT_TIME_LIMIT_MINUTES` | `60` | After this it stops searching and writes the answer |

## Large GPUs

For a GPU with 80 GB of memory, such as an H100 or A100, one setting raises every budget: more pages, more rounds, longer context, a stronger reranker and more requests at once.

```env
RESEARCH_PROFILE=h100
LLM_MODEL="your-model"
```

> This profile has not been tested on that hardware yet, so expect to adjust it.

- Anything you set in `.env` wins over the profile.
- Choose the model yourself. The profile falls back to `qwen2.5:72b`, which is an older model.
- Remove `OLLAMA_NUM_GPU`; it is only for small GPUs.

**Reranker on the GPU.** Check whether your PyTorch can use the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If it prints `False`, install the CUDA build for your system from [pytorch.org](https://pytorch.org/get-started/locally/).

**With Ollama**, set these for the Ollama server and restart it: `OLLAMA_NUM_PARALLEL=8`, `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`. Ollama reserves a full context for every parallel request, and the 8-bit cache keeps that affordable.

**With vLLM**, which handles many requests at once better:

```bash
vllm serve your-model --max-model-len 32768 --gpu-memory-utilization 0.85 --port 8001
```

```env
RESEARCH_PROFILE=h100
LLM_BACKEND=openai
OPENAI_BASE_URL=http://localhost:8001/v1
LLM_MODEL=your-model
```

The server then sets the context length, and the `OLLAMA_*` settings do nothing. `0.85` leaves some GPU memory for the reranker.

## A website of recorded runs

The interface can be exported as plain files that show finished runs without a backend, for a portfolio or a demo. The runs are the JSON files in `frontend/public/demo/api/v1/`, one for each API reply.

```bash
cd frontend
NEXT_PUBLIC_RECORDED=true npx next build
```

In PowerShell, set it first with `$env:NEXT_PUBLIC_RECORDED="true"`, and clear it afterwards. The website is in `frontend/out/`. If it will not be at the root of its address, also set `NEXT_PUBLIC_BASE_PATH`, for example `/ResearchOS`.
