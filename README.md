# ResearchOS

ResearchOS is a local-first research agent. Give it a question and it plans sub-questions, searches the web and academic indexes, reads the pages, extracts and verifies claims, keeps searching until the sub-questions are answered, and writes a cited answer. Every step is stored and inspectable: the queries it ran, the pages it read, each claim with its evidence, and why it stopped.

Everything runs on your machine: the model through Ollama, web search through a self-hosted SearXNG, and storage in SQLite. The arXiv and Semantic Scholar connectors call those public APIs and can be turned off.

---

## How a research run works

```
question
  └─ plan: entities, intents, 3-6 sub-questions, 6-10 search queries
     └─ round (repeats up to MAX_RESEARCH_ROUNDS)
        ├─ search      SearXNG + arXiv + Semantic Scholar, in parallel
        ├─ rank        dedupe (including the same paper under several URLs), skip video/social
        │              sites and URLs already tried, score relevance, agreement between
        │              engines, credibility, freshness and citations, then rerank against the
        │              question with a cross-encoder; a work the question names ranks first
        ├─ fetch       top PAGES_PER_ROUND pages (Playwright + Trafilatura; PDFs and arXiv
        │              papers as full text via pypdf);
        │              failed fetches are replaced by the next-best result,
        │              paper pages that block scraping fall back to their abstract
        ├─ claims      extract claims from the most relevant parts of each page, check the quoted
        │              evidence really is in the page, drop near-duplicates, verify in batches
        ├─ understand  page summaries -> knowledge graph
        ├─ grade       mark each sub-question answered / partial / unanswered
        └─ stop?       after MIN_RESEARCH_ROUNDS, when coverage >= CONFIDENCE_THRESHOLD, or when
                       no new queries or sources turn up; otherwise search the open
                       sub-questions and planned follow-ups in another round
  └─ answer: extend the outline with important aspects the findings revealed, write one cited
             section per sub-question from the most relevant passages of every page read,
             list key verified findings (citing every site that corroborates each), add an
             overview, check every sentence is cited, and grade the written answer for gaps
```

The answer is written like a report:

- **Outline from the evidence.** The sub-questions were planned before any research; before writing, the model may add up to two important aspects the verified findings cover but the plan missed.
- **Sections.** For each sub-question the most relevant, mutually different passages are pulled from every page read (BM25, cross-encoder, maximal marginal relevance) and a focused section is written from them. Sentences that repeat earlier sections are removed.
- **Key findings.** Verified claims the sections did not already state, chosen by the model from a shortlist by index (it cannot rewrite them). When independent sites state the same fact, all of them are cited, so corroborated facts are visible at a glance.
- **Every sentence cited.** A sentence the model left without a citation is attributed to the source passage that contains it, or removed if no source supports it.
- **Gaps.** The written answer itself is graded against the sub-questions, and anything only partly or not answered is listed.

Every `[n]` points to a real source page; citations to sources that do not exist are removed and the rest renumbered. Decoding is deterministic (temperature 0), so the same sources give the same report.

Evidence is checked mechanically, not just by the model: each claim's quoted evidence must actually appear in the page. Small models often paraphrase a "verbatim" quote and change details in the process (a row label, a number), so a near-miss quote is replaced with the real sentence before the claim is verified against it, and a quote with no match in the page is discarded.

---

## Setup

### 1. Python environment

Python 3.12+:

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
playwright install chromium
```

### 2. A local model in Ollama

Install [Ollama](https://ollama.com) and pull an instruction-tuned model that is good at following JSON schemas. The model named in `LLM_MODEL` must be pulled, or every run fails at the first step.

```bash
ollama pull qwen3.5:4b-q4_K_M
```

Larger or newer models give noticeably better answers if your hardware allows. To run several LLM calls at once, set `OLLAMA_NUM_PARALLEL` on the Ollama server and raise `LLM_CONCURRENCY` to match.

**Speed check.** Run `ollama ps` during research. If the PROCESSOR column shows part of the model on the CPU (for example `32%/68% CPU/GPU`), Ollama's memory estimate is being conservative. Setting `OLLAMA_NUM_GPU=99` puts the whole model on the GPU; on an RTX 3050 6 GB with `llama3.1:8b` that raised generation from about 10 to 30 tokens per second. If requests then fail with out-of-memory errors, remove the setting.

### 3. SearXNG

A ready-made configuration is included. With Docker running:

```bash
docker compose up -d
```

This starts SearXNG on `http://localhost:8080` (bound to localhost only) using `searxng/settings.yml`, which turns on JSON output and enables a broad set of engines: Google, Bing, Yahoo, Qwant, Mojeek and Wikipedia for the web, and OpenAlex, Crossref, PubMed, Semantic Scholar, Google Scholar and arXiv for research papers. Individual engines regularly rate-limit or show CAPTCHAs; SearXNG suspends those for a while and the others keep answering, which is why so many are enabled.

### 4. Configure `.env`

Create `.env` in the project root (it is git-ignored). Everything has a default; set at least the model:

```env
LLM_MODEL="qwen3.5:4b-q4_K_M"
OLLAMA_API_URL="http://localhost:11434"
SEARXNG_URL="http://localhost:8080"
```

| Setting | Default | What it does |
|---|---|---|
| `RESEARCH_PROFILE` | `laptop` | Hardware profile supplying the defaults below (`laptop` or `h100`) |
| `LLM_BACKEND` | `ollama` | `ollama`, or `openai` for any OpenAI-compatible server such as vLLM (see Large GPUs below) |
| `LLM_MODEL` | `llama3` | Model used for every step |
| `OLLAMA_NUM_CTX` | `8192` | Context window requested from Ollama. Its default is much smaller and silently truncates long prompts |
| `OLLAMA_TEMPERATURE` | `0.0` | Sampling temperature; 0 makes runs reproducible |
| `OLLAMA_NUM_GPU` | unset | Model layers on the GPU; `99` forces the whole model onto the GPU (see the speed check above) |
| `OLLAMA_STRUCTURED_OUTPUT` | `true` | Constrain model output to each step's JSON schema (needs Ollama 0.5+) |
| `LLM_CONCURRENCY` | `2` | LLM requests in flight at once |
| `PAGES_PER_ROUND` | `20` | Pages fetched per round. Fetching is cheap; every page feeds the answer |
| `MAX_CONCURRENT_FETCHES` | `5` | Browser tabs open at once |
| `MAX_CLAIM_EXTRACTION_PAGES` | `6` | Most relevant pages per round that get LLM claim extraction and summaries |
| `CLAIM_CHUNKS_PER_PAGE` | `2` | Most relevant chunks of each of those pages sent for claim extraction |
| `MIN_RESEARCH_ROUNDS` | `2` | Rounds that always run before coverage can stop the research |
| `MAX_RESEARCH_ROUNDS` | `3` | Upper bound on search rounds |
| `CONFIDENCE_THRESHOLD` | `0.8` | Stop when this share of sub-questions is answered (partial counts as half) |
| `SEARXNG_CATEGORIES` | `general,science` | SearXNG categories searched for every query (web engines and research-paper indexes) |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-12-v2` | Cross-encoder for reranking (downloaded on first use); empty disables it |
| `ENABLE_ARXIV` / `ENABLE_SEMANTIC_SCHOLAR` | `false` | Direct API connectors. SearXNG's science category already covers both, faster and without their rate limits |
| `SEMANTIC_SCHOLAR_API_KEY` | empty | Optional free API key; without one, Semantic Scholar's shared rate limit often blocks requests |
| `ANSWER_MAX_PASSAGES` | `12` | Source passages given to the model when writing the answer |

### 5. Large GPUs (H100 / A100 80 GB)

All research budgets come from a hardware profile. The defaults are the `laptop` profile (an 8B model on a 6 GB GPU). On an 80 GB GPU, set:

```env
RESEARCH_PROFILE=h100
```

That switches the defaults to a 72B model, 16k context, 8 LLM requests in flight, 40 pages per round, claims extracted from 20 pages × 4 chunks, 3 to 5 rounds, a larger multilingual reranker (`BAAI/bge-reranker-v2-m3`) and bigger answer sections. Anything you set explicitly in `.env` still wins over the profile, so you can, for example, keep the profile but choose another model with `LLM_MODEL`. Remove `OLLAMA_NUM_GPU` from `.env`; it is only needed on small GPUs.

**Reranker on the GPU.** The default PyTorch wheel is CPU-only. Install the CUDA build that matches your driver, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

The reranker then runs on the GPU automatically (`RERANKER_DEVICE` can force `cuda` or `cpu`).

**Serving the model: Ollama or vLLM.**

- *Ollama* works unchanged. Pull the model and let it serve several requests at once. Ollama reserves a full context per parallel request, so use the 8-bit cache to fit eight 16k contexts next to a 72B model (about 68 GB in total):

  ```bash
  ollama pull qwen2.5:72b
  ```

  Set these environment variables for the Ollama server, then restart it: `OLLAMA_NUM_PARALLEL=8`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`.

- *vLLM* (recommended for throughput) batches concurrent requests far more efficiently, and the research loop issues many at once (claim extraction, validation, page summaries). ResearchOS talks to any OpenAI-compatible server and passes each step's JSON schema as `response_format`, which vLLM enforces with structured decoding:

  ```bash
  vllm serve Qwen/Qwen2.5-72B-Instruct-AWQ --max-model-len 32768 --gpu-memory-utilization 0.85 --port 8001
  ```

  ```env
  LLM_BACKEND=openai
  OPENAI_BASE_URL=http://localhost:8001/v1
  LLM_MODEL=Qwen/Qwen2.5-72B-Instruct-AWQ
  ```

  With this backend the server owns the context length (`--max-model-len`); `OLLAMA_NUM_CTX` and the other `OLLAMA_*` options do not apply. Leave some GPU memory for the reranker (`--gpu-memory-utilization 0.85` leaves about 12 GB).

---

## Running

Start the API (pick another port if 8000 is taken):

```bash
uvicorn app.main:app --reload --port 8000
```

Start the web UI:

```bash
cd frontend
npm install
npm run dev
```

Set `NEXT_PUBLIC_API_URL` in `frontend/.env.local` if the API is not on `http://localhost:8000`. The session page opens on live progress and switches to the **Answer** tab when the answer is ready.

### Research agent

The **Agent** mode on the home page (or `"engine": "agent"` in the API request) replaces the fixed rounds with an agent that decides what to do next:

1. A planner splits the question into tasks.
2. Researchers work on the tasks in parallel. Each one searches, chooses which results to open, notes facts with word-for-word quotes, and searches again if its task is not answered.
3. A review updates which tasks are answered and adds new ones for the gaps, using names and details found so far. This is how questions that need several steps get answered.
4. Every fact is checked against its quote, and the quote must be on the page.
5. A question with one short answer gets that answer, its evidence and a confidence level. If confidence is low, the researchers go out again. Other questions get a cited report.

The `AGENT_*` settings in `app/core/config.py` control how much it searches. For reasoning models on vLLM or SGLang, `LLM_THINKING` turns their thinking on or off.

### Find every mention

`/mentions` in the web UI (linked from the home page) lists the websites that mention a name or phrase. It is separate from research. It looks in three places, side by side:

1. **Search engines**, through SearXNG: many variations of the search (topics, languages, site types, and words often seen next to the term), several result pages deep.
2. **Open data sources** with public APIs: Hacker News, Stack Exchange, GitHub, OpenAlex and GDELT news.
3. **Links on pages already confirmed**, up to 4 hops away. This part needs no search engine, so it carries on when the engines block us.

It opens up to 3 pages per site to check that the term is there. At the end, the local model reads one passage per site and hides sites that use the name for something else; they stay one click away, and you can turn this off. Results show the matching passage and can be downloaded as CSV.

- **Confirmed** means a page was opened and contains the term. **Not opened** means the page could not be read, needs JavaScript, or was past the 3-page limit, but the search preview or a link to the page shows the term.
- It stops when new searches stop finding new sites, or at the limit for the chosen depth: 40, 250 or 1,000 result pages, and 300, 3,000 or 15,000 followed links.
- It cannot list every website. Engines cap their results, much of the web is not indexed, and engines block clients that search a lot; the page says which ones had problems. If it ends because engines stopped returning results, the list is probably missing sites.
- `MENTION_EXTRA_ENGINES` lists extra SearXNG engines used only here. Your search term is sent to each of them, including Yandex and Naver; remove any you do not want.

API docs are at `/docs` while the server runs. The main endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/research/run-iterative/start` | Start a research run in the background. Body: `{"question": "..."}` |
| `GET /api/v1/research/{session_id}/answer` | The cited answer, sub-question coverage and source passages (404 until ready) |
| `GET /api/v1/research/{session_id}/live` | Live status for a running session |
| `GET /api/v1/research/{session_id}/sources` | Pages read, with summaries and key claims |
| `GET /api/v1/research/{session_id}/knowledge` | Knowledge graph |
| `GET /api/v1/research/{session_id}/timeline` | Every pipeline event |
| `POST /api/v1/research/run-iterative` | Run synchronously and return the result (for scripts) |
| `POST /api/v1/mentions` | Start a mention search. Body: `{"term": "...", "aliases": [], "depth": "deep"}` |
| `GET /api/v1/mentions/{id}` | Progress and the sites found so far |
| `POST /api/v1/mentions/{id}/stop` | Stop a mention search and keep its results |
| `GET /api/v1/mentions/{id}/export.csv` | Every page found, as CSV |

When the server starts, it marks sessions that were still running when it last stopped as failed.

---

## Tests and benchmarks

```bash
python -m pytest
```

The test suite mocks Ollama, search and the browser, so it needs neither running.

To iterate on answer quality without re-running research, replay the answer stage on stored sessions (about a minute each instead of 20+) and score the result:

```bash
python -m scripts.resynthesize
```

The benchmark runs the real pipeline (Ollama and SearXNG must be up) on questions with known answers and scores what comes out:

```bash
python -m benchmarks.run --dataset benchmarks/datasets/core
```

| Metric | Meaning |
|---|---|
| `run_health` | The run completed and produced an answer |
| `answer_fact_recall` | Importance-weighted share of the expected findings that the answer states |
| `citation_coverage` | Share of the answer's factual sentences that cite a source |
| `finding_recall` | Share of required findings found among verified claims |
| `process_retention` | Verified claims per page read (3 per page counts as full) |
| `query_diversity` | How different the generated queries are from each other |
| `result_diversity` | Distinct domains among the pages read |
| `connector_performance` | Share of search connectors that returned results |

To compare the two research engines, add `--engine agent` or `--engine pipeline`.

`benchmarks/public.py` scores the system on public question sets, SimpleQA (short facts) and BrowseComp (facts that are very hard to find), so results can be set against published ones:

```bash
python -m benchmarks.public --download
python -m benchmarks.public simpleqa --limit 20 --system agent
```

`--system model` answers without searching, which shows how much the research adds. The language model grades the answers, so use a strong `--grader` and the full set (`--limit 0`) before comparing with published numbers.

Matching is lexical, so scores are reproducible. Use them to compare configurations and models against each other, not as absolute grades. Each run writes a report under `benchmarks/results/`, and a suite summary with mean scores is written next to them.

---

## Project layout

```
app/
├── api/v1/endpoints/       REST endpoints (iterative_research.py runs the research loop)
├── core/                   settings (config.py) and database setup (db.py)
├── models/                 SQLModel tables and DTOs
├── repositories/           database access
└── services/
    ├── research_factory.py       builds the full pipeline; shared by the API and benchmarks
    ├── iterative_coordinator.py  the research loop
    ├── llm.py                    planning and generic generation (Ollama)
    ├── retrieval_pipeline.py     search, ranking, reranking and fetching
    ├── research_agent.py         the agent: plan, search, check, review, answer
    ├── agent_runner.py           saves an agent run and reports its progress
    ├── mention_finder.py         finds the sites that mention a term
    ├── mention_sources.py        open data sources it asks directly
    ├── mention_meaning.py        spots sites that mean something else by the name
    ├── connectors/               SearXNG, arXiv, Semantic Scholar
    ├── scraper.py                Playwright + Trafilatura, PDFs via pypdf
    ├── claim_extractor.py        claims with verbatim evidence
    ├── validator.py              checks each claim against its evidence
    ├── page_understanding.py     page summaries
    ├── knowledge_builder.py      knowledge graph
    ├── gap_discovery.py          sub-question grading and gaps
    ├── research_planner.py       follow-up queries
    └── answer_synthesizer.py     passage selection and the cited answer
benchmarks/                 benchmark runner, evaluators and datasets
frontend/                   Next.js UI
tests/                      pytest suite
```

`app/pipeline/` (document IR) and `app/services/{observation,claim,finding,insight,report}_pipeline/` are an experimental structured-extraction pipeline that the research loop does not use yet.
