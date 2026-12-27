# ResearchOS

![Demo: a Deep research run on solid-state batteries, from the question to a cited report and a graph of how its sources connect](docs/images/demo.gif)

<sub>One real Deep run, sped up: 30 minutes, 59 pages read, 174 facts confirmed, 22 sources cited. The last scene is a separate mention search.</sub>

**Deep research that runs on your own computer and shows the sentence behind every claim.**

Ask a question. ResearchOS plans the research, searches the web in several rounds, reads dozens of pages, checks every fact against its source, looks for what is still missing and searches again. You get a long, cited report and a graph of how all its sources connect. Or give it a name, and it lists every website it can find that mentions it.

The language model, the search engine and the database all run on your machine. A 6 GB graphics card is enough, and there are no API keys to buy.

## What it does

### Researches in rounds

Each round searches, reads, notes facts and checks them. Then it grades what is still unanswered and plans the next searches. You can watch every page it opens, and pages that refuse the visit are replaced by the next best.

![A Deep run in its third round, with the pages opened, facts confirmed and a log of each step](docs/images/progress.png)

### Writes reports you can check

Select a citation to see the sentence it came from, highlighted in its source. Sentences that no source supports are removed, and questions it could not answer are listed instead of guessed.

![A report with a citation opened, showing the highlighted sentence in the source](docs/images/report.png)

### Connects every source

The knowledge graph joins the pages it read through the topics they share. Green lines show where different sites state much the same fact. Every line comes from what the pages say, so you can select any name and read the sentences behind it.

![The knowledge graph of 56 sources and 25 shared topics, with green lines between sites that agree](docs/images/graph.png)

### Finds every site that mentions something

It combines search engines, open data sources and links between pages. One search for "ResNet" found 1,691 sites, then set 343 of them aside because they used the name for something else. The wider a site's name, the more it mentions the term. Results download as CSV.

![Sites that mention ResNet, with one opened to show the matching passages](docs/images/mentions.png)

## Get started

You need [Python 3.12+](https://www.python.org/downloads/), [Node.js 20+](https://nodejs.org), [Docker](https://www.docker.com/products/docker-desktop/) and [Ollama](https://ollama.com) 0.5 or newer.

**1. Get the code and install it**

```bash
git clone https://github.com/Chirag-agg/ResearchOS.git
cd ResearchOS
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # Linux or macOS
pip install -r requirements.txt
playwright install chromium
npm --prefix frontend install
```

**2. Download a model**

```bash
ollama pull qwen3.5:4b-q4_K_M
```

**3. Create a file named `.env`** in the project folder:

```env
LLM_MODEL="qwen3.5:4b-q4_K_M"
```

**4. Start it.** Docker and Ollama must be running. The API and the interface each need their own terminal:

```bash
docker compose up -d                          # the search engine, on port 8080
uvicorn app.main:app --port 8000              # the API (with .venv activated)
npm --prefix frontend run dev                 # the interface
```

Open **http://localhost:3000**.

If something does not work, see [Troubleshooting](#troubleshooting). For bigger models and every setting, see [Configuration](docs/configuration.md).

## Choosing a mode

| Mode | Best for | Time on a laptop |
|---|---|---|
| **Quick** | A first look at a topic | about 10 minutes |
| **Deep** | Full reports | 20 to 35 minutes |
| **Technical** | Hard topics that need more rounds of searching | 30 to 60 minutes |
| **Agent** | A specific fact, or a question that takes several steps | up to 60 minutes |

Quick, Deep and Technical follow the same fixed steps with more or fewer rounds. Agent decides for itself what to search and open next.

## How it works

```mermaid
flowchart LR
    Q([Question]) --> P[Plan<br/>sub-questions]
    P --> S[Search<br/>and rank]
    S --> R[Read<br/>pages]
    R --> C[Extract facts<br/>with quotes]
    C --> V[Check each<br/>against its page]
    V --> G{Gaps<br/>left?}
    G -- yes --> S
    G -- no --> W[Write report,<br/>check citations]
    W --> A([Cited report])
```

Small models misquote and make things up, so the important checks do not rely on the model alone:

- **Quotes must exist.** Every fact needs a quote that is really on the page. A near miss is replaced with the real sentence, and a quote with no match is thrown away.
- **Every sentence needs a source.** Uncited sentences are matched to the passage that supports them, or removed.
- **Numbers must belong to the right thing.** A score, price or speed is checked against the sentence or table cell it came from, so one model's result is not given to another.
- **Comparisons cover the main options.** Names that many of the sources discuss each get an entry, and any left out are listed and lower the coverage score.
- **Gaps are admitted.** The finished report is graded against the original questions, and anything left open is listed.

[How it works](docs/how-it-works.md) covers the full pipeline, the agent and the mention finder.

## Results so far

Measured on a laptop with an RTX 3050 (6 GB) and `qwen3.5:4b`.

**Short factual questions:** 20 questions from [SimpleQA](https://openai.com/index/introducing-simpleqa/), graded by a model and then checked by hand.

| | Correct |
|---|---|
| The model on its own | 1 of 20 |
| The same model with ResearchOS (Agent) | **15 of 20** |

**Full reports:** 3 questions with a known list of facts a good answer should include.

| | Facts covered | Sentences cited | Pages read | Time |
|---|---|---|---|---|
| Deep | **100%** | 100% | about 46 | about 19 min |
| Agent | **100%** | 100% | about 28 | about 8 min |

These samples are small, so read them as a guide to which mode to use, not as scores to set against published results. To run them yourself, see [Benchmarks](#tests-and-benchmarks).

## Good to know

**What leaves your computer.** The model runs locally, so nothing is sent to an AI service unless you point ResearchOS at a remote one. Search terms do go to the search engines, and the sites it opens see an ordinary visit from your address. On first use it downloads two small ranking models from Hugging Face.

**It cannot find every website.** Search engines limit their results and block computers that search a lot, and much of the web is not indexed. The results say which engines had problems.

**Check anything important.** A citation proves that a source says something, not that the source is right.

**Keep it on your own computer.** The API has no login. Pages it reads are blocked from reaching your computer or home network, but anyone who can reach the API can use it, so do not put it on the internet.

## Troubleshooting

| Problem | Fix |
|---|---|
| Every run fails at the first step | The model in `LLM_MODEL` is not downloaded, or Ollama is not running. `ollama list` shows what you have. |
| Searches return nothing | Check that http://localhost:8080 opens. If not, start Docker and run `docker compose up -d`. |
| Searches return little after heavy use | Search engines are blocking you for a while. Wait, or search less at once. |
| Very slow | Run `ollama ps` during a run. If part of the model is on the CPU, try [`OLLAMA_NUM_GPU=99`](docs/configuration.md#speed). |
| Port 8000 is taken | Start the API with `--port 8010` and put `NEXT_PUBLIC_API_URL=http://localhost:8010` in `frontend/.env.local`. |
| A run stopped when the computer restarted | It is marked as failed the next time the API starts. Start it again. |

## Using the API

Interactive documentation is at http://localhost:8000/docs while the API runs. To start a report:

```bash
curl -X POST http://localhost:8000/api/v1/research/run-iterative/start -H "Content-Type: application/json" -d '{"question": "How do heat pumps work in very cold climates?", "engine": "agent"}'
```

<details>
<summary>Main endpoints</summary>

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/research/run-iterative/start` | Start a run in the background. `engine` is `pipeline` (default) or `agent` |
| `POST /api/v1/research/run-iterative` | Run and wait for the result, for scripts |
| `GET /api/v1/research/{session_id}/live` | Progress of a run |
| `GET /api/v1/research/{session_id}/answer` | The cited report and its source passages (404 until ready) |
| `GET /api/v1/research/{session_id}/sources` | Pages read, with summaries and key claims |
| `GET /api/v1/research/{session_id}/graph` | How the sources connect: shared topics, matching facts and links |
| `GET /api/v1/research/{session_id}/timeline` | Every recorded event |
| `POST /api/v1/mentions` | Start a mention search: `{"term": "...", "aliases": [], "depth": "deep"}` |
| `GET /api/v1/mentions/{id}` | Progress and the sites found so far |
| `POST /api/v1/mentions/{id}/stop` | Stop early and keep the results |
| `GET /api/v1/mentions/{id}/export.csv` | Every page found, as CSV |

</details>

## Tests and benchmarks

```bash
python -m pytest
```

The tests need neither Ollama nor SearXNG. The benchmarks need both:

```bash
# Reports, scored against known facts. Add --engine agent to compare
python -m benchmarks.run --dataset benchmarks/datasets/core

# Public question sets: SimpleQA and BrowseComp
python -m benchmarks.public --download
python -m benchmarks.public simpleqa --limit 20 --system agent
```

[How the benchmarks score](docs/how-it-works.md#benchmarks) explains each measure.

## Project layout

| Folder | Contents |
|---|---|
| `app/` | The API and research engine (FastAPI, SQLite) |
| `frontend/` | The interface (Next.js, Tailwind) |
| `searxng/` | Search engine configuration |
| `benchmarks/` | Benchmark runner, scoring and question sets |
| `tests/` | Test suite |
| `docs/` | [How it works](docs/how-it-works.md) and [Configuration](docs/configuration.md) |

## License

[MIT](LICENSE)
