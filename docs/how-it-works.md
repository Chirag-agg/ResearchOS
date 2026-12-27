# How it works

[Back to the README](../README.md)

- [Research rounds](#research-rounds): Quick, Deep and Technical
- [Writing the report](#writing-the-report)
- [The knowledge graph](#the-knowledge-graph)
- [The agent](#the-agent)
- [Finding every mention](#finding-every-mention)
- [Opening pages safely](#opening-pages-safely)
- [Benchmarks](#benchmarks)
- [Where things are in the code](#where-things-are-in-the-code)

## Research rounds

```
question
  └─ plan: entities, intents, 3-6 sub-questions, 6-10 search queries
     └─ round (repeats up to MAX_RESEARCH_ROUNDS)
        ├─ search      SearXNG web and science engines (arXiv and Semantic Scholar's own
        │              APIs are optional)
        ├─ rank        remove duplicates (including one paper under several addresses), skip
        │              video and social sites, score relevance, agreement between engines,
        │              credibility, freshness and citations, then rerank with a cross-encoder
        ├─ read        the top PAGES_PER_ROUND pages, PDFs included; failed pages are replaced
        │              by the next best, blocked papers fall back to their abstract, and
        │              "access denied" screens count as failed
        ├─ facts       extract claims from the most relevant parts, check that each quote is
        │              really on the page, drop near-duplicates, verify in batches
        ├─ understand  page summaries and main concepts
        ├─ grade       mark each sub-question answered, partial or unanswered
        └─ stop?       after MIN_RESEARCH_ROUNDS, when coverage reaches CONFIDENCE_THRESHOLD or
                       nothing new turns up; otherwise search again for what is still open
  └─ write the report
```

**Newer pages count for more when the question is about now**, such as "best", "latest" or "current".

**Quotes are checked by code, not only by the model.** Numbers are too: a claim with a number that is not in its quote is marked as weakly supported. Small models often paraphrase a "word for word" quote and change a detail, such as a number. A near miss is replaced with the real sentence before the claim is verified against it. A quote with no match in the page is discarded.

## Writing the report

- **Outline from the evidence.** The sub-questions were planned before any research. Before writing, the model may add up to two important aspects that the findings cover and the plan missed.
- **Sections.** Each sub-question gets the most relevant, mutually different passages from every page read (BM25, cross-encoder and maximal marginal relevance). Sentences that repeat an earlier section are removed.
- **Key findings.** Verified claims that the sections did not already state. The model picks them from a list by number, so it cannot reword them. When independent sites state the same fact, all of them are cited.
- **Citations.** A sentence without one is matched to the passage that contains it, or removed. Citations to sources that do not exist are removed and the rest renumbered.
- **Gaps.** The finished text is graded against the sub-questions, and anything partly or not answered is listed.

The model runs at temperature 0, to keep results as repeatable as possible.

## The knowledge graph

Every page a run read is in the graph, whichever mode was used. The lines come from the pages themselves, not from a language model:

- **Topics** are terms that at least two sources share. The model may suggest names, but a page is only joined to a topic if its text contains it, and the line keeps a sentence that shows where. Terms found in most of the pages are left out, because they would join everything to everything.
- **Agreement** joins pages on different sites that state much the same checked fact: close in meaning, with the same numbers, and neither denying the other. An embedding model compares the facts, so read both sentences before relying on it.
- **Links** join a page to another source it links to directly.

A source that shares nothing with the others is still shown and counted.

## Checking the report

After the sections are written, and before the summary, the report is compared with the pages it cites (`app/services/report_checks.py` and `_SourceCheck` in `answer_synthesizer.py`):

1. **Subject.** For questions that compare or choose, pages that never mention the subject are left out, so a page about a chat model is not used for the voice model with a similar name.
2. **Main options.** For questions that compare or choose, the names that at least three sites discuss are collected. The model picks the ones that are real options, and each gets an entry with its own facts.
3. **Numbers.** Plain rules look up every number next to a named option or machine. The sentence or table cell it came from, with its headings and column names, must be about the same thing. If another page has it right, the citation is corrected. If not, the model sees the exact excerpt and decides, and a wrong statement is removed.
4. **False statements.** What the report says about each option is compared with what the sources say about it, such as its license.
5. **Contradictions.** Statements that cannot both be true are checked against their sources, and the unsupported one is removed.

The model that runs these checks can miss errors, and the rules only cover numbers. They reduce mistakes but do not rule them out. A failed check never removes text.

## The agent

Agent mode has no fixed rounds:

1. A planner splits the question into tasks.
2. Researchers work on the tasks in parallel. Each one searches, chooses which results to open, notes facts with exact quotes, and searches again if its task is not answered.
3. A review marks which tasks are answered and adds new ones for the gaps, using names and details found so far. This is how it answers questions that take several steps.
4. Every fact is checked against its quote, and the quote must be on the page.
5. For reports, it also looks for points that at least three different sites make, whichever task they were read for. These are checked like any other fact, and the ones a complete answer needs go into the report. This catches what no task asked about.
6. A question with one short answer gets that answer, its evidence and a confidence level. If confidence is low, the researchers go out again. Other questions get a cited report.

The [`AGENT_*` settings](configuration.md#agent) control how much it searches.

## Finding every mention

It looks in three places at once:

1. **Search engines**, through SearXNG: many variations of the search (topics, languages, site types, and words often seen next to the term), several result pages deep.
2. **Open data sources:** Hacker News, Stack Exchange, GitHub, OpenAlex and GDELT news.
3. **Links on pages already confirmed**, up to 4 steps away. This needs no search engine, so it carries on when the engines block you.

It opens up to 3 pages per site to check that the term is there. At the end, the model reads one passage per site and sets aside sites that use the name for something else. They stay one click away, and you can turn this step off.

- **Confirmed** means a page was opened and contains the term.
- **Not opened** means the page could not be read, needs JavaScript or was past the 3-page limit, but the search preview or a link to the page shows the term.

| Depth | Result pages | Links followed |
|---|---|---|
| Quick | up to 40 | up to 300 |
| Deep | up to 250 | up to 3,000 |
| Max | up to 1,000 | up to 15,000 |

It stops at those limits, or when new searches stop finding new sites. If it ends because the engines stopped answering, the list is probably missing sites, and the page says so.

Your search term is also sent to the engines in [`MENTION_EXTRA_ENGINES`](configuration.md#search), which include Yandex and Naver. Remove any you do not want.

## Opening pages safely

Page addresses come from search results and links, so a page could try to redirect ResearchOS to your router or another program on your computer. Every address is looked up once, refused if it is private, and connected to exactly as checked. This covers redirects and everything a page loads. The browser goes through a small local proxy that applies the same rule (`app/services/net_guard.py`).

Each page opens in its own browser session, so cookies do not carry over between sites.

## Benchmarks

`benchmarks.run` runs real research on questions with known answers. Each run writes a report to `benchmarks/results/`.

| Measure | Meaning |
|---|---|
| `run_health` | The run finished and produced an answer |
| `answer_fact_recall` | Share of the expected findings that the answer states, weighted by importance |
| `citation_coverage` | Share of the answer's factual sentences that cite a source |
| `finding_recall` | Share of required findings found among the verified claims |
| `process_retention` | Verified claims per page read (3 per page counts as full) |
| `query_diversity` | How different the searches are from each other |
| `result_diversity` | Different sites among the pages read |
| `connector_performance` | Share of search connectors that returned results |

These scores come from matching words, so they are repeatable. Use them to compare settings and models with each other, not as absolute grades.

`benchmarks.public` uses SimpleQA (short facts) and BrowseComp (facts that are very hard to find). `--system model` answers without searching, which shows how much the research adds. A repeated command carries on where the last one stopped. A language model grades these answers and small ones make mistakes, so use a strong `--grader` and the full set (`--limit 0`) before comparing with published numbers.

To work on report writing without repeating the research, replay that step on stored runs:

```bash
python -m scripts.resynthesize
```

## Where things are in the code

```
app/
├── api/v1/endpoints/       the API
├── core/                   settings (config.py) and database setup (db.py)
├── models/                 tables and request formats
├── repositories/           database access
└── services/
    ├── research_factory.py       builds the pipeline for the API and benchmarks
    ├── iterative_coordinator.py  the research rounds
    ├── research_agent.py         the agent
    ├── agent_runner.py           saves an agent run and reports its progress
    ├── retrieval_pipeline.py     search, ranking and fetching
    ├── connectors/               SearXNG, arXiv, Semantic Scholar, GitHub, Hugging Face
    ├── scraper.py                Playwright and Trafilatura; PDFs with pypdf
    ├── net_guard.py              keeps page fetching off private addresses
    ├── llm.py                    planning and general model calls
    ├── claim_extractor.py        claims with exact quotes
    ├── validator.py              checks each claim against its quote
    ├── page_understanding.py     page summaries
    ├── knowledge_builder.py      main concepts, used to plan the next round
    ├── source_graph.py           how the sources connect
    ├── gap_discovery.py          grades sub-questions and finds gaps
    ├── research_planner.py       follow-up searches
    ├── common_points.py          points that several sites make
    ├── answer_synthesizer.py     passage selection and the report
    ├── mention_finder.py         finds the sites that mention a term
    ├── mention_sources.py        the open data sources it asks
    └── mention_meaning.py        spots sites that mean something else
```

`app/pipeline/` and `app/services/{observation,claim,finding,insight,report}_pipeline/` are an experiment that the research does not use yet.
