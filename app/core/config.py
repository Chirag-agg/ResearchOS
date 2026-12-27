from typing import Any, Dict, Literal, Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Defaults per hardware profile. The field defaults below are the "laptop" profile (an 8B model on
# a 6 GB GPU, measured on an RTX 3050); other profiles override them. Any setting given explicitly
# in the environment or .env always wins over the profile.
PROFILES: Dict[str, Dict[str, Any]] = {
    "laptop": {},
    # A single 80 GB GPU (H100 / A100 80GB): a ~70B model, long context and many requests in
    # flight. Pair with OLLAMA_NUM_PARALLEL=8 on the Ollama server, or serve the model with vLLM
    # (LLM_BACKEND=openai) for much better throughput under concurrency.
    "h100": {
        "LLM_MODEL": "qwen2.5:72b",
        # Ollama reserves a full context per parallel slot: 8 slots x 16k at q8_0 is ~21 GB of cache on
        # top of ~47 GB of weights for a 72B Q4 model. The largest prompts at these budgets are ~10k tokens.
        "OLLAMA_NUM_CTX": 16384,
        "LLM_CONCURRENCY": 8,
        "MAX_CONCURRENT_FETCHES": 12,
        "SEARXNG_MAX_CONCURRENT": 6,
        "RESULTS_PER_QUERY": 30,
        "PAGES_PER_ROUND": 40,
        "RANK_POOL_SIZE": 300,
        "RERANKER_MODEL": "BAAI/bge-reranker-v2-m3",
        "MAX_CLAIM_EXTRACTION_PAGES": 20,
        "CLAIM_CHUNKS_PER_PAGE": 4,
        "MAX_RESEARCH_ROUNDS": 5,
        "MIN_RESEARCH_ROUNDS": 3,
        "MAX_FOLLOWUP_QUERIES": 10,
        "ANSWER_MAX_PASSAGES": 24,
        "ANSWER_PASSAGES_PER_SECTION": 10,
        "PROMPT_CLAIM_BUDGET": 200,
        "VALIDATION_BATCH_SIZE": 12,
        "AGENT_PARALLEL_TASKS": 8,
        "AGENT_PLANNED_TASKS": 8,
        "AGENT_MAX_TASKS": 40,
        "AGENT_ROUNDS": 6,
        "AGENT_STEPS_PER_TASK": 12,
        "AGENT_PAGES_PER_STEP": 4,
        "AGENT_PASSAGES_PER_PAGE": 10,
        "AGENT_FACTS_FOR_ANSWER": 80,
        "AGENT_REPORT_SECTIONS": 12,
        "AGENT_SURVEY_PAGES": 30,
        "AGENT_SKIMMED_PAGES": 6,
    },
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    PROJECT_NAME: str = "ResearchOS"
    API_V1_STR: str = "/api/v1"
    DATABASE_URL: str = "sqlite+aiosqlite:///./research_os.db"

    # Hardware profile supplying defaults for the budgets below: "laptop" or "h100"
    RESEARCH_PROFILE: Literal["laptop", "h100"] = "laptop"

    # LLM backend: "ollama" (native API) or "openai" (any OpenAI-compatible server, e.g. vLLM or SGLang)
    LLM_BACKEND: Literal["ollama", "openai"] = "ollama"
    LLM_MODEL: str = "llama3"
    # Optional two-tier local model routing: e.g. use a stronger model for planning and final report
    # writing while keeping LLM_MODEL for high-volume claim extraction and validation.
    PLANNER_LLM_MODEL: Optional[str] = None
    SYNTHESIS_LLM_MODEL: Optional[str] = None
    # OpenAI-compatible server, used when LLM_BACKEND=openai
    OPENAI_BASE_URL: str = "http://localhost:8000/v1"
    OPENAI_API_KEY: str = ""
    # Reasoning models on vLLM or SGLang: true or false switches their thinking on or off, unset leaves the
    # model's default. Thinking counts towards the output limit, so this many tokens are added for it.
    LLM_THINKING: Optional[bool] = None
    LLM_THINKING_TOKENS: int = 8000

    # Ollama
    OLLAMA_API_URL: str = "http://localhost:11434"
    OLLAMA_NUM_CTX: int = 8192
    # Deterministic decoding: the same question and sources give the same report
    OLLAMA_TEMPERATURE: float = 0.0
    # Layers to place on the GPU. Unset lets Ollama decide; its estimate is conservative and can leave
    # part of the model on the CPU. 99 forces the whole model onto the GPU (about 3x faster on a 6 GB
    # card with an 8B model) but fails if the GPU does not have enough free memory.
    OLLAMA_NUM_GPU: Optional[int] = None
    # Constrain output to each service's JSON schema (requires Ollama >= 0.5)
    OLLAMA_STRUCTURED_OUTPUT: bool = True
    # Max LLM requests in flight at once. Raise together with OLLAMA_NUM_PARALLEL on the Ollama server.
    LLM_CONCURRENCY: int = 2

    # Search connectors
    SEARXNG_URL: str = "http://localhost:8080"
    # SearXNG categories queried separately: "general" = web engines, "science" = OpenAlex, Crossref, PubMed, arXiv...
    SEARXNG_CATEGORIES: str = "general,science"
    # Searches sent to SearXNG at once; each fans out to ~10 engines, so too many time out
    SEARXNG_MAX_CONCURRENT: int = 4
    # Results kept from each connector per query
    RESULTS_PER_QUERY: int = 20
    # Extra engines used only by the "find every mention" search, on top of the general ones. They are off
    # in SearXNG by default; each has its own index, so together they reach sites the big engines miss.
    MENTION_EXTRA_ENGINES: str = "mwmbl,yandex,boardreader,fynd,brave,wiby,naver"
    # Direct API connectors. Off by default: SearXNG's science category already queries arXiv and
    # Semantic Scholar (plus OpenAlex, Crossref, PubMed), and the direct APIs are slow and rate-limited.
    ENABLE_ARXIV: bool = False
    ENABLE_SEMANTIC_SCHOLAR: bool = False
    # Official public API connectors that avoid HTML scraping/bot blocks
    ENABLE_HUGGINGFACE: bool = False
    HUGGINGFACE_TOKEN: str = ""
    ENABLE_GITHUB: bool = False
    GITHUB_TOKEN: str = ""
    # Optional; without a key Semantic Scholar's shared rate limit often returns HTTP 429
    SEMANTIC_SCHOLAR_API_KEY: str = ""
    # Cooldown window (hours) before retrying a domain that repeatedly refused visits
    DOMAIN_COOLDOWN_HOURS: float = 24.0

    # Fetching
    MAX_CONCURRENT_FETCHES: int = 5
    PLAYWRIGHT_TIMEOUT_MS: int = 30000
    HTML_STORAGE_DIR: str = "storage/html"
    # Pages fetched per research round (budget, independent of fetch concurrency)
    PAGES_PER_ROUND: int = 20
    # Candidates kept after heuristic ranking, before cross-encoder reranking
    RANK_POOL_SIZE: int = 150

    # Reranking (sentence-transformers CrossEncoder); empty string disables it.
    # The laptop default is small enough to run on CPU while Ollama holds the GPU.
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    # "cuda", "cpu", or empty to pick the GPU when PyTorch has CUDA support
    RERANKER_DEVICE: str = ""
    # Sentence-embedding model for spotting paraphrased duplicates; empty disables it
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Research loop
    MAX_CLAIM_EXTRACTION_PAGES: int = 6
    # Chunks per page (most relevant to the question) sent for claim extraction
    CLAIM_CHUNKS_PER_PAGE: int = 2
    # Claims checked per validation request
    VALIDATION_BATCH_SIZE: int = 8
    MAX_RESEARCH_ROUNDS: int = 3
    # Rounds always run before the coverage threshold can stop the research
    MIN_RESEARCH_ROUNDS: int = 2
    # Upper bound on searches in a follow-up round
    MAX_FOLLOWUP_QUERIES: int = 6
    # Stop when this fraction of the planned sub-questions is answered by the evidence
    CONFIDENCE_THRESHOLD: float = 0.8
    # Verified claims included in knowledge-graph and gap-analysis prompts (bounded by context length)
    PROMPT_CLAIM_BUDGET: int = 60

    # Research agent (research_agent.py): it plans tasks and decides for itself what to search and open
    AGENT_PARALLEL_TASKS: int = 2
    AGENT_PLANNED_TASKS: int = 5
    AGENT_MAX_TASKS: int = 12
    AGENT_ROUNDS: int = 3
    # Search or open decisions per task, and pages opened at each
    AGENT_STEPS_PER_TASK: int = 4
    AGENT_PAGES_PER_STEP: int = 2
    # Passages (about 1,200 characters each) of a page shown to the model
    AGENT_PASSAGES_PER_PAGE: int = 5
    # A task ends early once this many pages answer it
    AGENT_SOURCES_PER_TASK: int = 2
    AGENT_FACTS_FOR_ANSWER: int = 30
    AGENT_REPORT_SECTIONS: int = 6
    # For reports: pages found by searching the whole question, and pages added per task search. The model
    # does not read these one by one; they show what sources agree on and can be quoted in the report.
    AGENT_SURVEY_PAGES: int = 10
    AGENT_SKIMMED_PAGES: int = 3
    # After this, no new searches start and the answer is written from what was found
    AGENT_TIME_LIMIT_MINUTES: int = 60
    AGENT_SEARCH_TIMEOUT_SECONDS: float = 60.0

    # Answer synthesis
    ANSWER_MAX_PASSAGES: int = 12
    ANSWER_PASSAGES_PER_SECTION: int = 6
    ANSWER_PASSAGE_CHARS: int = 1200

    @model_validator(mode="after")
    def _apply_profile(self) -> "Settings":
        """Fill in the profile's defaults for every setting not given explicitly."""
        for name, value in PROFILES.get(self.RESEARCH_PROFILE, {}).items():
            if name not in self.model_fields_set:
                object.__setattr__(self, name, value)
        return self


settings = Settings()
