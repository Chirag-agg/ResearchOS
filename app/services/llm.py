import datetime
import json
import logging
import re
import httpx
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.utils.recency import is_recency_sensitive
from app.models.query import QueryIntent, ResearchIntentPlan
from app.models.llm_metrics import LLMCallMetrics
from app.services.ollama_utils import ollama_format, ollama_options, post_generate

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """
    Base exception raised by LLMService for model invocation or networking issues.
    """
    pass


class LLMOutputError(LLMError):
    """The model replied, but the reply was empty or unusable. Worth retrying with varied sampling."""
    pass


class LLMService:
    """
    Service responsible for Ollama integration, handling prompt generation,
    structured search query creation, and server health checks.
    """
    def __init__(self, api_url: str, model_name: str):
        self.api_url = api_url.rstrip("/")
        self.model_name = model_name
        self.last_llm_metrics: List[LLMCallMetrics] = []

    async def check_health(self) -> bool:
        """
        Verifies if the local Ollama instance is reachable.
        """
        try:
            async with httpx.AsyncClient() as client:
                if settings.LLM_BACKEND == "openai":
                    headers = {"Authorization": f"Bearer {settings.OPENAI_API_KEY}"} if settings.OPENAI_API_KEY else {}
                    response = await client.get(f"{settings.OPENAI_BASE_URL.rstrip('/')}/models", headers=headers, timeout=5.0)
                else:
                    response = await client.get(self.api_url, timeout=5.0)
                # Ollama normally returns "Ollama is running" with status 200
                return response.status_code == 200
        except Exception as e:
            logger.warning(f"Ollama connection check failed at {self.api_url}: {e}")
            return False

    async def plan_queries(
        self, question: str, adapted_instructions: str = None, max_attempts: int = 3
    ) -> ResearchIntentPlan:
        """
        Converts a research question into a structured ResearchIntentPlan using local Ollama.
        An empty or malformed reply is retried, since a failed plan ends the whole research run.
        """
        if not question.strip():
            raise LLMError("Research question cannot be empty.")

        for attempt in range(max_attempts):
            try:
                return await self._plan_queries_once(question, adapted_instructions, attempt)
            except LLMOutputError as e:
                if attempt == max_attempts - 1:
                    raise
                logger.warning(f"Query planning attempt {attempt + 1}/{max_attempts} failed, retrying: {e}")

    async def _plan_queries_once(
        self, question: str, adapted_instructions: Optional[str], attempt: int
    ) -> ResearchIntentPlan:

        strategy_context = ""
        if adapted_instructions:
            strategy_context = f"Additional Adaptation Instructions:\n{adapted_instructions}\n\n"

        current_year = datetime.datetime.now().year
        valid_intents = [intent.value for intent in QueryIntent]
        recency_hint = (
            f"Today's year is {current_year}. When the question asks about current, latest, modern, or "
            f"best-performing models, tools, or methods, include {current_year} and targeted comparison terms "
            "(such as benchmark, leaderboard, comparison or evaluation) in several queries "
            "so results reflect recent evaluations rather than only older academic papers.\n"
        )
        prompt = (
            "You are an expert research query planner. Given the user's research question, perform a structured intent analysis.\n"
            f"{recency_hint}"
            "1. Identify the core entities and the relevant timeframe.\n"
            f"2. Choose the search intents that fit. Valid intents are ONLY: {valid_intents}\n"
            "3. Break the question into 3 to 5 specific sub-questions that a complete answer must cover. Each "
            "sub-question must be one part of answering the question exactly as asked: if the question asks "
            "for causes, ask about specific causes; do not add sub-questions about effects, history, background "
            "or the future unless the question asks for them.\n"
            "4. Write 6 to 10 web search queries: at least one targeted query per sub-question. "
            "Write them the way an expert would type them into a search engine: short, specific and keyword-rich. "
            "Every query must name the specific entities from the question (a paper title, product, method, "
            "event or organization), never just a generic topic word, so it cannot match unrelated pages.\n"
            "5. Output your confidence in understanding the question (0.0 to 1.0).\n\n"
            "Respond ONLY with a JSON object matching this schema exactly:\n"
            "{\n"
            "  \"entities\": [\"list of core entities\"],\n"
            "  \"timeframe\": \"relevant timeframe (e.g. 2024-2026, or irrelevant)\",\n"
            "  \"intents\": [\"list of specific search intents from the valid list\"],\n"
            "  \"sub_questions\": [\"list of sub-questions\"],\n"
            "  \"queries\": [\"list of generated search queries\"],\n"
            "  \"confidence\": 0.95\n"
            "}\n\n"
            f"{strategy_context}"
            f"User Question: \"{question}\"\n\n"
            "JSON Output:\n"
        )

        schema = {
            "type": "object",
            "properties": {
                "entities": {"type": "array", "maxItems": 10, "items": {"type": "string"}},
                "timeframe": {"type": "string"},
                "intents": {"type": "array", "maxItems": 6, "items": {"type": "string", "enum": valid_intents}},
                "sub_questions": {"type": "array", "maxItems": 6, "items": {"type": "string"}},
                "queries": {"type": "array", "maxItems": 10, "items": {"type": "string"}},
                "confidence": {"type": "number"},
            },
            "required": ["entities", "timeframe", "intents", "sub_questions", "queries", "confidence"],
        }

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": ollama_format(schema),
            "options": ollama_options(max_tokens=800),
        }

        try:
            async with httpx.AsyncClient() as client:
                logger.info(f"Sending prompt to Ollama model '{self.model_name}' at '{self.api_url}'")
                response = await post_generate(client, f"{self.api_url}/api/generate", payload, 120.0, attempt)
                response.raise_for_status()
                
                data = response.json()
                llm_response = data.get("response", "").strip()
                
                if not llm_response:
                    raise LLMOutputError("Ollama returned an empty response.")
                
                # Capture native Ollama metrics
                self.last_llm_metrics.append(
                    LLMCallMetrics.from_ollama_response(
                        data,
                        model_name=self.model_name,
                        stage="query_generation",
                        prompt_chars=len(prompt),
                        response_chars=len(llm_response),
                    )
                )
                
                logger.debug(f"Raw Ollama LLM response: {llm_response}")
                
                # Parse the ResearchIntentPlan
                try:
                    plan_data = json.loads(llm_response)
                    if "queries" not in plan_data:
                        raise ValueError("Missing 'queries' array.")
                    
                    if "entities" not in plan_data: plan_data["entities"] = []
                    if "timeframe" not in plan_data: plan_data["timeframe"] = "unknown"
                    if "intents" not in plan_data: plan_data["intents"] = []
                    if "confidence" not in plan_data: plan_data["confidence"] = 1.0
                    if "sub_questions" not in plan_data: plan_data["sub_questions"] = []

                    # Drop blank and duplicate queries while preserving order
                    seen_queries = set()
                    unique_queries = []
                    for q in plan_data.get("queries") or []:
                        if isinstance(q, str) and q.strip() and q.strip().lower() not in seen_queries:
                            seen_queries.add(q.strip().lower())
                            unique_queries.append(q.strip())
                    # The question itself is often the best query; search engines handle natural phrasing well
                    if question.strip().lower() not in seen_queries:
                        unique_queries.insert(0, question.strip())
                    # A question about how things are now needs a query for this year, or one for evaluations
                    aims_at_now = re.compile(rf"{current_year}|benchmark|leaderboard|evaluation", re.I)
                    if is_recency_sensitive(question) and not any(aims_at_now.search(q) for q in unique_queries):
                        unique_queries.append(f"{question.strip()} {current_year}")
                    plan_data["queries"] = unique_queries
                        
                    return ResearchIntentPlan(**plan_data)
                except Exception as e:
                    logger.error(f"Failed to parse research plan JSON: {llm_response}")
                    raise LLMOutputError(f"Failed to parse Ollama JSON response: {e}")
        except LLMError:
            raise
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama HTTP error: {e.response.status_code} - {e.response.text}")
            if e.response.status_code == 404 and settings.LLM_BACKEND == "ollama":
                raise LLMError(
                    f"Model '{self.model_name}' is not installed in Ollama. "
                    f"Run 'ollama pull {self.model_name}' or change LLM_MODEL in .env."
                )
            raise LLMError(f"Ollama server returned HTTP error status: {e.response.status_code}")
        except httpx.RequestError as e:
            logger.error(f"Ollama connection error: {e}")
            raise LLMError("Could not connect to Ollama server. Verify it is running locally.")
        except Exception as e:
            logger.error(f"Unexpected error in LLMService: {e}")
            raise LLMError(f"Query generation failed: {e}")

    async def generate_queries(self, question: str) -> List[str]:
        """
        Converts a research question into a list of search queries.
        Thin wrapper over plan_queries for callers that only need the query strings.
        """
        plan = await self.plan_queries(question)
        return list(plan.queries)

    async def generate_response(
        self,
        prompt: str,
        format_json: bool = False,
        schema: Optional[Dict[str, Any]] = None,
        stage: str = "generation",
        timeout: float = 300.0,
        max_tokens: int = 1200,
    ) -> str:
        """
        Generates a text or JSON response from local Ollama for any prompt.
        Passing a JSON schema constrains the output to that structure.
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": ollama_options(max_tokens=max_tokens),
        }
        if schema is not None:
            payload["format"] = ollama_format(schema)
        elif format_json:
            payload["format"] = "json"
        try:
            async with httpx.AsyncClient() as client:
                llm_response = ""
                for attempt in range(2):  # an empty reply is retried once with varied sampling
                    response = await post_generate(client, f"{self.api_url}/api/generate", payload, timeout, attempt)
                    response.raise_for_status()
                    data = response.json()
                    llm_response = data.get("response", "").strip()
                    self.last_llm_metrics.append(
                        LLMCallMetrics.from_ollama_response(
                            data,
                            model_name=self.model_name,
                            stage=stage,
                            prompt_chars=len(prompt),
                            response_chars=len(llm_response),
                        )
                    )
                    if llm_response:
                        break
                    logger.warning(f"Ollama returned an empty response for stage '{stage}' (attempt {attempt + 1}/2)")
                return llm_response
        except Exception as e:
            logger.error(f"Ollama call failed: {e}")
            raise LLMError(f"Ollama call failed: {e}")
