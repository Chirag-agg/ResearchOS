import json
import logging
import re
import asyncio
import httpx
from typing import Dict, Any, List, Optional, Sequence, Tuple

from app.core.config import settings
from app.models.llm_metrics import LLMCallMetrics
from app.services.ollama_utils import ollama_format, ollama_options, post_generate

logger = logging.getLogger(__name__)

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


def _ungrounded_numbers(claim_text: str, evidence_snippet: str) -> List[str]:
    """
    Returns notable numbers (decimals, percentages, or multi-digit numbers) present in the
    claim that do not appear in the evidence snippet. Helps catch swapped/invented metrics.
    """
    def value(raw: str) -> str:
        # "1,000" and "1000" are one number, and so are "4.50" and "4.5"
        token = raw.replace(",", "")
        return token.rstrip("0").rstrip(".") if token.count(".") == 1 else token

    # Whole numbers are compared, so "10" is not found inside "2010"
    present = {value(raw) for raw in _NUMBER_RE.findall(evidence_snippet or "")}
    missing: List[str] = []
    for raw in _NUMBER_RE.findall(claim_text or ""):
        token = value(raw)
        # Skip plain single-digit integers (often prose counts like "2 steps")
        if len(token) == 1 and "." not in token:
            continue
        if token not in present:
            missing.append(raw)
    return missing


def _apply_numeric_check(claim_text: str, evidence_snippet: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """Downgrade SUPPORTED claims whose notable numbers do not appear in the evidence snippet."""
    if result.get("validation_status") != "SUPPORTED":
        return result
    missing = _ungrounded_numbers(claim_text, evidence_snippet)
    if not missing:
        return result
    return {
        "support_score": min(float(result.get("support_score", 0.5)), 0.5),
        "validation_status": "WEAK_SUPPORT",
        "reason": f"Number(s) not verbatim in evidence: {', '.join(missing[:3])}",
    }


class ClaimValidatorError(Exception):
    """Base exception for ClaimValidator service failures."""
    pass


class ClaimValidator:
    """
    Service responsible for validating extracted factual claims against
    their evidence snippets using a local Ollama LLM.
    Includes validation of the response structure and retry logic with exponential backoff.
    """
    def __init__(self, api_url: str, model_name: str):
        self.api_url = api_url.rstrip("/")
        self.model_name = model_name
        self.last_llm_metrics: List[LLMCallMetrics] = []

    async def validate_claim(self, claim_text: str, evidence_snippet: str) -> Dict[str, Any]:
        """
        Validate a claim against an evidence snippet using local Ollama.
        Returns a dictionary containing:
          - support_score: float (0.0 to 1.0)
          - validation_status: str ("SUPPORTED", "WEAK_SUPPORT", "UNSUPPORTED")
          - reason: str (explanation)
        """
        prompt = (
            "You are an expert fact-checking assistant. Your task is to validate a factual claim against a provided evidence snippet.\n\n"
            "Evaluate the degree to which the evidence snippet supports the claim.\n\n"
            "Analyze and output the following fields:\n"
            "1. \"support_score\": A float value between 0.0 and 1.0 representing how strongly the evidence snippet supports the claim.\n"
            "   - 1.0: Fully supported (the evidence directly and completely confirms the claim).\n"
            "   - 0.5: Weakly supported (the evidence partially supports the claim, but there are minor details missing, minor discrepancies, or it is only inferred).\n"
            "   - 0.0: Unsupported (the evidence does not support the claim at all, or directly contradicts it).\n"
            "2. \"validation_status\": A string indicating the status. It MUST be exactly one of:\n"
            "   - \"SUPPORTED\": If the support_score is high (e.g., >= 0.7).\n"
            "   - \"WEAK_SUPPORT\": If the support_score is intermediate (e.g., >= 0.3 and < 0.7).\n"
            "   - \"UNSUPPORTED\": If the support_score is low (e.g., < 0.3).\n"
            "3. \"reason\": A reason for your assessment in at most 12 words.\n\n"
            "Rules:\n"
            "- Rely ONLY on the provided evidence snippet. Do not assume or extrapolate.\n"
            "- If the snippet does not contain the fact, it is UNSUPPORTED.\n"
            "- Respond ONLY with a JSON object containing the specified keys.\n\n"
            f"Factual Claim: {claim_text}\n"
            f"Evidence Snippet: {evidence_snippet}\n\n"
            "JSON Output:\n"
        )

        schema = {
            "type": "object",
            "properties": {
                "support_score": { "type": "number" },
                "validation_status": { 
                    "type": "string", 
                    "enum": ["SUPPORTED", "WEAK_SUPPORT", "UNSUPPORTED"] 
                },
                "reason": { "type": "string" }
            },
            "required": ["support_score", "validation_status", "reason"]
        }

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": ollama_format(schema),
            "options": ollama_options(max_tokens=300),
        }

        max_retries = 3
        backoff_delay = 1.0
        timeout = httpx.Timeout(180.0)

        for attempt in range(max_retries):
            try:
                logger.info(
                    f"Validating claim '{claim_text[:30]}...' (attempt {attempt + 1}/{max_retries})"
                )
                async with httpx.AsyncClient() as client:
                    response = await post_generate(client, f"{self.api_url}/api/generate", payload, timeout, attempt)
                    response.raise_for_status()
                    
                    data = response.json()
                    llm_response = data.get("response", "").strip()
                    
                    if not llm_response:
                        raise ClaimValidatorError("Ollama returned an empty response.")
                    
                    # Capture native Ollama metrics
                    self.last_llm_metrics.append(
                        LLMCallMetrics.from_ollama_response(
                            data,
                            model_name=self.model_name,
                            stage="validation",
                            prompt_chars=len(prompt),
                            response_chars=len(llm_response),
                            retries=attempt,
                        )
                    )
                    
                    try:
                        parsed = json.loads(llm_response)
                    except json.JSONDecodeError as e:
                        raise ClaimValidatorError(f"Malformed JSON in Ollama response: {e}. Raw: {llm_response}")

                    # Validate model output fields
                    if not isinstance(parsed, dict):
                        raise ClaimValidatorError(f"Response is not a JSON object. Raw: {llm_response}")

                    support_score = parsed.get("support_score")
                    validation_status = parsed.get("validation_status")
                    reason = parsed.get("reason")

                    if support_score is None or validation_status is None or reason is None:
                        raise ClaimValidatorError(f"Missing required fields. Raw: {llm_response}")

                    try:
                        support_score = float(support_score)
                    except (ValueError, TypeError):
                        raise ClaimValidatorError(f"support_score is not a valid number: {support_score}")

                    if not (0.0 <= support_score <= 1.0):
                        raise ClaimValidatorError(f"support_score must be between 0.0 and 1.0: {support_score}")

                    if validation_status not in ["SUPPORTED", "WEAK_SUPPORT", "UNSUPPORTED"]:
                        raise ClaimValidatorError(f"Invalid validation_status: {validation_status}")

                    if not isinstance(reason, str) or not reason.strip():
                        raise ClaimValidatorError("reason must be a non-empty string.")

                    return _apply_numeric_check(claim_text, evidence_snippet, {
                        "support_score": support_score,
                        "validation_status": validation_status,
                        "reason": reason.strip()
                    })

            except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.RequestError) as e:
                logger.warning(
                    f"Ollama claim validation HTTP error on attempt {attempt + 1}: {e}. "
                    f"Retrying in {backoff_delay}s..."
                )
                if attempt == max_retries - 1:
                    raise ClaimValidatorError(f"Ollama claim validation failed after {max_retries} attempts: {e}")
                await asyncio.sleep(backoff_delay)
                backoff_delay *= 2

            except ClaimValidatorError as e:
                logger.warning(
                    f"Claim validation check failed on attempt {attempt + 1}: {e}. "
                    f"Retrying in {backoff_delay}s..."
                )
                if attempt == max_retries - 1:
                    raise ClaimValidatorError(f"Validation failed after {max_retries} attempts: {e}")
                await asyncio.sleep(backoff_delay)
                backoff_delay *= 2

            except Exception as e:
                logger.error(f"Unexpected error in ClaimValidator: {e}")
                raise ClaimValidatorError(f"Claim validation failed: {e}")

        # Fallback
        raise ClaimValidatorError("Claim validation failed.")

    async def validate_claims_batch(
        self, items: Sequence[Tuple[str, str]], batch_size: Optional[int] = None, concurrency: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Validate many (claim_text, evidence_snippet) pairs with one LLM call per batch, running up
        to `concurrency` batches at once (LLM_CONCURRENCY by default).
        Returns one result per input, in order. Claims the model skipped in a batch are
        validated individually, and a claim whose validation fails is marked UNSUPPORTED.
        """
        batch_size = batch_size or settings.VALIDATION_BATCH_SIZE
        slots = asyncio.Semaphore(max(1, concurrency or settings.LLM_CONCURRENCY))

        async def run_batch(batch: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
            async with slots:
                try:
                    graded = await self._validate_batch(batch)
                except ClaimValidatorError as e:
                    logger.warning(f"Batch validation failed, validating claims one by one: {e}")
                    graded = {}
                out = []
                for idx, (claim_text, evidence) in enumerate(batch):
                    result = graded.get(idx)
                    if result is None:
                        try:
                            result = await self.validate_claim(claim_text, evidence)
                        except ClaimValidatorError as e:
                            result = {"support_score": 0.0, "validation_status": "UNSUPPORTED", "reason": f"Validation failed: {e}"}
                    out.append(_apply_numeric_check(claim_text, evidence, result))
                return out

        batches = [list(items[i:i + batch_size]) for i in range(0, len(items), batch_size)]
        per_batch = await asyncio.gather(*(run_batch(b) for b in batches))
        return [result for batch_results in per_batch for result in batch_results]

    async def _validate_batch(self, batch: List[Tuple[str, str]]) -> Dict[int, Dict[str, Any]]:
        listing = "\n\n".join(
            f"[{i}] Claim: {claim}\n    Evidence: {evidence}" for i, (claim, evidence) in enumerate(batch)
        )
        prompt = (
            "You are an expert fact-checking assistant. For each numbered item below, judge whether the "
            "evidence snippet supports the claim.\n\n"
            "For every item return:\n"
            "- \"index\": the item number.\n"
            "- \"support_score\": 1.0 if the evidence directly and completely states the claim, about 0.5 if it "
            "only partly supports it or needs inference, 0.0 if it does not support or contradicts it.\n"
            "- \"validation_status\": \"SUPPORTED\" (score >= 0.7), \"WEAK_SUPPORT\" (0.3 to 0.7) or "
            "\"UNSUPPORTED\" (below 0.3).\n"
            "- \"reason\": at most 12 words.\n\n"
            "Rules:\n"
            "- Judge each item ONLY by its own evidence snippet. Do not use outside knowledge.\n"
            "- Numbers, names and dates in the claim must match the evidence exactly to be SUPPORTED.\n\n"
            f"Items:\n\n{listing}\n\n"
            "Respond ONLY with a JSON object of the form {\"results\": [...]} with one entry per item.\n"
        )
        schema = {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "maxItems": 12,
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "support_score": {"type": "number"},
                            "validation_status": {"type": "string", "enum": ["SUPPORTED", "WEAK_SUPPORT", "UNSUPPORTED"]},
                            "reason": {"type": "string"},
                        },
                        "required": ["index", "support_score", "validation_status", "reason"],
                    },
                }
            },
            "required": ["results"],
        }
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": ollama_format(schema),
            "options": ollama_options(max_tokens=1500),
        }
        try:
            async with httpx.AsyncClient() as client:
                response = await post_generate(client, f"{self.api_url}/api/generate", payload, httpx.Timeout(300.0), 0)
                response.raise_for_status()
                data = response.json()
        except (httpx.HTTPError, ValueError) as e:
            raise ClaimValidatorError(f"Ollama batch validation request failed: {e}")

        llm_response = data.get("response", "").strip()
        self.last_llm_metrics.append(
            LLMCallMetrics.from_ollama_response(
                data,
                model_name=self.model_name,
                stage="validation",
                prompt_chars=len(prompt),
                response_chars=len(llm_response),
            )
        )
        try:
            parsed = json.loads(llm_response)
        except json.JSONDecodeError as e:
            raise ClaimValidatorError(f"Malformed JSON in batch validation response: {e}")

        graded: Dict[int, Dict[str, Any]] = {}
        for item in parsed.get("results", []) if isinstance(parsed, dict) else []:
            try:
                idx = int(item["index"])
                score = min(max(float(item["support_score"]), 0.0), 1.0)
                status = item["validation_status"]
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= idx < len(batch) and status in ("SUPPORTED", "WEAK_SUPPORT", "UNSUPPORTED"):
                graded[idx] = {
                    "support_score": score,
                    "validation_status": status,
                    "reason": str(item.get("reason") or "").strip() or "No reason given.",
                }
        return graded
