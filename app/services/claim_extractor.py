import hashlib
import json
import logging
import re
import asyncio
import httpx
from typing import List, Tuple
from app.models.claim import ClaimCandidate
from app.models.llm_metrics import LLMCallMetrics
from app.services.ollama_utils import ollama_format, ollama_options, post_generate
from app.utils.text_ranking import best_matching_passage, is_grounded, top_chunks

logger = logging.getLogger(__name__)


class ClaimExtractorError(Exception):
    """Base exception for ClaimExtractor service failures."""
    pass


class ClaimExtractor:
    """
    Service responsible for chunking web page content and extracting factual claims
    using a local Ollama LLM. Includes validation and automatic retry logic.
    """
    def __init__(self, api_url: str, model_name: str):
        self.api_url = api_url.rstrip("/")
        self.model_name = model_name
        self.last_llm_metrics: List[LLMCallMetrics] = []
        # Claims rejected because their evidence was not found in the source text
        self.ungrounded_dropped = 0
        # Claims whose paraphrased evidence was replaced by the matching source sentence
        self.evidence_regrounded = 0

    def chunk_text(self, text: str, max_chunk_size: int = 4000, overlap: int = 300) -> List[Tuple[int, str]]:
        """
        Split a block of text into overlapping chunks of characters.
        Returns a list of tuples containing (chunk_index, chunk_text).
        """
        chunks = []
        if not text:
            return chunks

        headings = [(m.start(), m.group(0)[:200]) for m in re.finditer(r"(?m)^#{1,6}[ \t]+\S.*$", text)]
        heading = ""
        passed = 0
        start = 0
        chunk_index = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + max_chunk_size, text_len)
            chunk = text[start:end]
            # What a table or list is about is often said only in the heading above it
            while passed < len(headings) and headings[passed][0] < start:
                heading = headings[passed][1]
                passed += 1
            if heading and not chunk.lstrip().startswith("#"):
                chunk = f"{heading}\n\n{chunk}"
            chunks.append((chunk_index, chunk))

            # Move forward by non-overlapping size
            start += (max_chunk_size - overlap)
            if start >= text_len or end == text_len:
                break
            chunk_index += 1

        return chunks

    def compute_hash(self, text: str) -> str:
        """
        Helper method to compute the SHA-256 hash of a text block.
        """
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    async def extract_claims(
        self,
        page_content: str,
        source_url: str,
        research_question: str = None,
        max_chunks: int = 8,
        focus: str = None,
    ) -> List[Tuple[ClaimCandidate, int, str]]:
        """
        Chunk text and extract factual claims from each chunk using Ollama.
        Only the max_chunks chunks most relevant to `focus` (default: the research question)
        are processed, and claims whose evidence does not appear in the chunk are dropped.
        Returns a list of tuples containing:
          - ClaimCandidate: validated claim text, snippet, confidence
          - chunk_index: index of the source chunk
          - chunk_hash: SHA-256 hash of the source chunk
        """
        if not page_content.strip():
            logger.warning(f"Empty page content received for URL: {source_url}. Skipping extraction.")
            return []

        chunks = top_chunks(self.chunk_text(page_content), focus or research_question or "", max_chunks)
        all_candidates: List[Tuple[ClaimCandidate, int, str]] = []
        failures: List[str] = []

        for chunk_index, chunk_text in chunks:
            chunk_hash = self.compute_hash(chunk_text)

            # Extract claims from this chunk; one bad chunk should not discard the whole page
            try:
                candidates = await self._extract_chunk_claims(chunk_text, chunk_index, source_url, research_question)
            except ClaimExtractorError as e:
                logger.warning(f"Skipping chunk {chunk_index} of {source_url}: {e}")
                failures.append(str(e))
                continue
            for candidate in candidates:
                # Small models often paraphrase the "verbatim" quote, sometimes changing details.
                # Swap a near-miss quote for the real source sentence so validation judges the
                # claim against what the source actually says; drop quotes with no close match.
                if not is_grounded(candidate.evidence_snippet, chunk_text):
                    passage, overlap = best_matching_passage(candidate.evidence_snippet, chunk_text)
                    if overlap < 0.6:
                        self.ungrounded_dropped += 1
                        logger.info(f"Dropping claim with evidence not found in source: {candidate.evidence_snippet[:80]!r}")
                        continue
                    self.evidence_regrounded += 1
                    candidate.evidence_snippet = passage
                all_candidates.append((candidate, chunk_index, chunk_hash))

        if chunks and len(failures) == len(chunks):
            raise ClaimExtractorError(f"Claim extraction failed for every chunk of {source_url}: {failures[-1]}")

        return all_candidates

    async def _extract_chunk_claims(self, chunk_text: str, chunk_index: int, source_url: str, research_question: str = None) -> List[ClaimCandidate]:
        """
        Execute Ollama request for a single chunk of text with retries.
        """
        if research_question:
            focus = (
                f"Research Question: {research_question}\n\n"
                "Extract ONLY factual claims from the text that help answer the research question above. "
                "Skip claims that are unrelated to the question.\n\n"
            )
        else:
            focus = "Extract the factual claims stated in the text.\n\n"

        prompt = (
            "You are an expert information extraction assistant.\n"
            f"{focus}"
            "For each claim, provide:\n"
            "1. \"claim_text\": A clear, self-contained statement of the claim. Name the subject explicitly "
            "(write \"GPT-4 scores 86.4% on MMLU\", not \"It scores 86.4%\").\n"
            "2. \"evidence_snippet\": The exact sentence from the text that supports the claim, copied verbatim.\n"
            "3. \"confidence_score\": A number between 0.0 and 1.0 for how directly the snippet states the claim.\n\n"
            "Rules:\n"
            "- Prefer specific claims: numbers, results, methods, definitions, comparisons, dates.\n"
            "- Do NOT include opinions, marketing language, or speculation.\n"
            "- Do NOT infer facts that are not explicitly present in the text.\n"
            "- Ignore navigation menus, cookie notices, and other page boilerplate.\n"
            "- Keep each claim under 30 words.\n"
            "- Return at most 8 claims, the most important first. Return an empty list if the text contains no relevant claims.\n\n"
            "Respond ONLY with a JSON object of the form:\n"
            "{\n"
            "  \"claims\": [\n"
            "    {\n"
            "      \"claim_text\": \"Vector databases store embeddings for fast similarity search.\",\n"
            "      \"evidence_snippet\": \"Vector databases are designed to store and query high-dimensional vector embeddings, enabling fast similarity search.\",\n"
            "      \"confidence_score\": 0.95\n"
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"Source Text:\n{chunk_text}\n\n"
            "JSON Output:\n"
        )

        # Enforce structured JSON schema to guarantee key existence
        schema = {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "maxItems": 8,
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim_text": { "type": "string" },
                            "evidence_snippet": { "type": "string" },
                            "confidence_score": { "type": "number" }
                        },
                        "required": ["claim_text", "evidence_snippet", "confidence_score"]
                    }
                }
            },
            "required": ["claims"]
        }

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": ollama_format(schema),
            "options": ollama_options(max_tokens=1400),
        }

        max_retries = 3
        backoff_delay = 1.0
        timeout = httpx.Timeout(180.0)

        for attempt in range(max_retries):
            try:
                logger.info(
                    f"Extracting claims from chunk {chunk_index} of {source_url} (attempt {attempt + 1}/{max_retries})"
                )
                async with httpx.AsyncClient() as client:
                    response = await post_generate(client, f"{self.api_url}/api/generate", payload, timeout, attempt)
                    response.raise_for_status()
                    
                    data = response.json()
                    llm_response = data.get("response", "").strip()
                    
                    if not llm_response:
                        raise ClaimExtractorError("Ollama returned an empty response.")
                    
                    # Capture native Ollama metrics
                    self.last_llm_metrics.append(
                        LLMCallMetrics.from_ollama_response(
                            data,
                            model_name=self.model_name,
                            stage="claim_extraction",
                            prompt_chars=len(prompt),
                            response_chars=len(llm_response),
                            retries=attempt,
                        )
                    )
                    
                    # Parse JSON output
                    try:
                        parsed = json.loads(llm_response)
                    except json.JSONDecodeError as e:
                        raise ClaimExtractorError(f"Malformed JSON in Ollama response: {e}. Raw: {llm_response}")
                    
                    # Retrieve the claims list
                    claims_list = []
                    if isinstance(parsed, dict) and "claims" in parsed:
                        claims_list = parsed["claims"]
                    elif isinstance(parsed, list):
                        claims_list = parsed
                    else:
                        raise ClaimExtractorError(f"Unexpected JSON structure. Raw: {llm_response}")
                    
                    if not isinstance(claims_list, list):
                        raise ClaimExtractorError(f"Claims field is not a list. Raw: {llm_response}")
                    
                    # Validate claims list using ClaimCandidate Pydantic model
                    valid_candidates = []
                    for item in claims_list:
                        if not isinstance(item, dict):
                            continue
                        
                        # Silently skip empty placeholders generated by the LLM
                        if not item.get("claim_text") or not item.get("evidence_snippet"):
                            continue
                            
                        try:
                            candidate = ClaimCandidate(**item)
                            valid_candidates.append(candidate)
                        except Exception as e:
                            logger.warning(
                                f"Skipping invalid claim candidate {item} on {source_url} due to validation error: {e}"
                            )
                    
                    return valid_candidates

            except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.RequestError) as e:
                logger.warning(
                    f"Ollama claim extraction failed for chunk {chunk_index} of {source_url} (attempt {attempt + 1}): {e}. "
                    f"Retrying in {backoff_delay}s..."
                )
                if attempt == max_retries - 1:
                    raise ClaimExtractorError(f"Ollama claim extraction failed after {max_retries} attempts: {e}")
                await asyncio.sleep(backoff_delay)
                backoff_delay *= 2
                
            except ClaimExtractorError as e:
                logger.warning(
                    f"Claim extraction validation failed on attempt {attempt + 1}: {e}. "
                    f"Retrying in {backoff_delay}s..."
                )
                if attempt == max_retries - 1:
                    raise ClaimExtractorError(f"Validation failed after {max_retries} attempts: {e}")
                await asyncio.sleep(backoff_delay)
                backoff_delay *= 2
                
            except Exception as e:
                logger.error(f"Unexpected error in ClaimExtractor for chunk {chunk_index} of {source_url}: {e}")
                raise ClaimExtractorError(f"Claim extraction failed: {e}")

        return []
