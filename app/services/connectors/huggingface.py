import logging
import re
from typing import List, Optional

import httpx

from app.models.search import SearchCandidate
from app.services.connectors.base import ThrottledConnector
from app.services.connectors.keywords import keywords

logger = logging.getLogger(__name__)

# Kinds of model as people write them. The Hub only matches model names, so a search for the kind needs its tag
_TASKS = {
    "text to speech": "text-to-speech", "tts": "text-to-speech", "speech synthesis": "text-to-speech",
    "speech recognition": "automatic-speech-recognition", "speech to text": "automatic-speech-recognition",
    "asr": "automatic-speech-recognition", "text to image": "text-to-image", "image generation": "text-to-image",
    "text to video": "text-to-video", "video generation": "text-to-video", "object detection": "object-detection",
    "image classification": "image-classification", "image segmentation": "image-segmentation",
    "machine translation": "translation", "text classification": "text-classification", "reranker": "text-ranking",
    "sentence embedding": "sentence-similarity", "text embedding": "feature-extraction",
}


def _task_in(query: str) -> Optional[str]:
    words = f" {' '.join(re.findall(r'[a-z0-9]+', query.lower()))} "
    return next((tag for name, tag in _TASKS.items() if f" {name} " in words or f" {name}s " in words), None)


class HuggingFaceConnector(ThrottledConnector):
    """
    Searches the public Hugging Face Hub API for models.
    Useful for ML/AI benchmark queries without hitting web bot blocks.
    """

    min_interval: float = 1.0

    def __init__(self, token: str = "", api_url: str = "https://huggingface.co/api", transport=None):
        self._transport = transport
        self.token = token.strip()
        self.api_url = api_url.rstrip("/")

    @property
    def name(self) -> str:
        return "HuggingFaceConnector"

    @property
    def source(self) -> str:
        return "huggingface"

    async def search(
        self, query: str, limit: int = 10, filters: Optional[dict] = None, timeout: float = 15.0
    ) -> List[SearchCandidate]:
        task = _task_in(query or "")
        if task:
            return self._candidates(await self._models({"pipeline_tag": task}, limit, timeout), query)
        # Model names hold two or three words at most, so a longer search is tried again with fewer
        for count in (3, 2):
            words = " ".join(keywords(query or "", count))
            items = await self._models({"search": words}, limit, timeout) if words else []
            if items:
                return self._candidates(items, query)
        return []

    async def _models(self, search: dict, limit: int, timeout: float) -> list:
        await self._throttle()
        params = {
            **search,
            "sort": "downloads",
            "direction": "-1",
            "limit": min(max(1, limit), 25),
        }
        headers = {"User-Agent": "ResearchOS/1.0"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(timeout), transport=self._transport) as client:
                response = await client.get(f"{self.api_url}/models", params=params, headers=headers)
                response.raise_for_status()
                items = response.json()
        except Exception as e:
            logger.warning(f"Hugging Face search failed for {search}: {e}")
            return []

        return items if isinstance(items, list) else []

    def _candidates(self, items: list, query: str) -> List[SearchCandidate]:
        candidates: List[SearchCandidate] = []
        for idx, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                continue
            model_id = (item.get("id") or item.get("modelId") or "").strip()
            if not model_id:
                continue
            url = f"https://huggingface.co/{model_id}"
            task = item.get("pipeline_tag") or ""
            downloads = item.get("downloads", 0) or 0
            likes = item.get("likes", 0) or 0
            tags = [t for t in (item.get("tags") or []) if isinstance(t, str)][:8]
            snippet_parts = [f"Hugging Face model {model_id}"]
            if task:
                snippet_parts.append(f"task: {task}")
            snippet_parts.append(f"downloads: {downloads:,}, likes: {likes:,}")
            if tags:
                snippet_parts.append(f"tags: {', '.join(tags)}")
            metadata = {
                "engine": "huggingface",
                "engines": ["huggingface"],
                "category": "general",
                "downloads": downloads,
                "likes": likes,
            }
            modified = item.get("lastModified") or item.get("createdAt")
            if isinstance(modified, str) and modified[:4].isdigit():
                metadata["year"] = modified[:4]

            candidates.append(
                SearchCandidate(
                    url=url,
                    title=model_id,
                    snippet=". ".join(snippet_parts),
                    source=self.source,
                    connector=self.name,
                    generated_query=query,
                    rank=idx,
                    source_metadata=metadata,
                )
            )
        return candidates
