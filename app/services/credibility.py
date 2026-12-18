import yaml
import logging
from pathlib import Path
from typing import Dict
import urllib.parse

logger = logging.getLogger(__name__)

class CredibilityService:
    def __init__(self, config_path: str = "credibility.yaml"):
        self.config_path = Path(config_path)
        self.domain_scores: Dict[str, float] = {}
        self.default_score = 0.5  # 50% credibility for unknown domains
        self._load_config()

    def _load_config(self):
        try:
            if self.config_path.exists():
                with open(self.config_path, "r", encoding="utf-8") as f:
                    scores = yaml.safe_load(f) or {}
                    # Normalize to 0.0 - 1.0 (assuming yaml has 0-100)
                    for domain, score in scores.items():
                        self.domain_scores[domain.lower()] = float(score) / 100.0
                logger.info(f"Loaded {len(self.domain_scores)} credibility scores.")
            else:
                logger.warning(f"Credibility config not found at {self.config_path}. Using defaults.")
        except Exception as e:
            logger.error(f"Failed to load credibility config: {e}")

    def get_credibility_score(self, url: str) -> float:
        """
        Returns the credibility score for a given URL (0.0 to 1.0).
        Matches exact domain or falls back to parent domains.
        """
        try:
            netloc = urllib.parse.urlparse(url).netloc.lower()
            if not netloc:
                return self.default_score
                
            # Strip port if present
            if ":" in netloc:
                netloc = netloc.split(":")[0]
                
            # Exact match
            if netloc in self.domain_scores:
                return self.domain_scores[netloc]
                
            # Parent domain fallback (e.g. www.nature.com -> nature.com)
            parts = netloc.split(".")
            for i in range(len(parts) - 1):
                parent = ".".join(parts[i:])
                if parent in self.domain_scores:
                    return self.domain_scores[parent]
                    
            # Institutional domains not listed explicitly
            labels = parts
            if labels[-1] in ("gov", "mil") or (len(labels) >= 3 and labels[-2] in ("gov", "gouv", "govt")):
                return 0.9
            if labels[-1] == "edu" or (len(labels) >= 3 and labels[-2] in ("ac", "edu")):
                return 0.85
            if labels[-1] == "int":
                return 0.85

            return self.default_score
        except Exception:
            return self.default_score
