from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    openai_model: str
    openai_model_scan: str
    openai_model_research: str
    openai_model_handicap: str
    openai_model_deep: str
    use_deep_model_for_large_edges: bool
    data_dir: Path
    prompts_dir: Path
    daily_max_matches: int
    daily_min_edge: float
    daily_min_ev: float
    daily_min_confidence: float
    daily_skip_existing: bool
    daily_require_confirmed_odds: bool
    daily_default_leagues: str

    def require_openai_api_key(self) -> str:
        if not self.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is missing. Create a .env file from .env.example "
                "and set OPENAI_API_KEY before running the handicapper."
            )
        return self.openai_api_key


def get_settings() -> Settings:
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_model=openai_model,
        openai_model_scan=os.getenv("OPENAI_MODEL_SCAN", "gpt-5.4-mini"),
        openai_model_research=os.getenv("OPENAI_MODEL_RESEARCH", "gpt-5.4-mini"),
        openai_model_handicap=os.getenv("OPENAI_MODEL_HANDICAP", "gpt-5.4-mini"),
        openai_model_deep=os.getenv("OPENAI_MODEL_DEEP", "gpt-5.5"),
        use_deep_model_for_large_edges=os.getenv("USE_DEEP_MODEL_FOR_LARGE_EDGES", "false").lower()
        in {"1", "true", "yes", "on"},
        data_dir=Path(os.getenv("DATA_DIR", "data")),
        prompts_dir=Path(os.getenv("PROMPTS_DIR", "prompts")),
        daily_max_matches=int(os.getenv("DAILY_MAX_MATCHES", "20")),
        daily_min_edge=float(os.getenv("DAILY_MIN_EDGE", "0.025")),
        daily_min_ev=float(os.getenv("DAILY_MIN_EV", "0.01")),
        daily_min_confidence=float(os.getenv("DAILY_MIN_CONFIDENCE", "0.50")),
        daily_skip_existing=os.getenv("DAILY_SKIP_EXISTING", "true").lower() in {"1", "true", "yes", "on"},
        daily_require_confirmed_odds=os.getenv("DAILY_REQUIRE_CONFIRMED_ODDS", "true").lower()
        in {"1", "true", "yes", "on"},
        daily_default_leagues=os.getenv("DAILY_DEFAULT_LEAGUES", "core"),
    )
