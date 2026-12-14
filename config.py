"""Project configuration loaded from environment variables (.env)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_PROMPT_VERSION = "v1"
DATA_DIR = BASE_DIR / "data"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
PROMPTS_DIR = BASE_DIR / "prompts"
CHROMA_COLLECTION_NAME = "college_assistant"


@dataclass(frozen=True)
class Settings:
    """Application settings read from the environment."""

    google_api_key: str
    gemini_model: str
    gemini_embedding_model: str
    prompt_version: str
    data_dir: Path
    chroma_db_dir: Path
    prompts_dir: Path
    chroma_collection_name: str


def get_settings() -> Settings:
    """Load and return project settings from .env / environment variables."""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    prompt_version = os.getenv("PROMPT_VERSION", DEFAULT_PROMPT_VERSION)
    return Settings(
        google_api_key=api_key.strip(),
        gemini_model=model_name.strip() or DEFAULT_GEMINI_MODEL,
        gemini_embedding_model=embedding_model.strip() or DEFAULT_EMBEDDING_MODEL,
        prompt_version=prompt_version.strip() or DEFAULT_PROMPT_VERSION,
        data_dir=DATA_DIR,
        chroma_db_dir=CHROMA_DB_DIR,
        prompts_dir=PROMPTS_DIR,
        chroma_collection_name=CHROMA_COLLECTION_NAME,
    )
