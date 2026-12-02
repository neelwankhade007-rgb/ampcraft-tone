
import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-120b"
    )

    DATA_DIR = BASE_DIR / "data"

    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "BAAI/bge-small-en-v1.5"
    )
    VECTOR_STORE_DIR = DATA_DIR / "vector_store"
    KEYWORD_STORE_PATH = DATA_DIR / "keyword_store.db"
    HF_CACHE_DIR = Path(
        os.getenv("HF_HOME", str(DATA_DIR / "cache" / "huggingface"))
    )

    @classmethod
    def validate(cls):
        if not cls.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is missing from .env"
            )
