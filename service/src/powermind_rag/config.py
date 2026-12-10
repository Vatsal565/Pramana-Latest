"""All runtime settings, read once from the environment (.env supported).

Local (Ollama): embeddings, OCR, CRAG grading, query rewriting, answer generation.
Remote (API):   page-image VLM only: NVIDIA Nemotron VL, Gemini as fallback.
Vector store:   Pinecone (dense). BM25 + keyword search run locally.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[3]


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip().strip('"')


def _flag(name: str, default: bool) -> bool:
    value = _env(name)
    if not value:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _path(name: str, default: str) -> Path:
    path = Path(_env(name, default)).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _gemini_keys() -> tuple[str, ...]:
    names = ["GEMINI_API_KEY", "GOOGLE_API_KEY"] + [f"GEMINI_API_KEY_{i}" for i in range(1, 7)]
    return tuple(dict.fromkeys(key for key in (_env(n) for n in names) if key))


@dataclass(frozen=True)
class Settings:
    storage_dir: Path = REPO_ROOT / "service" / "storage"
    data_dir: Path = REPO_ROOT / "service" / "data"  # sample PDFs ingested from the CLI

    # Ollama (local)
    ollama_url: str = "http://localhost:11434"
    embedding_model: str = "qwen3-embedding:0.6b"
    llm_model: str = "qwen3:4b-instruct"
    ocr_model: str = "glm-ocr"
    ollama_timeout_seconds: int = 300

    # Page-image VLM (API)
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_vlm_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    gemini_api_keys: tuple[str, ...] = field(default_factory=tuple)
    gemini_vlm_model: str = "gemini-2.5-flash"

    # Pinecone
    pinecone_api_key: str = ""
    pinecone_index: str = "pramana-chunks"
    pinecone_namespace: str = "default"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # Retrieval / CRAG
    retriever_top_k: int = 12  # per retriever (BM25, keyword, dense)
    final_top_k: int = 8  # after RRF, sent to the grader
    rrf_k: int = 60
    relevance_threshold: float = 0.5  # a chunk this relevant is passed to the answer model
    answer_threshold: float = 0.9  # ...but only if at least one chunk scores this high (states the answer)
    enable_lettuce: bool = True
    lettuce_model: str = "KRLabsOrg/lettucedect-base-modernbert-en-v1"
    lettuce_threshold: float = 0.9

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(REPO_ROOT / ".env")
        return cls(
            storage_dir=_path("PRAMANA_STORAGE_DIR", "service/storage"),
            data_dir=_path("PRAMANA_DATA_DIR", "service/data"),
            ollama_url=_env("OLLAMA_URL", "http://localhost:11434").rstrip("/"),
            embedding_model=_env("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b"),
            llm_model=_env("OLLAMA_LLM_MODEL", "qwen3:4b-instruct"),
            ocr_model=_env("OLLAMA_OCR_MODEL", "glm-ocr"),
            ollama_timeout_seconds=int(_env("OLLAMA_TIMEOUT_SECONDS", "300")),
            nvidia_api_key=_env("NVIDIA_API_KEY") or _env("NVIDIA_KEY"),
            nvidia_base_url=_env("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/"),
            nvidia_vlm_model=_env("NVIDIA_VLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
            gemini_api_keys=_gemini_keys(),
            gemini_vlm_model=_env("GEMINI_VLM_MODEL", "gemini-2.5-flash"),
            pinecone_api_key=_env("PINECONE_API_KEY"),
            pinecone_index=_env("PINECONE_INDEX", "pramana-chunks"),
            pinecone_namespace=_env("PINECONE_NAMESPACE", "default"),
            pinecone_cloud=_env("PINECONE_CLOUD", "aws"),
            pinecone_region=_env("PINECONE_REGION", "us-east-1"),
            retriever_top_k=int(_env("PRAMANA_RETRIEVER_TOP_K", "12")),
            final_top_k=int(_env("PRAMANA_FINAL_TOP_K", "8")),
            relevance_threshold=float(_env("PRAMANA_RELEVANCE_THRESHOLD", "0.5")),
            answer_threshold=float(_env("PRAMANA_ANSWER_THRESHOLD", "0.9")),
            enable_lettuce=_flag("PRAMANA_ENABLE_LETTUCE", True),
            lettuce_model=_env("LETTUCE_MODEL", "KRLabsOrg/lettucedect-base-modernbert-en-v1"),
            lettuce_threshold=float(_env("PRAMANA_LETTUCE_THRESHOLD", "0.9")),
        )
