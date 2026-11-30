import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise SystemExit(f"Falta la variable {name} en .env (ver .env.example)")
    return value


# --- Credenciales e índice ---
PINECONE_API_KEY = _require("PINECONE_API_KEY")
OPENAI_API_KEY = _require("OPENAI_API_KEY")
INDEX_NAME = _require("INDEX_NAME")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "fastapi-docs-es")

# --- Índice Serverless ---
CLOUD = "aws"
REGION = "us-east-1"  # única región disponible en el plan gratuito
METRIC = "cosine"

# --- Embeddings ---
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536  # debe coincidir con la dimensión del índice

# --- Ingesta ---
DOCS_DIR = BASE_DIR / "data" / "docs"
CHUNK_SIZE = 800      # tokens (cl100k_base); la media real queda en ~550
CHUNK_OVERLAP = 100   # tokens
UPSERT_BATCH_SIZE = 50  # 1536 floats + ~3 KB de texto por vector: lejos del límite de 2 MB por petición

# Etiqueta de categoría de cada documento (se guarda en la metadata).
CATEGORIES = {
    "first-steps.md": "fundamentos",
    "path-params.md": "fundamentos",
    "query-params.md": "fundamentos",
    "body.md": "fundamentos",
    "query-params-str-validations.md": "validacion",
    "path-params-numeric-validations.md": "validacion",
    "response-model.md": "validacion",
    "handling-errors.md": "validacion",
    "security-oauth2-jwt.md": "seguridad",
    "cors.md": "seguridad",
    "dependencies.md": "arquitectura",
    "middleware.md": "arquitectura",
    "background-tasks.md": "arquitectura",
    "bigger-applications.md": "arquitectura",
    "sql-databases.md": "datos-y-pruebas",
    "request-files.md": "datos-y-pruebas",
    "testing.md": "datos-y-pruebas",
}

# --- Recuperación ---
TOP_K = 5
WEIGHTS = (0.5, 0.5)  # (vectorial, BM25) en el EnsembleRetriever
