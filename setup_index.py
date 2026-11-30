"""Crea el índice Serverless si no existe y comprueba que su dimensión sea la correcta."""
import time

from pinecone import Pinecone, ServerlessSpec

from config import CLOUD, EMBEDDING_DIM, INDEX_NAME, METRIC, PINECONE_API_KEY, REGION


def _is_ready(pc: Pinecone) -> bool:
    status = pc.describe_index(INDEX_NAME).status
    return bool(status["ready"] if isinstance(status, dict) else status.ready)


def ensure_index(pc: Pinecone | None = None):
    """Devuelve un cliente del índice, creándolo antes si hace falta."""
    pc = pc or Pinecone(api_key=PINECONE_API_KEY)

    if pc.has_index(INDEX_NAME):
        description = pc.describe_index(INDEX_NAME)
        if description.dimension != EMBEDDING_DIM:
            raise SystemExit(
                f"El índice '{INDEX_NAME}' tiene dimensión {description.dimension}, pero el modelo "
                f"de embeddings genera {EMBEDDING_DIM}. Usa otro INDEX_NAME o borra el índice."
            )
        print(f"El índice '{INDEX_NAME}' ya existe ({description.dimension} dim, {description.metric}).")
    else:
        print(f"Creando índice Serverless '{INDEX_NAME}' ({EMBEDDING_DIM} dim, {METRIC}, {CLOUD}/{REGION})...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIM,
            metric=METRIC,
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )

    while not _is_ready(pc):
        time.sleep(2)
    return pc.Index(INDEX_NAME)


if __name__ == "__main__":
    index = ensure_index()
    print("Índice listo:", index.describe_index_stats())
