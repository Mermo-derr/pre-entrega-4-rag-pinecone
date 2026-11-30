"""Pipeline de ingesta: Markdown -> chunks -> embeddings -> Pinecone (por lotes y con namespace).

Uso:
    python ingest.py            # inserta o actualiza (los ids son estables)
    python ingest.py --reset    # vacía antes el namespace (elimina chunks de documentos borrados)
"""
import argparse
import time

from langchain_openai import OpenAIEmbeddings

from config import EMBEDDING_DIM, EMBEDDING_MODEL, NAMESPACE, OPENAI_API_KEY, UPSERT_BATCH_SIZE
from documents import load_chunks
from setup_index import ensure_index


def to_vector(chunk, values):
    # Pinecone solo acepta metadatos planos: str, número, bool o lista de str.
    # El texto va en la metadata para no necesitar otra base de datos al recuperar.
    return {
        "id": chunk.id,
        "values": values,
        "metadata": {**chunk.metadata, "text": chunk.page_content},
    }


def ingest(reset: bool = False) -> int:
    index = ensure_index()

    if reset and NAMESPACE in index.describe_index_stats().namespaces:
        index.delete(delete_all=True, namespace=NAMESPACE)
        print(f"Namespace '{NAMESPACE}' vaciado.")

    chunks = load_chunks()
    print(f"{len(chunks)} chunks de {len({c.metadata['source'] for c in chunks})} documentos.")

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=OPENAI_API_KEY)
    total = 0
    for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
        batch = chunks[start:start + UPSERT_BATCH_SIZE]
        values = embeddings.embed_documents([c.page_content for c in batch])
        if len(values[0]) != EMBEDDING_DIM:
            raise SystemExit(f"El modelo devolvió {len(values[0])} dimensiones, se esperaban {EMBEDDING_DIM}.")

        response = index.upsert(vectors=[to_vector(c, v) for c, v in zip(batch, values)], namespace=NAMESPACE)
        total += response.upserted_count
        print(f"  lote {start // UPSERT_BATCH_SIZE + 1}: {response.upserted_count} vectores")

    print(f"Total insertado: {total} vectores en el namespace '{NAMESPACE}'.")

    # El recuento del índice es eventualmente consistente: puede tardar unos segundos.
    for _ in range(15):
        count = getattr(index.describe_index_stats().namespaces.get(NAMESPACE), "vector_count", 0)
        if count >= len(chunks):
            break
        time.sleep(2)
    print(f"Vectores visibles en el namespace: {count}")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="vacía el namespace antes de insertar")
    ingest(reset=parser.parse_args().reset)
