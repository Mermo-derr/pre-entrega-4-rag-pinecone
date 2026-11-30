"""Recuperador híbrido: búsqueda vectorial en Pinecone + BM25, combinadas con EnsembleRetriever.

Uso:
    python rag_system.py "¿Cómo configuro CORS?"
    python rag_system.py "¿Cómo configuro CORS?" --modo bm25
"""
import argparse
import re
import unicodedata
import warnings
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone

with warnings.catch_warnings():  # langchain-community avisa de su retirada al importarse
    warnings.simplefilter("ignore", DeprecationWarning)
    from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from config import (EMBEDDING_MODEL, INDEX_NAME, NAMESPACE, OPENAI_API_KEY,
                    PINECONE_API_KEY, TOP_K, WEIGHTS)

MODES = ("hybrid", "vector", "bm25")

_STOPWORDS = set(
    "a al algo como con cual de del donde e el en es esta este esto la las lo los mas me mi "
    "o para pero por que se si sin sobre su sus te tu un una uno unos y ya yo puedo hago debo "
    "cuando quiero tengo hay ser son".split()
)


def tokenize(text: str) -> List[str]:
    """Minúsculas, sin tildes y sin stopwords: así "función" y "funcion" coinciden en BM25."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return [t for t in re.findall(r"\w+", text) if t not in _STOPWORDS and len(t) > 1]


def _to_document(vector_id: str, metadata: Dict[str, Any], score: Optional[float] = None) -> Document:
    metadata = dict(metadata)
    text = metadata.pop("text", "")
    if score is not None:
        metadata["score"] = score
    return Document(id=vector_id, page_content=text, metadata=metadata)


class PineconeRetriever(BaseRetriever):
    """Retriever de LangChain sobre el SDK nativo de Pinecone.

    Se usa en lugar de langchain-pinecone porque esa integración no instala en Python 3.14.
    """

    index: Any
    embeddings: Any
    namespace: str
    k: int = TOP_K
    filter: Optional[Dict[str, Any]] = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        response = self.index.query(
            vector=self.embeddings.embed_query(query),
            top_k=self.k,
            namespace=self.namespace,
            filter=self.filter,
            include_metadata=True,
        )
        return [_to_document(m.id, m.metadata, m.score) for m in response.matches]


class RAGSystem:
    """Encapsula el EnsembleRetriever (vectorial + BM25) y devuelve los top-k documentos."""

    def __init__(self, k: int = TOP_K, weights=WEIGHTS, category: Optional[str] = None):
        self.k = k
        self.index = Pinecone(api_key=PINECONE_API_KEY).Index(INDEX_NAME)
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=OPENAI_API_KEY)
        metadata_filter = {"category": {"$eq": category}} if category else None

        self.vector_retriever = PineconeRetriever(
            index=self.index, embeddings=embeddings, namespace=NAMESPACE, k=k, filter=metadata_filter,
        )

        corpus = self._load_corpus_from_pinecone()
        if category:
            corpus = [d for d in corpus if d.metadata.get("category") == category]
        if not corpus:
            raise SystemExit(f"El namespace '{NAMESPACE}' está vacío: ejecuta primero `python ingest.py`.")
        self.bm25_retriever = BM25Retriever.from_documents(corpus, preprocess_func=tokenize, k=k)

        self.ensemble = EnsembleRetriever(
            retrievers=[self.vector_retriever, self.bm25_retriever],
            weights=list(weights),
            id_key="chunk_id",  # deduplica por chunk, no por texto
        )

    def _load_corpus_from_pinecone(self) -> List[Document]:
        """Construye el corpus de BM25 con el texto guardado en la metadata de Pinecone.

        Así el índice es la única fuente de verdad y no hace falta tener los documentos en local.
        """
        corpus = []
        for page in self.index.list(namespace=NAMESPACE):  # páginas de hasta 100 ids
            ids = [item if isinstance(item, str) else item.id for item in page]
            fetched = self.index.fetch(ids=ids, namespace=NAMESPACE)
            corpus.extend(_to_document(vid, v.metadata) for vid, v in fetched.vectors.items())
        return sorted(corpus, key=lambda d: d.id)

    def retrieve(self, query: str, mode: str = "hybrid") -> List[Document]:
        retriever = {
            "hybrid": self.ensemble,
            "vector": self.vector_retriever,
            "bm25": self.bm25_retriever,
        }[mode]
        return retriever.invoke(query)[: self.k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pregunta")
    parser.add_argument("--modo", choices=MODES, default="hybrid")
    parser.add_argument("--categoria", help="filtra por la etiqueta de categoría de la metadata")
    args = parser.parse_args()

    rag = RAGSystem(category=args.categoria)
    for pos, doc in enumerate(rag.retrieve(args.pregunta, mode=args.modo), start=1):
        m = doc.metadata
        print(f"{pos}. {m['source']} > {m['section']}  [{m['category']}]  ({m['chunk_id']})")
        print("   " + doc.page_content[:160].replace("\n", " ") + "...")
