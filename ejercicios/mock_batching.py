import asyncio
import uuid
from datetime import datetime
from typing import List, Dict, Any

# Mock del índice de Pinecone para testing
class MockPineconeIndex:
    async def upsert(self, vectors: List[Dict]):
        # Simula la inserción en la base de datos
        print(len(vectors))
        return {"upserted_count": len(vectors)}

    async def query(self, vector: List[float], top_k: int, filter: Dict = None):
        # Simula una consulta con filtro
        return {"matches": []}

class IngestionPipeline:
    def __init__(self, index: MockPineconeIndex):
        self.index = index

    def create_metadata(self, doc_text: str, category: str, author: str) -> Dict[str, Any]:
        return {
            "category": category,
            "author": author,
            "ingested_at": datetime.now().isoformat(),
            "char_count": len(doc_text),
        }

    async def process_and_upsert_batches(self, documents: List[Dict], batch_size: int = 100):
        total = 0
        for start in range(0, len(documents), batch_size):
            batch = documents[start:start + batch_size]
            vectors = [
                {
                    "id": str(uuid.uuid4()),
                    "values": [0.1] * 8,  # embedding simulado
                    "metadata": self.create_metadata(doc["text"], doc["category"], doc["author"]),
                }
                for doc in batch
            ]
            response = await self.index.upsert(vectors)
            total += response["upserted_count"]
        return total

    async def search_by_category(self, query_vector: List[float], category: str):
        filter = {"category": {"$eq": category}}
        print(f"Filtro: {filter}")
        return await self.index.query(vector=query_vector, top_k=5, filter=filter)

async def main():
    index = MockPineconeIndex()
    pipeline = IngestionPipeline(index)

    # Simulación de documentos
    docs = [
        {"text": "Contenido A", "category": "legal", "author": "User1"},
        {"text": "Contenido B", "category": "legal", "author": "User2"},
        {"text": "Contenido C", "category": "hr", "author": "User1"},
        {"text": "Contenido D", "category": "hr", "author": "User3"},
        {"text": "Contenido E", "category": "finanzas", "author": "User2"},
    ]

    # 1. Ejecutar ingesta
    total = await pipeline.process_and_upsert_batches(docs, batch_size=2)
    print(f"Total procesado: {total}")

    # 2. Ejecutar búsqueda filtrada
    results = await pipeline.search_by_category([0.1] * 8, "legal")
    print(f"Resultados: {results}")

if __name__ == "__main__":
    asyncio.run(main())
