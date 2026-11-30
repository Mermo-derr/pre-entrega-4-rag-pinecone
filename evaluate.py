"""Evalúa el recuperador con un golden set: Precision@k, Recall@k y MRR.

Un chunk recuperado se considera relevante si su `source` es el documento esperado.
Se comparan los tres modos (vectorial, BM25 e híbrido) sobre las mismas preguntas.

Uso:
    python evaluate.py
"""
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

from config import BASE_DIR, TOP_K
from rag_system import RAGSystem

GOLDEN_SET = BASE_DIR / "data" / "golden_set.json"
MODE_LABELS = {"vector": "Vectorial", "bm25": "BM25", "hybrid": "Híbrido"}


def precision_at_k(retrieved: List[str], expected: str, k: int) -> float:
    """Fracción de los k resultados que pertenecen al documento esperado."""
    return sum(1 for s in retrieved[:k] if s == expected) / k


def recall_at_k(retrieved: List[str], expected: str, k: int) -> float:
    """1 si el documento esperado aparece entre los k resultados (hay un único documento relevante)."""
    return 1.0 if expected in retrieved[:k] else 0.0


def reciprocal_rank(retrieved: List[str], expected: str) -> float:
    for pos, source in enumerate(retrieved, start=1):
        if source == expected:
            return 1 / pos
    return 0.0


def evaluate(golden: List[Dict], rag: RAGSystem, k: int = TOP_K) -> Dict[str, List[Dict]]:
    results = {mode: [] for mode in MODE_LABELS}
    for item in golden:
        expected = item["documento_id_esperado"]
        for mode in MODE_LABELS:
            sources = [d.metadata["source"] for d in rag.retrieve(item["pregunta"], mode=mode)]
            results[mode].append({
                "pregunta": item["pregunta"],
                "esperado": expected,
                "recuperados": sources,
                "precision": precision_at_k(sources, expected, k),
                "recall": recall_at_k(sources, expected, k),
                "rr": reciprocal_rank(sources, expected),
            })
    return results


def _mean(rows: List[Dict], key: str) -> float:
    return sum(r[key] for r in rows) / len(rows)


def precision_ceiling(golden: List[Dict], rag: RAGSystem, k: int = TOP_K) -> float:
    """Precision@k máxima posible: un documento con 2 chunks no puede ocupar más de 2 de los k puestos."""
    chunks_per_doc = Counter(d.metadata["source"] for d in rag.bm25_retriever.docs)
    return sum(min(k, chunks_per_doc[g["documento_id_esperado"]]) / k for g in golden) / len(golden)


def print_report(results: Dict[str, List[Dict]], ceiling: float, k: int = TOP_K) -> None:
    print(f"\n=== Detalle por pregunta (modo híbrido, top-{k}) ===")
    for i, r in enumerate(results["hybrid"], start=1):
        marks = " ".join("✔" if s == r["esperado"] else "·" for s in r["recuperados"])
        print(f"\n{i}. {r['pregunta']}")
        print(f"   esperado: {r['esperado']}")
        print(f"   top-{k}:  [{marks}]  P@{k}={r['precision']:.2f}  R@{k}={r['recall']:.0f}  RR={r['rr']:.2f}")
        print(f"   fuentes:  {', '.join(r['recuperados'])}")

    print(f"\n=== Resumen ({len(results['hybrid'])} preguntas) ===")
    print(f"{'Modo':<10} {'Precision@' + str(k):>12} {'Recall@' + str(k):>10} {'MRR':>6}")
    for mode, label in MODE_LABELS.items():
        rows = results[mode]
        print(f"{label:<10} {_mean(rows, 'precision'):>12.2f} {_mean(rows, 'recall'):>10.2f} {_mean(rows, 'rr'):>6.2f}")
    print(f"\nPrecision@{k} máxima alcanzable con este corpus: {ceiling:.2f} "
          f"(los documentos esperados tienen pocos chunks).")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no es UTF-8 por defecto (✔)
    golden = json.loads(Path(GOLDEN_SET).read_text(encoding="utf-8"))
    rag = RAGSystem(k=TOP_K)
    print_report(evaluate(golden, rag), precision_ceiling(golden, rag))
