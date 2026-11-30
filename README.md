# Pre-entrega 4: Sistema RAG escalable con Pinecone

Módulo de recuperación sobre la documentación de **FastAPI en español**. El flujo:

1. Ingesta de Markdown en un índice **Pinecone Serverless**, con chunking por tokens, embeddings de OpenAI y metadatos (fuente, sección, categoría).
2. Recuperador **híbrido** que combina búsqueda vectorial (Pinecone) y léxica (BM25) con un `EnsembleRetriever` de LangChain.
3. Evaluación con un golden set de 5 preguntas: **Precision@5**, **Recall@5** y MRR.

## Estructura

| Archivo | Qué hace |
|---|---|
| `config.py` | Carga `.env` y centraliza los parámetros (índice, modelo, chunking, pesos) |
| `setup_index.py` | Crea el índice Serverless si no existe y valida su dimensión |
| `documents.py` | Limpia los Markdown, los divide con `RecursiveCharacterTextSplitter` y arma la metadata |
| `ingest.py` | Pipeline de ingesta: chunks → embeddings → upsert por lotes en un namespace |
| `rag_system.py` | `RAGSystem`: `EnsembleRetriever` (Pinecone + BM25) que devuelve el top-5. También se usa desde la CLI |
| `evaluate.py` | Calcula Precision@5, Recall@5 y MRR en los modos vectorial, BM25 e híbrido |
| `data/docs/` | Dataset: 17 páginas del tutorial de FastAPI en español |
| `data/golden_set.json` | Preguntas de prueba con su documento fuente esperado |
| `ejercicios/mock_batching.py` | Ejercicio previo de batching y filtros con un índice simulado |

## Cómo replicar el índice

Requisitos: Python 3.10 o superior (probado con 3.14), una cuenta de Pinecone (el plan gratuito alcanza) y una API key de OpenAI.

```powershell
# 1. Entorno
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Variables: copia la plantilla y completa las claves
copy .env.example .env

# 3. Crear el índice Serverless (1536 dim, cosine, aws/us-east-1). Si ya existe, solo valida la dimensión
.\.venv\Scripts\python.exe setup_index.py

# 4. Ingesta (también llama a setup_index). --reset vacía antes el namespace
.\.venv\Scripts\python.exe ingest.py --reset

# 5. Consultar
.\.venv\Scripts\python.exe rag_system.py "¿Cómo configuro CORS?"
.\.venv\Scripts\python.exe rag_system.py "hashear contraseñas" --categoria seguridad
.\.venv\Scripts\python.exe rag_system.py "TestClient" --modo bm25

# 6. Evaluar
.\.venv\Scripts\python.exe evaluate.py
```

En Linux o macOS se usa `.venv/bin/python` en lugar de `.\.venv\Scripts\python.exe`.

Variables de `.env`:

| Variable | Obligatoria | Uso |
|---|---|---|
| `PINECONE_API_KEY` | sí | Cliente de Pinecone |
| `OPENAI_API_KEY` | sí | Embeddings `text-embedding-3-small` |
| `INDEX_NAME` | sí | Nombre del índice (p. ej. `fastapi-docs-rag`) |
| `PINECONE_NAMESPACE` | no | Namespace de los vectores (por defecto `fastapi-docs-es`) |

## Decisiones de diseño

**Índice.** Serverless en `aws/us-east-1` con métrica coseno y dimensión 1536, la que genera `text-embedding-3-small`. `setup_index.py` aborta si encuentra un índice con otra dimensión, para evitar el *mismatch* de dimensiones. La ingesta también valida la dimensión de los embeddings antes de subirlos.

**Namespace.** Todos los vectores van al namespace `fastapi-docs-es`. Otro dataset u otro inquilino irían en su propio namespace, sin mezclar resultados.

**Chunking.** `RecursiveCharacterTextSplitter.from_tiktoken_encoder` con separadores de Markdown, 800 tokens de tamaño máximo y 100 de solapamiento. Como corta primero por títulos, los chunks quedan en **555 tokens de media** (de 17 a 794), dentro del rango recomendado de 500-800. Antes de dividir se limpian los artefactos de la documentación de FastAPI: includes de código `{* ... *}`, anclas `{ #id }`, marcadores `///` y etiquetas HTML.

**Metadata de cada vector.** Se guarda el texto original en la metadata, así que al recuperar no hace falta consultar otra base de datos:

```json
{
  "chunk_id": "cors-001",
  "source": "cors.md",
  "title": "CORS (Cross-Origin Resource Sharing)",
  "section": "Usa `CORSMiddleware`",
  "category": "seguridad",
  "chunk_index": 1,
  "total_chunks": 2,
  "char_count": 2961,
  "text": "..."
}
```

Los documentos son Markdown y no tienen páginas. En su lugar se usa `section` (el último título antes del chunk) junto con `chunk_index`, que localizan el fragmento con más precisión que un número de página. Las categorías (`fundamentos`, `validacion`, `seguridad`, `arquitectura`, `datos-y-pruebas`) se asignan en `config.py` y permiten filtrar con `{"category": {"$eq": ...}}`.

**Ids estables y lotes.** Cada id es `<archivo>-<nº de chunk>`, así que reingerir sobrescribe en lugar de duplicar. Si cambia el número de chunks de un documento, `--reset` elimina los sobrantes. El upsert se hace en lotes de 50: cada vector ocupa unos 30 KB entre los 1536 floats y el texto, y así cada petición queda lejos del límite de 2 MB de Pinecone.

**Recuperador híbrido.** `RAGSystem` combina dos retrievers con un `EnsembleRetriever` de pesos 0.5/0.5. El ensemble fusiona los rankings con *Reciprocal Rank Fusion* y deduplica por `chunk_id`.
- `PineconeRetriever`: un `BaseRetriever` de LangChain propio, montado sobre el SDK nativo de Pinecone. No se usa `langchain-pinecone` porque en Python 3.14 depende de `simsimd<4`, que no tiene versión para esta versión de Python.
- `BM25Retriever`: el corpus se construye con el texto guardado en la metadata de Pinecone (`list` + `fetch`). Así el índice es la única fuente de verdad y la consulta no necesita los archivos locales. El tokenizador pasa a minúsculas, quita tildes y elimina stopwords en español.

## Evaluación

`data/golden_set.json` tiene 5 preguntas, cada una con su documento fuente (`documento_id_esperado`). Mezcla preguntas con términos técnicos exactos (`TestClient`, `allow_origins`, `ge`), donde rinde BM25, con paráfrasis que no repiten las palabras del documento ("ejecutar algo después de devolver la respuesta"), donde rinde la búsqueda vectorial.

Un chunk recuperado se considera **relevante** si su `source` es el documento esperado:

- **Recall@5**: 1 si el documento esperado aparece entre los 5 resultados, 0 si no.
- **Precision@5**: proporción de los 5 resultados que pertenecen al documento esperado.
- **MRR**: inverso de la posición del primer resultado relevante.

Resultados (`python evaluate.py`):

| Modo | Precision@5 | Recall@5 | MRR |
|---|---|---|---|
| Vectorial | 0.44 | 1.00 | 1.00 |
| BM25 | 0.44 | 1.00 | 1.00 |
| **Híbrido** | **0.48** | **1.00** | **1.00** |

**Precision@5 máxima alcanzable: 0.52.** Cuatro de los cinco documentos esperados son cortos (`cors.md`, `testing.md`, `background-tasks.md` y `path-params-numeric-validations.md` tienen 2 chunks cada uno), así que en esas preguntas la precisión no puede pasar de 0.40. El híbrido queda a 0.04 del máximo posible.

Las tres configuraciones encuentran siempre el documento correcto, y en primer lugar. La diferencia está en lo que rellena el resto del top-5: el híbrido recupera más chunks del documento correcto porque premia los que aparecen bien posicionados en las dos listas. Con solo 5 preguntas, la diferencia es indicativa y no estadísticamente significativa. El siguiente paso para afinar los pesos sería ampliar el golden set.

Ejemplo del detalle por pregunta:

```
2. Mi frontend corre en otro dominio y el navegador bloquea las peticiones a la API. ¿Cómo configuro allow_origins?
   esperado: cors.md
   top-5:  [✔ ✔ · · ·]  P@5=0.40  R@5=1  RR=1.00
   fuentes:  cors.md, cors.md, middleware.md, sql-databases.md, middleware.md
```

## Dataset

`data/docs/` contiene 17 páginas de la [documentación de FastAPI en español](https://github.com/fastapi/fastapi/tree/master/docs/es/docs/tutorial), publicada bajo licencia MIT (© Sebastián Ramírez).
