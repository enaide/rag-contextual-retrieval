# RAG Contextual Retrieval

Laboratorio de recuperación aumentada sobre un corpus de código: almacén vectorial en memoria, embeddings de
Voyage AI y un conjunto de evaluación con documentos y fragmentos "dorados" para medir la recuperación.

Laboratorio, 06/2025 – 07/2025. Sin licencia declarada.

> **Origen**: el planteamiento (fragmentos contextualizados, conjunto de evaluación con `golden_doc_uuids` y
> `golden_chunk_uuids`, y cuaderno introductorio de *naive RAG*) sigue el *cookbook* público de **Contextual
> Retrieval de Anthropic**. Este directorio reproduce ese patrón sobre un corpus concreto y añade la clase
> `VectorDB` con persistencia; no es una implementación original del método.

---

## 1. Qué hay

| Fichero | Estado | Contenido |
|---|---|---|
| `a.py` | completo | `VectorDB`: carga, embedding, búsqueda, `save_db`, `load_db`, `validate_embedded_chunks` |
| `b.py` | completo | Idéntico a `a.py` salvo líneas en blanco (`diff` no muestra cambios de código) |
| `main.py` | **incompleto** | Primera versión: `load_db()` vacío y sin `save_db()`, pero `load_data()` lo invoca |
| `RAG Contextual Retrieval.ipynb` | introductorio | Dependencias, cliente de Anthropic, definición de `VectorDB`, carga del corpus y explicación del pipeline base |
| `pyproject.toml` | vacío | `dependencies = []`, sin `uv.lock` |

**Punto de entrada recomendado: `a.py`.** `main.py` no debe usarse: `load_data()` llama a `self.save_db()`, que
no existe en esa clase.

## 2. Datos

| Fichero | Tamaño | Contenido |
|---|---|---|
| `data/codebase_chunks.json` | 1,1 MB | 90 documentos y 737 fragmentos de código (Rust, C/C++ y Java), con `doc_id`, `original_uuid`, `content` y `chunks` |
| `data/evaluation_set.jsonl` | 3,5 MB | 248 consultas con `query`, `answer`, `golden_doc_uuids`, `golden_chunk_uuids`, documentos y fragmentos dorados, y metadatos |
| `data/base_db/vector_db.pkl` | 7,3 MB | Vectores y metadatos ya calculados (embeddings `voyage-2`) |
| `data/base_db/evaluation_set.json` | 3,8 MB | El mismo conjunto de evaluación en JSON (248 entradas) |

## 3. Cómo funciona `VectorDB`

1. **`load_data(dataset)`** — si existe `data/<nombre>/vector_db.pkl`, carga desde disco; si no, recorre los
   fragmentos, pide embeddings por lotes de 128 (`voyage-2`) y guarda.
2. **`search(query, k=20)`** — embedding de la consulta (con caché por texto), producto punto contra todos los
   vectores y devolución de los `k` mejores con su similitud y sus metadatos.
3. **`save_db()` / `load_db()`** — persistencia en pickle de `embeddings`, `metadata` y `query_cache`.
4. **`validate_embedded_chunks()`** — compara fragmentos totales con contenidos únicos para detectar duplicados.

## 4. Requisitos y ejecución

```bash
pip install numpy tqdm voyageai
export VOYAGE_API_KEY="..."       # obligatoria: los embeddings se piden a la API de Voyage

python -c "
from a import VectorDB
import json
db = VectorDB('base_db')
db.load_data(json.load(open('data/codebase_chunks.json')))
print(db.search('What is the DiffExecutor struct?', k=5)[0]['metadata']['chunk_id'])
"
```

Cuaderno:

```bash
pip install anthropic voyageai cohere elasticsearch pandas numpy jupyter
jupyter lab
```

El notebook instala sus dependencias con `!uv pip install` en la primera celda y necesita `ANTHROPIC_API_KEY`.

## 5. Decisiones de diseño

- **Embeddings por lotes con barra de progreso**: 128 fragmentos por llamada, para no saturar la API y poder
  estimar el avance en corpus grandes.
- **Caché de consultas en memoria y en disco**: la misma pregunta repetida no vuelve a consumir API.
- **Metadatos junto a cada vector**: `doc_id`, `original_uuid`, `chunk_id`, `original_index` y `content` viajan
  con el resultado, de modo que la evaluación puede comprobar si el fragmento recuperado es el dorado.
- **Persistencia simple**: pickle en lugar de una base vectorial, para que el experimento no dependa de
  infraestructura.
- **Validación de duplicados**: `validate_embedded_chunks()` detecta fragmentos repetidos antes de evaluar.

## 6. Limitaciones

- **No hay métricas calculadas**: el conjunto de evaluación está preparado (248 consultas con dorados), pero el
  código no calcula *recall*, *MRR* ni comparación entre recuperación ingenua y contextual. El cuaderno termina
  en la explicación del pipeline base.
- **Producto punto, no coseno estricto**: `np.dot` sobre vectores sin normalizar. Es equivalente al coseno solo
  si los embeddings vienen normalizados; no se comprueba.
- **Todo en memoria**: 737 fragmentos caben; el diseño no escala a corpus mayores.
- **Duplicación de código**: `a.py` y `b.py` son el mismo fichero. Conviene dejar uno.
- **`main.py` roto**: falta `save_db()` y `load_db()` no hace nada.
- **Credenciales en el cuaderno**: la primera celda de código escribe claves de Voyage, Anthropic y Cohere en
  variables de entorno, en claro. Deben rotarse y moverse a `.env` antes de publicar nada.
- **Dependencias no declaradas**: `pyproject.toml` sin dependencias y sin `uv.lock`.
- `cohere` y `elasticsearch` aparecen solo como instalación en el cuaderno: no hay código que los use.

## 7. Estructura

```
.
├── a.py                                    VectorDB completo (punto de entrada)
├── b.py                                    copia de a.py
├── main.py                                 versión incompleta
├── RAG Contextual Retrieval.ipynb          cuaderno introductorio
├── data/
│   ├── codebase_chunks.json                90 documentos / 737 fragmentos
│   ├── evaluation_set.jsonl                248 consultas con dorados
│   └── base_db/{vector_db.pkl, evaluation_set.json}
└── pyproject.toml                          sin dependencias
```

## 8. Trabajo pendiente

1. Eliminar la duplicación (`a.py` / `b.py`) y arreglar o retirar `main.py`.
2. Mover las credenciales a `.env` y rotarlas.
3. Implementar el cálculo de métricas sobre las 248 consultas (recall@k, MRR) y comparar recuperación ingenua
   frente a contextual.
4. Normalizar los vectores antes de comparar, o usar similitud coseno explícita.
5. Declarar dependencias y generar `uv.lock`.
