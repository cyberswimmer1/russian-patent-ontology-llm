"""
embeddings.py — генерация и сохранение эмбеддингов для семантического поиска.

Берёт тексты COMPONENT, SYSTEM, COMPONENT_FUNCTION и TECH_RESULT из Neo4j,
генерирует 2048-мерные векторы через ai-sage/Giga-Embeddings-instruct (CUDA),
пишет поле embedding обратно и создаёт vector index.

Запуск:
    pip install sentence-transformers neo4j
    python embeddings.py
"""

import time
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

# ── Подключение к Neo4j ───────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7689"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "testpassword"

# ── Модель ────────────────────────────────────────────────────────────────
MODEL_NAME      = "ai-sage/Giga-Embeddings-instruct"
EMBEDDING_DIM   = 2048
DEVICE          = "cuda"   # "cpu" если GPU недоступен; определяется автоматически ниже
BATCH_SIZE      = 8        # крупная модель — маленький батч во избежание OOM

# Инструкция для instruct-модели. Применяется одинаково и при индексации,
# и при поиске — это обеспечивает согласованность векторного пространства.
ENCODE_PROMPT   = "Представь техническое описание компонента изобретения: "

# ── Индексы ───────────────────────────────────────────────────────────────
INDEXES = [
    {
        "label":     "COMPONENT_FUNCTION",
        "index":     "cf_embedding_index",
        "dimension": EMBEDDING_DIM,
    },
    {
        "label":     "TECH_RESULT",
        "index":     "tr_embedding_index",
        "dimension": EMBEDDING_DIM,
    },
    {
        "label":     "COMPONENT",
        "index":     "component_embedding_index",
        "dimension": EMBEDDING_DIM,
    },
    {
        "label":     "SYSTEM",
        "index":     "system_embedding_index",
        "dimension": EMBEDDING_DIM,
    },
]

# ─────────────────────────────────────────────────────────────────────────

def load_nodes(session, label: str, only_new: bool = False) -> list[dict]:
    where = "WHERE n.`rdfs:label` IS NOT NULL"
    if only_new:
        where += " AND n.embedding IS NULL"
    result = session.run(f"MATCH (n:{label}) {where} RETURN n.uri AS uri, n.`rdfs:label` AS label")
    return [{"uri": r["uri"], "label": r["label"]} for r in result]


def write_embeddings_batch(session, nodes: list[dict]) -> None:
    session.run(
        """
        UNWIND $rows AS row
        MATCH (n:Resource {uri: row.uri})
        SET n.embedding = row.embedding
        """,
        rows=[{"uri": n["uri"], "embedding": n["embedding"]} for n in nodes],
    )


def create_vector_index(session, index_name: str, label: str, dimension: int) -> None:
    try:
        session.run(
            f"""
            CREATE VECTOR INDEX {index_name} IF NOT EXISTS
            FOR (n:{label})
            ON n.embedding
            OPTIONS {{
                indexConfig: {{
                    `vector.dimensions`: {dimension},
                    `vector.similarity_function`: 'cosine'
                }}
            }}
            """
        )
        print(f"  index '{index_name}' создан / уже существует")
    except Exception as e:
        print(f"  [WARN] index '{index_name}': {e}")


def process_label(driver, model: SentenceTransformer, cfg: dict, only_new: bool = False) -> None:
    label = cfg["label"]

    print(f"\n=== {label} {'(только новые)' if only_new else '(все)'} ===")
    with driver.session() as session:
        nodes = load_nodes(session, label, only_new=only_new)

    if not nodes:
        print("  Узлов не найдено, пропуск.")
        return

    print(f"  Узлов: {len(nodes)}")

    texts = [n["label"] for n in nodes]
    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        device=DEVICE,
        prompt=ENCODE_PROMPT,
    )
    print(f"  Эмбеддинги: {time.time() - t0:.1f} с")

    for i, node in enumerate(nodes):
        node["embedding"] = embeddings[i].tolist()

    WRITE_BATCH = 500
    with driver.session() as session:
        for start in range(0, len(nodes), WRITE_BATCH):
            write_embeddings_batch(session, nodes[start : start + WRITE_BATCH])
        print(f"  Записано: {len(nodes)} узлов")
        create_vector_index(session, cfg["index"], label, cfg["dimension"])


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Генерация эмбеддингов для CF и TR узлов")
    parser.add_argument("--all", action="store_true",
                        help="Перегенерировать все эмбеддинги (по умолчанию — только новые узлы)")
    args = parser.parse_args()

    only_new = not args.all

    import torch
    device = DEVICE
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA недоступна — переключаюсь на CPU (установите torch с CUDA для ускорения)")
        device = "cpu"
    print(f"Загрузка модели '{MODEL_NAME}' на {device}...")
    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
        trust_remote_code=True,
        model_kwargs={"torch_dtype": torch.float16},
    )
    print("Модель загружена.")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        print(f"Neo4j: {NEO4J_URI}")
        for cfg in INDEXES:
            process_label(driver, model, cfg, only_new=only_new)
        print("\nГотово.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
