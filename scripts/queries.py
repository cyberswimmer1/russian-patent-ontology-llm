"""
queries.py — аналитические запросы к патентной базе Neo4j.
Работает с предварительно вычисленными эмбеддингами (см. embeddings.py).

Запросы
-------
q1  Полный граф патента
    Возвращает все узлы и рёбра графа для указанных номеров патентов.

q2  Кросс-поиск: компонент → система другого патента
    Для каждого COMPONENT ищет системы (SYSTEM) из других патентов,
    чей эмбеддинг близок к эмбеддингу компонента (порог 0.93–0.98).
    Дополнительно выводит пары патентов с высоким приближённым Жаккаром.

q3  Патенты-аналоги по семантическому Жаккару  (быстрый, HNSW-индекс)
    Для каждого COMPONENT патента-источника ищет ближайшие компоненты
    из других патентов через векторный индекс (component_embedding_index).
    Строит маппинг компонент A → лучший компонент B и вычисляет:
      Жаккар = совпавших / (|A| + |B| − совпавших),  порог косинуса ≥ sim.
    Результат: список патентов, отсортированных по убыванию Жаккара.

q4  Патенты-аналоги с учётом рёбер PART_OF  (точный, полный перебор)
    Как q3, но дополнительно проверяет, сохранены ли иерархические связи
    между компонентами (ребро PART_OF в A ↔ ребро PART_OF в B).
    Итоговый балл = Жаккар × 0.6 + Покрытие рёбер × 0.4.
    Медленнее q3 (O(|A|·|B|) без индекса), рекомендуется для точного анализа.

Использование
-------------
  python queries.py q1 --patents RU2494264C2 RU2532868C2
  python queries.py q2 [--min-score 0.93] [--max-score 0.98] [--limit 10] [--out файл.txt]
  python queries.py q3 --patent RU2638593C2  [--sim 0.80] [--jaccard 0.20] [--limit 10] [--out файл.txt]
  python queries.py q4 --patent RU185543U1   [--sim 0.80] [--jaccard 0.20] [--limit 20] [--out файл.txt]

Импорт как библиотека
---------------------
  from queries import find_isomorphic_by_nodes, find_isomorphic_by_nodes_and_edges
"""

import argparse
import sys

from neo4j import GraphDatabase

# ── Параметры подключения ────────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7689"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "testpassword"


# ════════════════════════════════════════════════════════════════════════════
# ЗАПРОСЫ (возвращают список словарей)
# ════════════════════════════════════════════════════════════════════════════

def get_full_patent_graph(driver, patent_numbers: list[str]) -> list[dict]:
    """
    Возвращает все узлы и рёбра, связанные с указанными номерами патентов.

    Параметры:
        patent_numbers — список номеров, например ["RU2494264C2", "RU2532868C2"]
    """
    conditions = " OR ".join(
        f'n.`patent:patentNumber`="{pn}"' for pn in patent_numbers
    )
    query = f"MATCH (n:patent) WHERE {conditions} RETURN *"
    with driver.session() as session:
        return [dict(r) for r in session.run(query)]


def find_cross_component_system(
    driver,
    min_score: float = 0.93,
    max_score: float = 0.98,
    limit: int = 10,
) -> list[dict]:
    """
    Запрос 2: компоненты, чей эмбеддинг семантически близок к системам
    из ДРУГИХ патентов (диапазон косинусного сходства [min_score, max_score]).
    Дополнительно — приближённые пары патентов по Жаккару.

    Возвращает два ключа: "q2" (list[dict]) и "jaccard" (list[dict]).
    """
    query_cross = f"""
        MATCH (comp:COMPONENT)
        WHERE comp.embedding IS NOT NULL
        MATCH (comp)-[:`patent:PART_OF`*1..]->(source_sys:SYSTEM)
        MATCH (source_sys)-[:`patent:DESCRIBED_IN`]->(source_doc:PatentDocument)

        CALL db.index.vector.queryNodes('system_embedding_index', 1, comp.embedding)
        YIELD node AS target_sys, score
        WHERE score >= {min_score} AND score <= {max_score}
          AND target_sys.embedding IS NOT NULL

        WITH comp, source_doc, target_sys, score
        MATCH (target_sys)-[:`patent:DESCRIBED_IN`]->(target_doc:PatentDocument)
        WHERE source_doc.uri <> target_doc.uri

        RETURN
            source_doc.`patent:patentNumber`  AS source_patent,
            comp.`rdfs:label`                 AS component,
            target_doc.`patent:patentNumber`  AS analog_patent,
            target_sys.`rdfs:label`           AS analogous_system,
            round(score * 10000) / 10000      AS similarity_score
        ORDER BY similarity_score DESC, source_patent, component
        LIMIT {limit}
    """
    query_jaccard = """
        MATCH (doc_a:PatentDocument)<-[:`patent:DESCRIBED_IN`]-(sys_a:SYSTEM)
        WHERE doc_a.`patent:patentNumber` IS NOT NULL
        MATCH (comp_a:COMPONENT)-[:`patent:PART_OF`*1..]->(sys_a)
        WHERE comp_a.embedding IS NOT NULL
        WITH doc_a, sys_a, collect(DISTINCT comp_a)[..20] AS comps_a
        LIMIT 300

        UNWIND comps_a AS ca
        CALL db.index.vector.queryNodes('component_embedding_index', 50, ca.embedding)
        YIELD node AS cb, score
        WHERE score >= 0.85

        MATCH (cb)-[:`patent:PART_OF`*1..]->(sys_b:SYSTEM)
        MATCH (sys_b)-[:`patent:DESCRIBED_IN`]->(doc_b:PatentDocument)
        WHERE doc_b.`patent:patentNumber` IS NOT NULL
          AND doc_a.uri < doc_b.uri

        WITH doc_a, doc_b,
             count(DISTINCT ca) AS matched_a,
             size(comps_a)      AS size_a
        WITH doc_a, doc_b, matched_a, size_a,
             toFloat(matched_a) / (size_a + 5) AS jaccard_approx
        WHERE jaccard_approx >= 0.25

        RETURN
            doc_a.`patent:patentNumber`           AS patent_a,
            doc_b.`patent:patentNumber`           AS patent_b,
            matched_a, size_a,
            round(jaccard_approx * 10000) / 10000 AS jaccard
        ORDER BY jaccard DESC
        LIMIT 10
    """
    with driver.session() as session:
        rows_cross   = [dict(r) for r in session.run(query_cross)]
        rows_jaccard = [dict(r) for r in session.run(query_jaccard)]
    return {"q2": rows_cross, "jaccard": rows_jaccard}


def find_isomorphic_by_nodes(
    driver,
    source_patent_number: str,
    min_similarity: float = 0.80,
    min_jaccard: float = 0.20,
    top_k: int = 500,
    limit: int = 10,
) -> list[dict]:
    """
    Запрос 3: патенты-аналоги по семантическому Жаккару (HNSW-индекс).
    Сравниваются наборы COMPONENT-эмбеддингов; компонент считается совпавшим
    при косинусном сходстве >= min_similarity.

    Возвращает поля: patent_b, system_b, matched, total_a, total_b,
                     coverage_a, jaccard, avg_sim_r, examples_a, examples_b
    """
    query = f"""
        WITH $source AS source_patent_number

        MATCH (doc_a:PatentDocument {{`patent:patentNumber`: source_patent_number}})
        MATCH (sys_a:SYSTEM)-[:`patent:DESCRIBED_IN`]->(doc_a)
        MATCH (comp_a:COMPONENT)-[:`patent:PART_OF`*1..]->(sys_a)
        WHERE comp_a.embedding IS NOT NULL

        CALL db.index.vector.queryNodes('component_embedding_index', {top_k}, comp_a.embedding)
        YIELD node AS comp_b, score
        WHERE score >= {min_similarity}
          AND comp_b <> comp_a

        MATCH (comp_b)-[:`patent:PART_OF`*1..]->(sys_b:SYSTEM)
        MATCH (sys_b)-[:`patent:DESCRIBED_IN`]->(doc_b:PatentDocument)
        WHERE doc_b.`patent:patentNumber` <> source_patent_number

        WITH source_patent_number, sys_a, sys_b, doc_b,
             comp_a.`rdfs:label`             AS node_a,
             max(score)                      AS best_sim,
             collect(comp_b.`rdfs:label`)[0] AS best_node_b

        WITH source_patent_number, sys_a, sys_b, doc_b,
             count(DISTINCT node_a)      AS matched_a,
             count(DISTINCT best_node_b) AS matched_b,
             avg(best_sim)               AS avg_sim,
             collect(node_a)             AS all_nodes_a,
             collect(best_node_b)        AS all_nodes_b

        MATCH (ca:COMPONENT)-[:`patent:PART_OF`*1..]->(sys_a)
        WHERE ca.embedding IS NOT NULL
        WITH sys_b, doc_b, matched_a, matched_b, avg_sim, all_nodes_a, all_nodes_b,
             count(DISTINCT ca) AS total_a

        MATCH (cb:COMPONENT)-[:`patent:PART_OF`*1..]->(sys_b)
        WHERE cb.embedding IS NOT NULL
        WITH sys_b, doc_b, matched_a, matched_b, avg_sim, all_nodes_a, all_nodes_b, total_a,
             count(DISTINCT cb) AS total_b

        WITH sys_b, doc_b, total_a, total_b,
             CASE WHEN matched_a < matched_b THEN matched_a ELSE matched_b END AS matched,
             avg_sim,
             all_nodes_a[..4] AS examples_a,
             all_nodes_b[..4] AS examples_b

        WITH sys_b, doc_b, total_a, total_b, matched, avg_sim, examples_a, examples_b,
             round(toFloat(matched) / total_a * 10000) / 10000                       AS coverage_a,
             round(toFloat(matched) / (total_a + total_b - matched) * 10000) / 10000 AS jaccard,
             round(avg_sim * 10000) / 10000                                           AS avg_sim_r

        WHERE jaccard >= {min_jaccard}

        RETURN
            doc_b.`patent:patentNumber` AS patent_b,
            sys_b.`rdfs:label`          AS system_b,
            matched, total_a, total_b,
            coverage_a, jaccard, avg_sim_r,
            examples_a, examples_b
        ORDER BY jaccard DESC, coverage_a DESC
        LIMIT {limit}
    """
    with driver.session() as session:
        return [dict(r) for r in session.run(query, source=source_patent_number)]


def find_isomorphic_by_nodes_and_edges(
    driver,
    source_patent_number: str,
    min_similarity: float = 0.80,
    min_jaccard: float = 0.20,
    limit: int = 20,
) -> list[dict]:
    """
    Запрос 4: структурный изоморфизм — учитываются компоненты и рёбра PART_OF.
    Итоговый балл = Жаккар × 0.6 + Покрытие рёбер × 0.4

    Возвращает поля: patent_b, система_B, совпавших_узлов, узлов_в_A, узлов_в_B,
                     jaccard_узлов, рёбер_в_A, совпавших_рёбер, покрытие_рёбер,
                     avg_node_similarity, итоговый_score, примеры_маппинга
    """
    query = f"""
        WITH '{source_patent_number}' AS source_patent_number

        MATCH (doc_a:PatentDocument {{`patent:patentNumber`: source_patent_number}})
        MATCH (sys_a:SYSTEM)-[:`patent:DESCRIBED_IN`]->(doc_a)
        MATCH (comp_a:COMPONENT)-[:`patent:PART_OF`*1..]->(sys_a)
        WHERE comp_a.embedding IS NOT NULL

        WITH source_patent_number, sys_a, collect(comp_a) AS ca_list

        UNWIND ca_list AS ca1
        OPTIONAL MATCH (ca1)-[:`patent:PART_OF`]->(ca2:COMPONENT)
        WHERE ca2 IN ca_list

        WITH source_patent_number, sys_a, ca_list,
             collect(DISTINCT CASE WHEN ca2 IS NOT NULL
                              THEN [elementId(ca1), elementId(ca2)] END) AS raw_edges_a

        WITH source_patent_number, sys_a,
             [c IN ca_list | {{id: elementId(c), label: c.`rdfs:label`, emb: c.embedding}}] AS comps_a,
             [e IN raw_edges_a WHERE e IS NOT NULL] AS edges_a

        MATCH (sys_b:SYSTEM)-[:`patent:DESCRIBED_IN`]->(doc_b:PatentDocument)
        WHERE sys_b <> sys_a
          AND doc_b.`patent:patentNumber` <> source_patent_number

        MATCH (comp_b:COMPONENT)-[:`patent:PART_OF`*1..]->(sys_b)
        WHERE comp_b.embedding IS NOT NULL

        WITH source_patent_number, sys_a, sys_b, doc_b, comps_a, edges_a,
             collect(comp_b) AS cb_list

        UNWIND cb_list AS cb1
        OPTIONAL MATCH (cb1)-[:`patent:PART_OF`]->(cb2:COMPONENT)
        WHERE cb2 IN cb_list

        WITH source_patent_number, sys_a, sys_b, doc_b, comps_a, edges_a, cb_list,
             collect(DISTINCT CASE WHEN cb2 IS NOT NULL
                              THEN [elementId(cb1), elementId(cb2)] END) AS raw_edges_b

        WITH source_patent_number, sys_a, sys_b, doc_b, comps_a, edges_a,
             [c IN cb_list | {{id: elementId(c), label: c.`rdfs:label`, emb: c.embedding}}] AS comps_b,
             [e IN raw_edges_b WHERE e IS NOT NULL] AS edges_b

        UNWIND comps_a AS ca
        UNWIND comps_b AS cb
        WITH sys_b, doc_b, comps_a, comps_b, edges_a, edges_b, ca, cb,
             gds.similarity.cosine(ca.emb, cb.emb) AS sim
        WHERE sim >= {min_similarity}

        WITH sys_b, doc_b, comps_a, comps_b, edges_a, edges_b, ca, cb, sim
        ORDER BY sim DESC

        WITH sys_b, doc_b, comps_a, comps_b, edges_a, edges_b,
             ca.id AS id_a, ca.label AS label_a,
             collect(cb.id)[0]    AS id_b,
             collect(cb.label)[0] AS label_b,
             max(sim)             AS best_sim

        WITH sys_b, doc_b, comps_a, comps_b, edges_a, edges_b,
             collect({{id_a: id_a, id_b: id_b,
                       label_a: label_a, label_b: label_b, sim: best_sim}}) AS mapping,
             count(*)             AS matched_a,
             count(DISTINCT id_b) AS matched_b,
             avg(best_sim)        AS avg_sim

        WITH sys_b, doc_b, comps_a, comps_b, edges_a, edges_b, mapping, avg_sim,
             CASE WHEN matched_a < matched_b THEN matched_a ELSE matched_b END AS matched_nodes

        WITH sys_b, doc_b, edges_a, edges_b, mapping, matched_nodes, avg_sim,
             size(comps_a) AS total_a,
             size(comps_b) AS total_b,
             size(edges_a) AS total_edges_a,
             size([e IN edges_a
                   WHERE any(m1 IN mapping WHERE m1.id_a = e[0])
                     AND any(m2 IN mapping WHERE m2.id_a = e[1])
                     AND any(eb IN edges_b
                             WHERE eb[0] = [m IN mapping WHERE m.id_a = e[0]][0].id_b
                               AND eb[1] = [m IN mapping WHERE m.id_a = e[1]][0].id_b)
                  ]) AS matched_edges

        WITH sys_b, doc_b, matched_nodes, total_edges_a, matched_edges, avg_sim, mapping,
             total_a, total_b,
             round(avg_sim * 10000) / 10000                                                       AS avg_node_similarity,
             round(toFloat(matched_nodes) / (total_a + total_b - matched_nodes) * 10000) / 10000 AS node_jaccard,
             CASE WHEN total_edges_a > 0
                  THEN round(toFloat(matched_edges) / total_edges_a * 10000) / 10000
                  ELSE 1.0 END                                                                    AS edge_coverage

        WITH sys_b, doc_b, total_a, total_b, matched_nodes, total_edges_a, matched_edges,
             node_jaccard, avg_node_similarity, edge_coverage, mapping,
             round((node_jaccard * 0.6 + edge_coverage * 0.4) * 10000) / 10000 AS combined_score

        WHERE node_jaccard >= {min_jaccard}

        RETURN
            doc_b.`patent:patentNumber`                          AS patent_b,
            sys_b.`rdfs:label`                                   AS система_B,
            matched_nodes                                        AS совпавших_узлов,
            total_a                                              AS узлов_в_A,
            total_b                                              AS узлов_в_B,
            node_jaccard                                         AS jaccard_узлов,
            total_edges_a                                        AS рёбер_в_A,
            matched_edges                                        AS совпавших_рёбер,
            edge_coverage                                        AS покрытие_рёбер,
            avg_node_similarity,
            combined_score                                       AS итоговый_score,
            [m IN mapping | m.label_a + ' → ' + m.label_b][..5] AS примеры_маппинга
        ORDER BY combined_score DESC
        LIMIT {limit}
    """
    with driver.session() as session:
        return [dict(r) for r in session.run(query)]


# ════════════════════════════════════════════════════════════════════════════
# CLI-КОМАНДЫ
# ════════════════════════════════════════════════════════════════════════════

def cmd_q1(args) -> None:
    """Полный граф патентов."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        rows = get_full_patent_graph(driver, args.patents)
    finally:
        driver.close()

    print(f"Патенты: {', '.join(args.patents)}")
    print(f"Строк в результате: {len(rows)}")
    for i, r in enumerate(rows[:20], 1):
        print(f"  {i}. {r}")
    if len(rows) > 20:
        print(f"  ... ещё {len(rows) - 20} строк")


def cmd_q2(args) -> None:
    """Компоненты → системы других патентов + приближённый Жаккар."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    print(f"Запрос 2 (компоненты → системы, порог {args.min_score}–{args.max_score})...")
    try:
        data = find_cross_component_system(driver, args.min_score, args.max_score, args.limit)
    finally:
        driver.close()

    rows_q2  = data["q2"]
    rows_jac = data["jaccard"]

    lines = []
    lines.append(f"=== ЗАПРОС 2: компоненты, похожие на системы других патентов ===")
    lines.append(f"Порог сходства: {args.min_score}–{args.max_score}  |  Найдено: {len(rows_q2)}")
    lines.append("=" * 135)
    lines.append(
        f"{'Источник':<15} | {'Компонент':<36} | {'Аналог':<15} | "
        f"{'Система аналога':<46} | Сходство"
    )
    lines.append("-" * 135)
    for r in rows_q2:
        lines.append(
            f"{(r['source_patent'] or '—')[:14]:<15} | "
            f"{(r['component'] or '—')[:35]:<36} | "
            f"{(r['analog_patent'] or '—')[:14]:<15} | "
            f"{(r['analogous_system'] or '—')[:45]:<46} | "
            f"{r['similarity_score']}"
        )

    lines.append("")
    lines.append("=== ПОХОЖИЕ ПАРЫ ПАТЕНТОВ (приближённый Жаккар) ===")
    lines.append(f"Найдено пар: {len(rows_jac)}")
    lines.append("=" * 75)
    lines.append(f"{'Патент A':<16} | {'Патент B':<16} | {'Совпало':<8} | {'Размер A':<9} | Жаккар")
    lines.append("-" * 75)
    for r in rows_jac:
        lines.append(
            f"{(r['patent_a'] or '—')[:15]:<16} | {(r['patent_b'] or '—')[:15]:<16} | "
            f"{r['matched_a']:<8} | {r['size_a']:<9} | {r['jaccard']}"
        )

    _save_and_print(lines, args.out)


def cmd_q3(args) -> None:
    """Патенты-аналоги по семантическому Жаккару (HNSW)."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    print(f"Запрос 3: аналоги {args.patent}  (сходство ≥ {args.sim}, Жаккар ≥ {args.jaccard})...")
    try:
        rows = find_isomorphic_by_nodes(
            driver, args.patent,
            min_similarity=args.sim, min_jaccard=args.jaccard, limit=args.limit,
        )
    finally:
        driver.close()

    lines = []
    lines.append(
        f"Патент-источник: {args.patent}  |  "
        f"Порог компонентов: {args.sim}  |  Порог Жаккара: {args.jaccard}"
    )
    lines.append(f"Найдено строк: {len(rows)}")
    lines.append("=" * 130)
    lines.append(
        f"{'Аналог':<15} | {'Система':<48} | {'Совп':<5} | {'A':<4} | {'B':<4} | "
        f"{'Покр.A':<7} | {'Жаккар':<8} | {'Ср.косинус':<11} | Примеры совпавших"
    )
    lines.append("-" * 160)
    for r in rows:
        pairs = " | ".join(
            f"{a}→{b}"
            for a, b in zip(r["examples_a"] or [], r["examples_b"] or [])
        )
        lines.append(
            f"{(r['patent_b'] or '—')[:14]:<15} | {(r['system_b'] or '—')[:47]:<48} | "
            f"{r['matched']:<5} | {r['total_a']:<4} | {r['total_b']:<4} | "
            f"{r['coverage_a']:<7} | {r['jaccard']:<8} | {r['avg_sim_r']:<11} | {pairs}"
        )

    _save_and_print(lines, args.out)


def cmd_q4(args) -> None:
    """Структурный изоморфизм: узлы + рёбра PART_OF."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    print(
        f"Запрос 4 (узлы + рёбра): {args.patent}  "
        f"(сходство ≥ {args.sim}, Жаккар ≥ {args.jaccard}) — может занять несколько минут..."
    )
    try:
        rows = find_isomorphic_by_nodes_and_edges(
            driver, args.patent,
            min_similarity=args.sim, min_jaccard=args.jaccard, limit=args.limit,
        )
    finally:
        driver.close()

    lines = []
    lines.append(f"Запрос 4: аналоги {args.patent} по узлам и рёбрам PART_OF")
    lines.append(
        f"Порог компонентов: {args.sim}  |  Порог Жаккара: {args.jaccard}  |  "
        f"Итоговый балл = Жаккар×0.6 + Покрытие рёбер×0.4"
    )
    lines.append(f"Найдено строк: {len(rows)}")
    lines.append("=" * 145)
    lines.append(
        f"{'Аналог':<15} | {'Система':<40} | {'Совп':<5} | {'A':<4} | {'B':<4} | "
        f"{'Жаккар':<8} | {'Рёбер_A':<8} | {'Совп_р':<7} | {'Покр_р':<7} | "
        f"{'Ср.кос':<7} | {'Балл':<6} | Примеры маппинга"
    )
    lines.append("-" * 200)
    for r in rows:
        mapping = " | ".join((r["примеры_маппинга"] or [])[:3])
        lines.append(
            f"{(r['patent_b'] or '—')[:14]:<15} | {(r['система_B'] or '—')[:39]:<40} | "
            f"{r['совпавших_узлов']:<5} | {r['узлов_в_A']:<4} | {r['узлов_в_B']:<4} | "
            f"{r['jaccard_узлов']:<8} | {r['рёбер_в_A']:<8} | {r['совпавших_рёбер']:<7} | "
            f"{r['покрытие_рёбер']:<7} | {r['avg_node_similarity']:<7} | "
            f"{r['итоговый_score']:<6} | {mapping}"
        )

    _save_and_print(lines, args.out)


def _save_and_print(lines: list[str], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Готово — результаты сохранены в {out_path}\n")
    for line in lines:
        print(line)


# ════════════════════════════════════════════════════════════════════════════
# ТОЧКА ВХОДА
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="queries",
        description="Аналитические запросы к патентной базе Neo4j",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  python queries.py q1 --patents RU2494264C2 RU2532868C2
  python queries.py q2 --min-score 0.93 --max-score 0.98 --limit 10
  python queries.py q3 --patent RU2638593C2 --sim 0.80 --jaccard 0.20
  python queries.py q4 --patent RU185543U1 --limit 20
        """,
    )
    sub = parser.add_subparsers(dest="command", metavar="команда")

    # ── q1 ──────────────────────────────────────────────────────────────────
    p1 = sub.add_parser("q1", help="Полный граф указанных патентов")
    p1.add_argument("--patents", nargs="+", required=True, metavar="НОМЕР")

    # ── q2 ──────────────────────────────────────────────────────────────────
    p2 = sub.add_parser("q2", help="Компоненты, похожие на системы других патентов")
    p2.add_argument("--min-score", type=float, default=0.93, metavar="0.93")
    p2.add_argument("--max-score", type=float, default=0.98, metavar="0.98")
    p2.add_argument("--limit",     type=int,   default=10,   metavar="N")
    p2.add_argument("--out",       default="query2_results.txt")

    # ── q3 ──────────────────────────────────────────────────────────────────
    p3 = sub.add_parser("q3", help="Патенты-аналоги по Жаккару (HNSW-индекс)")
    p3.add_argument("--patent",  required=True, metavar="RU...")
    p3.add_argument("--sim",     type=float, default=0.80, metavar="0.80",
                    help="Порог косинусного сходства компонентов (default: 0.80)")
    p3.add_argument("--jaccard", type=float, default=0.20, metavar="0.20",
                    help="Порог Жаккара (default: 0.20)")
    p3.add_argument("--limit",   type=int,   default=10,   metavar="N")
    p3.add_argument("--out",     default="query3_results.txt")

    # ── q4 ──────────────────────────────────────────────────────────────────
    p4 = sub.add_parser("q4", help="Изоморфизм: узлы + рёбра PART_OF (медленнее q3)")
    p4.add_argument("--patent",  required=True, metavar="RU...")
    p4.add_argument("--sim",     type=float, default=0.80, metavar="0.80",
                    help="Порог косинусного сходства компонентов (default: 0.80)")
    p4.add_argument("--jaccard", type=float, default=0.20, metavar="0.20",
                    help="Порог Жаккара по узлам (default: 0.20)")
    p4.add_argument("--limit",   type=int,   default=20,   metavar="N")
    p4.add_argument("--out",     default="query4_results.txt")

    args = parser.parse_args()
    dispatch = {"q1": cmd_q1, "q2": cmd_q2, "q3": cmd_q3, "q4": cmd_q4}

    if args.command not in dispatch:
        parser.print_help()
        sys.exit(1)

    dispatch[args.command](args)


if __name__ == "__main__":
    main()
