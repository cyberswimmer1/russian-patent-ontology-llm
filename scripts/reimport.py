"""
reimport.py — перепроверка и повторная загрузка патентов из output_eval/success.jsonl.

Что делает:
  1. Читает output_eval/success.jsonl
  2. Удаляет дубли по patent_number (оставляет первое вхождение)
  3. Для каждого патента запускает весь pipeline автофиксов + валидацию из финал_multi.py
  4. Пропускает если уже загружен в Neo4j
  5. Загружает валидные патенты в Neo4j
  6. Сохраняет отчёт: reimport_errors.jsonl, reimport_skipped.jsonl

Запуск:
    python reimport.py
    python reimport.py --dry-run      # только проверка без загрузки
    python reimport.py --force        # перезаписывать уже загруженные
"""

import json
import sys
import argparse
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from neo4j import GraphDatabase

# ── Импортируем логику из финал_multi.py ─────────────────────────────────
# Добавляем папку проекта в путь (на случай запуска из другой директории)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from extract_pipeline import (
    auto_remove_invalid_tech_result_relations,
    auto_remove_invalid_cf_relations,
    auto_invert_relations,
    auto_fix_component_function_direction,
    auto_fix_missing_tech_result_links,
    validate_llm_structure,
    import_patent_ontology,
    make_patent_iri,
    BASE_URI,
)

# ── Настройки ─────────────────────────────────────────────────────────────
INPUT_FILE        = "output_eval/success.jsonl"
ERRORS_FILE       = "output_eval/reimport_errors.jsonl"
SKIPPED_FILE      = "output_eval/reimport_skipped.jsonl"

NEO4J_URI         = "bolt://localhost:7689"
NEO4J_USER        = "neo4j"
NEO4J_PASSWORD    = "testpassword"

WORKERS           = 1   # параллельных потоков (Neo4j I/O-bound → потоки эффективны)


# ── Утилиты ───────────────────────────────────────────────────────────────

def _progress(current: int, total: int, prefix: str = "") -> None:
    pct   = current / total * 100 if total else 0
    bar   = "#" * int(pct / 2) + "-" * (50 - int(pct / 2))
    print(f"\r{prefix}[{bar}] {current}/{total} ({pct:.1f}%)", end="", flush=True)


def append_jsonl(path: str, data: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def patent_exists(session, patent_number: str) -> bool:
    result = session.run(
        "MATCH (p:Resource {`patent:patentNumber`: $pn}) RETURN count(p) AS cnt",
        pn=patent_number,
    ).single()
    return result["cnt"] > 0 if result else False


# ── Шаг 1: Чтение и дедупликация ─────────────────────────────────────────

def load_and_deduplicate(input_file: str) -> tuple[list[dict], int, int]:
    """
    Читает success.jsonl, возвращает (уникальные записи, всего строк, дублей).
    Сохраняет порядок: первое вхождение каждого patent_number.
    """
    seen:    OrderedDict[str, dict] = OrderedDict()
    total    = 0
    dupe_cnt = 0

    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            pn = record.get("patent_number") or record.get("patent", {}).get("patentNumber")
            if not pn:
                continue

            if pn in seen:
                dupe_cnt += 1
            else:
                seen[pn] = record

    return list(seen.values()), total, dupe_cnt


# ── Шаг 2: Pipeline автофиксов + валидация ───────────────────────────────

def run_pipeline(record: dict) -> tuple[dict, list[str]]:
    """
    Запускает автофиксы и валидацию.
    Возвращает (исправленная структура, список ошибок).
    """
    llm = record.get("llm_structure") or record.get("structure", {})
    entities  = list(llm.get("entities", []))
    relations = list(llm.get("relations", []))

    # Автофиксы (порядок важен — как в финал_multi.py)
    relations = auto_remove_invalid_tech_result_relations(entities, relations)
    relations = auto_remove_invalid_cf_relations(entities, relations)
    relations = auto_invert_relations(entities, relations)
    relations = auto_fix_component_function_direction(entities, relations)
    relations = auto_fix_missing_tech_result_links(entities, relations)

    errors = validate_llm_structure(entities, relations)

    fixed_structure = {"entities": entities, "relations": relations}
    return fixed_structure, errors


# ── Основной цикл ─────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Повторная загрузка патентов из success.jsonl")
    parser.add_argument("--dry-run", action="store_true",
                        help="Только проверка, без записи в Neo4j")
    parser.add_argument("--force", action="store_true",
                        help="Перезаписывать уже загруженные патенты")
    args = parser.parse_args()

    if not os.path.exists(INPUT_FILE):
        print(f"Файл не найден: {INPUT_FILE}")
        sys.exit(1)

    os.makedirs("output_eval", exist_ok=True)

    # Очищаем выходные файлы
    open(ERRORS_FILE,  "w").close()
    open(SKIPPED_FILE, "w").close()

    # ── 1. Дедупликация ───────────────────────────────────────────────────
    print(f"Читаем {INPUT_FILE}...")
    records, total_lines, dupe_cnt = load_and_deduplicate(INPUT_FILE)
    print(f"  Строк в файле:  {total_lines}")
    print(f"  Дублей удалено: {dupe_cnt}")
    print(f"  Уникальных:     {len(records)}")

    if dupe_cnt > 0:
        # Перезаписываем файл без дублей
        backup = INPUT_FILE + ".bak"
        os.replace(INPUT_FILE, backup)
        with open(INPUT_FILE, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  Файл перезаписан без дублей (резервная копия: {backup})")

    if args.dry_run:
        print("\n[DRY-RUN] Подключение к Neo4j не выполняется.\n")
        driver = None
    else:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        print(f"\nNeo4j: {NEO4J_URI}")

    # ── 2. Обработка ─────────────────────────────────────────────────────
    counters = {"loaded": 0, "skipped": 0, "invalid": 0, "errors": 0}
    counters_lock = Lock()
    done_count    = [0]           # список чтобы мутировать из вложенной функции

    total = len(records)
    print(f"\nОбработка {total} патентов (workers={WORKERS if not args.dry_run else 1})...\n")

    def process_one(record: dict) -> None:
        patent_number = (
            record.get("patent_number")
            or record.get("patent", {}).get("patentNumber", "UNKNOWN")
        )
        metadata = record.get("metadata") or record.get("patent") or {}

        def count(key: str, jsonl_path: str = None, data: dict = None) -> None:
            with counters_lock:
                counters[key] += 1
                done_count[0] += 1
                _progress(done_count[0], total,
                          prefix=f"  [L:{counters['loaded']} S:{counters['skipped']} "
                                 f"E:{counters['invalid']+counters['errors']}] ")
            if jsonl_path and data:
                append_jsonl(jsonl_path, data)

        # Пропуск уже загруженных
        if not args.force and driver:
            with driver.session() as session:
                if patent_exists(session, patent_number):
                    count("skipped", SKIPPED_FILE,
                          {"patent_number": patent_number, "reason": "already_in_neo4j"})
                    return

        # Pipeline (CPU — быстро, потокобезопасно)
        try:
            fixed_structure, val_errors = run_pipeline(record)
        except Exception as e:
            count("errors", ERRORS_FILE,
                  {"patent_number": patent_number, "error": f"pipeline: {e}"})
            return

        if val_errors:
            count("invalid", ERRORS_FILE,
                  {"patent_number": patent_number, "validation_errors": val_errors})
            return

        # Загрузка в Neo4j
        if args.dry_run:
            count("loaded")
            return

        try:
            with driver.session() as session:
                ok, import_errors = import_patent_ontology(
                    session, patent_number, metadata, fixed_structure
                )
            if ok:
                count("loaded")
            else:
                count("errors", ERRORS_FILE,
                      {"patent_number": patent_number, "import_errors": import_errors})
        except Exception as e:
            count("errors", ERRORS_FILE,
                  {"patent_number": patent_number, "error": f"neo4j: {e}"})

    workers = 1 if args.dry_run else WORKERS
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_one, rec): rec for rec in records}
        for future in as_completed(futures):
            exc = future.exception()
            if exc:
                with counters_lock:
                    counters["errors"] += 1

    print()  # новая строка после прогресс-бара

    # ── 3. Итог ───────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("ИТОГ:")
    print(f"  Загружено:        {counters['loaded']}")
    print(f"  Пропущено (есть): {counters['skipped']}")
    print(f"  Невалидные:       {counters['invalid']}")
    print(f"  Ошибки Neo4j:     {counters['errors']}")
    if counters["invalid"] or counters["errors"]:
        print(f"\n  Детали ошибок:  {ERRORS_FILE}")
    if counters["skipped"]:
        print(f"  Пропущенные:    {SKIPPED_FILE}")
    if args.dry_run:
        print("\n  [DRY-RUN] В Neo4j ничего не записано.")

    if driver:
        driver.close()


if __name__ == "__main__":
    main()
