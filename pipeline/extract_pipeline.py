# -*- coding: utf-8 -*-
"""
Конвейер «патент → онтологическая структура» — ФИНАЛЬНАЯ ВЕРСИЯ 3, читаемая копия.

Это рефакторинг extract_pipeline_v2.py ТОЛЬКО для читаемости: логика, конфигурация,
промпты, телеметрия и тексты ошибок совпадают с оригиналом. Оригинал не тронут и
остаётся источником истины; все финальные прогоны (Версия 3: 267/280, фильтр
221/227) выполнены оригиналом.

СХЕМА РАБОТЫ (один патент):
  1. Извлечение: реферат + правила онтологии → запрос к Mistral Small 4 → JSON
     с сущностями и связями.
  2. Коррекция: 10 детерминированных операций без обращения к API
     (run_correction_chain).
  3. Валидация: 20 правил онтологии (validate_llm_structure).
  4. Исправляющий запрос: при ошибках — fix-промпт с перечнем нарушений и
     подсказками; модель возвращает контракт точечных исправлений; после
     применения — повторная валидация.
  5. Запись: в Neo4j (режим загрузки) либо успех = пройденная валидация
     (режим сравнения с эталоном).

РЕЖИМЫ (блок КОНФИГУРАЦИЯ ниже):
  NEO4J_ENABLED — запись графа в Neo4j (False: конвейер без БД вообще);
  EVAL_MODE     — вход из эталонных аннотаций gold_standard, вывод в output_eval.

ЗАПУСК:
    python extract_pipeline_v2_readable.py          # как оригинал
Запускать из каталога github_release (промпты и пути относительные).

СОДЕРЖАНИЕ:
    1. Конфигурация и общее состояние
    2. Инициализация промптов
    3. Управление API-ключами
    4. HTTP-клиент модели
    5. Вспомогательные функции
    6. Коррекция: 10 операций
    7. Онтологическая валидация: 20 правил
    8. Исправляющий запрос к модели
    9. Запись в Neo4j
   10. Обработка одного патента
   11. Массовая обработка (точка входа)
"""

import json
import re
import time
import requests
import os
import sys
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from neo4j import GraphDatabase

# ============================================================================
# 1. КОНФИГУРАЦИЯ И ОБЩЕЕ СОСТОЯНИЕ
# ============================================================================

# ── Потокобезопасность ─────────────────────────────────────────────────────
# file_lock      — запись в success.jsonl / errors.jsonl (несколько воркеров);
# checkpoint_lock— запись контрольной точки после каждого документа;
# progress_lock  — счётчики и печать прогресса.
file_lock = Lock()
checkpoint_lock = Lock()
progress_lock = Lock()

# ── Очередь API-ключей (round-robin) ───────────────────────────────────────
# Каждый рабочий ключ кладётся в очередь WORKERS_PER_KEY раз; воркер берёт ключ
# из очереди и после запроса возвращает. Ключ с 401 навсегда уходит в
# failed_keys, ключ с 429 — временно в ratelimited_keys (вернёт монитор).
key_queue = queue.Queue()
failed_keys = set()          # ключи с ошибкой авторизации (401)
ratelimited_keys = set()     # ключи с ограничением темпа (429)
keys_lock = Lock()

# ── Константы онтологии ────────────────────────────────────────────────────
BASE_URI = "http://example.org/patent-component-ontology#"
PREFIX = "patent:"

# Дефисные имена типов (как их пишет модель) → подчёркивания (как в Neo4j).
ENTITY_TYPE_MAP = {
    "SYSTEM": "SYSTEM",
    "COMPONENT": "COMPONENT",
    "COMPONENT-FUNCTION": "COMPONENT_FUNCTION",
    "TECH-RESULT": "TECH_RESULT",
}

RELATION_MAP = {
    "PART-OF": "PART_OF",
    "LOCATED-AT": "LOCATED_AT",
    "CONNECTED-WITH": "CONNECTED_WITH",
    "HAS-COMPONENT-FUNCTION": "HAS_COMPONENT_FUNCTION",
    "IN-MANNER-OF": "IN_MANNER_OF",
    "HAS-TECH-RESULT": "HAS_TECH_RESULT",
}

# ── Провайдер и модель ─────────────────────────────────────────────────────
# С 2026-10-06 ключи Mistral исчерпаны; провайдер — RouterAI (OpenAI-
# совместимый, оплата в рублях). Модель mistralai/mistral-small-2603 —
# Mistral Small 4 через провайдера Mistral (не Venice: там успех 40%).
MISTRAL_API_KEYS = [
    "sk-YSg26-NDvA7XwqWmHCfX4b61TBw_aFG0",   # RouterAI
]

MISTRAL_API_URL  = "https://routerai.ru/api/v1/chat/completions"
MISTRAL_MODEL    = "mistralai/mistral-small-2603"

# ── Промпты финальной Версии 3 ─────────────────────────────────────────────
# main: v3min = оригинальный промт + 4 целевых правила точности;
# fix : v3    = контракт 4 операций исправления + стратегии по категориям.
PROMPT_FILE      = "промты/промт с урезанными атрибутами5_v3min.txt"
FIX_PROMPT_FILE  = "промты/промт исправления ошибок_v3.txt"

# ── Параметры обработки ────────────────────────────────────────────────────
API_REQUEST_TIMEOUT = 120   # сек на HTTP-запрос
WORKERS_PER_KEY     = 4     # параллельных воркеров на ключ
MAX_RETRIES         = 2     # попыток обработки одного патента
FIX_PASSES          = 1     # проходов fix-LLM внутри одной попытки
                         # (мультипасс проверен и отклонён: второй проход
                         # добавляет лишние связи)

# ── Отключённые экспериментальные режимы ───────────────────────────────────
# TWO_STAGE=True: два запроса (сущности, затем связи по списку). Отклонено:
# декомпозиция хуже целостного чтения (эксперимент E1).
TWO_STAGE           = False
STAGE1_PROMPT_FILE  = "промты/промт сущности_v4.txt"
STAGE2_PROMPT_FILE  = "промты/промт связи_v4.txt"

# CF_PASS=True: дополнительный запрос «есть ли фразы-функции» для патентов без
# COMPONENT-FUNCTION. ОТКЛЮЧЕНО по экспертной оценке заказчика 2026-10-08:
# доп. проход функций даёт избыточную разметку (шум). Финал = Версия 3.
CF_PASS             = False
CF_PASS_PROMPT_FILE = "промты/промт функции и соединения_v5.txt"

# ── Режимы работы ──────────────────────────────────────────────────────────
# NEO4J_ENABLED=False — конвейер без Neo4j: Mistral → коррекция → валидация →
# fix-LLM → запись в JSONL. Режим сравнения с эталоном.
# EVAL_MODE=True — вход из эталонных аннотаций GOLD_DIR (реферат из gold-
# файлов), вывод в OUTPUT_DIR; Neo4j принудительно не используется.
NEO4J_ENABLED = False
EVAL_MODE     = True
GOLD_DIR      = "../gold_standard/annotations"
OUTPUT_DIR    = "output_eval" if EVAL_MODE else "output2"

INPUT_FILE     = "patents_data.jsonl"   # используется только при EVAL_MODE=False
SUCCESS_FILE    = f"{OUTPUT_DIR}/success.jsonl"
ERROR_FILE      = f"{OUTPUT_DIR}/errors.jsonl"
CHECKPOINT_FILE = f"{OUTPUT_DIR}/checkpoint.txt"

ONTOLOGY_FILE = "ontology3.ttl"
ONTOLOGY_PATH = "file://" + ONTOLOGY_FILE

# ── Телеметрия постобработки (счётчики для итоговой сводки) ────────────────
STAGE_STATS = {
    # коррекция
    "autofix_cleaned_spans": 0, "autofix_cleaned_names": 0,
    # сырой ответ модели
    "raw_with_errors": 0, "autofix_fully_healed": 0, "autofix_remaining_errors": 0,
    # исправляющий запрос
    "fixllm_saved": 0, "fixllm_failed": 0,
    "fixllm_merged_entities": 0, "fixllm_retyped_entities": 0,
    # CF-проход (отключён)
    "cfpass_added_entities": 0, "cfpass_runs": 0, "cfpass_ok": 0,
    "cfpass_rejected": 0, "cfpass_partial": 0,
}

# ============================================================================
# 2. ИНИЦИАЛИЗАЦИЯ ПРОМПТОВ
# ============================================================================

os.makedirs("output2", exist_ok=True)   # исторический каталог; используется при EVAL_MODE=False

with open(PROMPT_FILE, "r", encoding="utf-8") as f:
    prompt_template = f.read()

with open(FIX_PROMPT_FILE, "r", encoding="utf-8") as f:
    fix_prompt_template = f.read()

with open(STAGE1_PROMPT_FILE, "r", encoding="utf-8") as f:
    stage1_template = f.read()

with open(STAGE2_PROMPT_FILE, "r", encoding="utf-8") as f:
    stage2_template = f.read()

with open(CF_PASS_PROMPT_FILE, "r", encoding="utf-8") as f:
    cf_pass_template = f.read()

# ============================================================================
# 3. УПРАВЛЕНИЕ API-КЛЮЧАМИ
# ============================================================================

def ping_key(api_key: str, timeout: float = 15.0) -> str:
    """Проверка ключа минимальным запросом.
    Возвращает 'ok' | 'auth_error' | 'rate_limit' | 'error'."""
    try:
        resp = requests.post(
            MISTRAL_API_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            json={
                "model": MISTRAL_MODEL,
                "messages": [{"role": "user", "content": "."}],
                "max_tokens": 1,
            },
            timeout=timeout,
        )
        if resp.status_code == 200:
            return "ok"
        elif resp.status_code == 401:
            return "auth_error"
        elif resp.status_code == 429:
            return "rate_limit"
        else:
            return "error"
    except requests.exceptions.RequestException:
        return "error"


def init_keys(keys: list) -> int:
    """Проверяет все ключи и наполняет очередь рабочими (по WORKERS_PER_KEY
    слотов на ключ). Возвращает число рабочих ключей."""
    print("Checking API keys...")
    working = 0
    for key in keys:
        short = key[:8] + "..."
        status = ping_key(key)
        if status == "ok":
            for _ in range(WORKERS_PER_KEY):
                key_queue.put(key)
            working += 1
            print(f"  ✓ {short} — OK (slots: {WORKERS_PER_KEY})")
        elif status == "auth_error":
            with keys_lock:
                failed_keys.add(key)
            print(f"  ✗ {short} — AUTH ERROR (invalid key)")
        elif status == "rate_limit":
            with keys_lock:
                ratelimited_keys.add(key)
            print(f"  ~ {short} — RATE LIMITED (will retry)")
        else:
            print(f"  ? {short} — UNREACHABLE (will retry)")

    print(f"Working keys: {working} | Slots in queue: {key_queue.qsize()}")
    return working


def monitor_keys(keys: list, interval: int = 60):
    """Фоновый поток: раз в interval секунд перепроверяет ключи из
    ratelimited_keys и возвращает восстановившиеся в очередь."""
    def check_loop():
        while True:
            time.sleep(interval)
            with keys_lock:
                to_check = list(ratelimited_keys)
            for key in to_check:
                status = ping_key(key)
                if status == "ok":
                    with keys_lock:
                        ratelimited_keys.discard(key)
                    for _ in range(WORKERS_PER_KEY):
                        key_queue.put(key)
                    short = key[:8] + "..."
                    print(f"\n  KEY RECOVERED: {short} — added back to queue\n")

    t = threading.Thread(target=check_loop, daemon=True)
    t.start()
    return t

# ============================================================================
# 4. HTTP-КЛИЕНТ МОДЕЛИ
# ============================================================================

# RouterAI может отвечать HTTP 200 с телом {"error": ... 429 ...} без "choices"
# (лимит темпа) — поэтому ретраи с паузой живут внутри query_mistral.
MAX_API_ATTEMPTS = 8
RETRY_BASE_DELAY = 8      # сек; экспоненциально 8, 16, 32, 60, 60, ...


def query_mistral(prompt: str) -> tuple:
    """Берёт ключ из очереди, отправляет запрос, возвращает ключ обратно.
    Возвращает (ответ_словарь, использованный_ключ)."""
    start_wait = time.time()
    while key_queue.empty():
        if time.time() - start_wait > 120:
            raise RuntimeError("No API key available for 120s — all keys may be exhausted")
        time.sleep(1)

    api_key = key_queue.get()
    try:
        for attempt in range(1, MAX_API_ATTEMPTS + 1):
            resp = requests.post(
                MISTRAL_API_URL,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                json={
                    "model": MISTRAL_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 6000,
                },
                timeout=API_REQUEST_TIMEOUT,
            )
            if resp.status_code == 401:
                with keys_lock:
                    failed_keys.add(api_key)
                raise RuntimeError(f"Auth error on key {api_key[:8]}...")
            resp.raise_for_status()
            if resp.status_code == 429:
                # лимит темпа — внутренняя пауза и повтор (карантин ключа не
                # нужен: при одном ключе он остановил бы весь конвейер)
                delay = min(RETRY_BASE_DELAY * (2 ** (attempt - 1)), 60)
                print(f"  [api] HTTP 429 (попытка {attempt}/{MAX_API_ATTEMPTS}), пауза {delay}s")
                time.sleep(delay)
                continue
            try:
                data = resp.json()
            except ValueError:
                data = None
            if isinstance(data, dict) and "choices" in data:
                return data, api_key
            # 200 без choices — провайдер лимитирует (429 в теле) или сбой
            delay = min(RETRY_BASE_DELAY * (2 ** (attempt - 1)), 60)
            body = str(data)[:120] if data else resp.text[:120]
            print(f"  [api] нет choices (попытка {attempt}/{MAX_API_ATTEMPTS}), пауза {delay}s: {body}")
            time.sleep(delay)
        raise RuntimeError(f"API не вернул choices за {MAX_API_ATTEMPTS} попыток")
    finally:
        # ключ возвращается в очередь, только если считается здоровым
        with keys_lock:
            if api_key not in failed_keys and api_key not in ratelimited_keys:
                key_queue.put(api_key)

# ============================================================================
# 5. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================

def extract_json_without_think(text: str) -> str:
    """Чистит ответ модели: снимает <think>...</think>, маркировку ```json ... ```."""
    cleaned = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    return cleaned


def extract_llm_text_safe(patent_meta: dict) -> tuple:
    """Достаёт реферат из метаданных патента.
    Возвращает (текст, None) или (None, сообщение_об_ошибке)."""
    try:
        abstract = patent_meta.get("abstract")
        if not abstract or not isinstance(abstract, str) or not abstract.strip():
            return None, "Abstract is empty or missing"
        return abstract.strip(), None
    except Exception as e:
        return None, f"Error extracting abstract: {str(e)}"


def make_iri(patent_number: str, entity_id: str, entity_type: str = None) -> str:
    """IRI узла в Neo4j: свой формат для IPC, персон и технических сущностей."""
    if entity_type == "IPC":
        code_safe = entity_id.replace(" ", "_").replace("/", "_")
        return f"{BASE_URI}IPC_{code_safe}"
    if entity_type in ["Inventor", "Assignee"]:
        return f"{BASE_URI}{patent_number}_{entity_type}_{entity_id}"
    clean_id = entity_id.lstrip("E").lstrip("e")
    return f"{BASE_URI}{patent_number}_E{clean_id}"


def make_patent_iri(patent_number: str) -> str:
    return f"{BASE_URI}Patent_{patent_number}"


def read_checkpoint(filepath: str) -> int:
    """Контрольная точка = номер строки, с которой продолжить. Нет файла — 0."""
    if not os.path.exists(filepath):
        return 0
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            line = f.readline().strip()
            return int(line) if line else 0
    except (ValueError, IOError):
        return 0


def write_checkpoint(filepath: str, line_index: int):
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(str(line_index))
    except IOError as e:
        print(f"Warning: Could not write checkpoint: {e}")


def append_to_jsonl(filepath: str, data: dict):
    try:
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
    except IOError as e:
        print(f"Warning: Could not write to {filepath}: {e}")

# ============================================================================
# 6. КОРРЕКЦИЯ: 10 ОПЕРАЦИЙ (детерминированные, без обращения к API)
# ============================================================================
# Порядок фиксирован — см. run_correction_chain в конце секции.
# Функции идут в том же порядке, с номерами в docstring.

def auto_remove_unknown_types(entities, relations):
    """Операция 1. Удаляет сущности с типами вне ENTITY_TYPE_MAP и связи с
    типами вне RELATION_MAP; связи, ссылающиеся на удалённые сущности,
    тоже удаляются. Обязана выполняться первой в цепочке."""
    valid_entity_types   = set(ENTITY_TYPE_MAP.keys())
    valid_relation_types = set(RELATION_MAP.keys())

    clean_entities = [e for e in entities if e.get("type") in valid_entity_types]
    removed_ids    = {e["id"] for e in entities} - {e["id"] for e in clean_entities}

    clean_relations = [
        r for r in relations
        if r.get("type") in valid_relation_types
        and r.get("from") not in removed_ids
        and r.get("to")   not in removed_ids
    ]

    if removed_ids:
        print(f"    [AUTOFIX] removed {len(removed_ids)} entity(ies) with unknown type: {removed_ids}")
    dropped_rels = len(relations) - len(clean_relations)
    if dropped_rels:
        print(f"    [AUTOFIX] removed {dropped_rels} relation(s) with unknown type or referencing removed entity")

    return clean_entities, clean_relations


# ── Регулярные выражения форматной чистки (операция 2) ─────────────────────
CLEAN_HEAD_PREPS = re.compile(
    r"^(?:с|со|из|в|во|на|к|от|по|за|у|через|перед|под|над|между|при|и)\s+", re.I)
CLEAN_TAIL_VERBS = re.compile(
    r",?\s+(?:содержит\w*|состоящ\w+|выполнен\w*|расположен\w*|установлен\w*|"
    r"закрепл\w+|зафиксирован\w*|снабж\w+|включа\w+|имеющ\w+|поддержив\w+|"
    r"образу\w+|размещ\w+|предназначен\w*|служ\w+|связан\w+|котор\w+|чтобы)$", re.I)
CLEAN_TAIL_REF = re.compile(r"[,\s]*\((?:\d+[A-Za-zА-Яа-я]?(?:\s*,\s*\d+[A-Za-zА-Яа-я]?)*|[A-Za-zА-Яа-я])\)[,.]?$")
CLEAN_TAIL_NUM = re.compile(r",?\s+\d+[A-Za-zа-я]?(?:\s*,\s*\d+[A-Za-zа-я]?)*$")
CLEAN_TAIL_MISC = re.compile(r",?\s+(?:и/или|и|или|с|со|из|в|во|на|к|от|по|за|у|для|при)$", re.I)


def clean_name(n):
    """Имя сущности — без ссылочных номеров, цифр и скобок."""
    n = re.sub(r"\((?:\d+[A-Za-zА-Яа-я]?|[A-Za-zА-Яа-я])\)", " ", n)
    n = re.sub(r"\b\d+[A-Za-zа-я]?\b", " ", n)
    n = re.sub(r"[()]", " ", n)
    return re.sub(r"\s+", " ", n).strip(" ,") or n


def clean_span_text(frag):
    """Срезает ведущие предлоги и «хвосты» (глагольные обороты, ссылочные
    номера, цифры, союзы) до 10 итераций, пока остаётся >= 3 символов."""
    for _ in range(10):
        m = CLEAN_TAIL_VERBS.search(frag) or CLEAN_TAIL_REF.search(frag) \
            or CLEAN_TAIL_NUM.search(frag) or CLEAN_TAIL_MISC.search(frag)
        if m and len(frag[:m.start()].strip()) >= 3:
            frag = frag[:m.start()]
            continue
        m = CLEAN_HEAD_PREPS.match(frag)
        if m and len(frag[m.end():].strip()) >= 3:
            frag = frag[m.end():]
            continue
        break
    return frag


def auto_clean_spans(entities):
    """Операция 2. Форматная нормализация без обращения к тексту патента:
    срез ведущих предлогов, глагольных хвостов и ссылочных номеров в text;
    чистка name. Выполняется ДО дедупликации сущностей (чистые имена лучше
    схлопываются). COMPONENT-FUNCTION не трогаем (их текст и есть функция)."""
    cleaned = []
    for e in entities:
        if e.get("type") != "COMPONENT-FUNCTION":
            old_text = e.get("text", "")
            new_text = clean_span_text(old_text)
            if new_text and new_text != old_text and new_text in old_text:
                off = old_text.index(new_text)
                e = dict(e)
                e["start"] = e.get("start", 0) + off
                e["end"] = e["start"] + len(new_text)
                e["text"] = new_text
                STAGE_STATS["autofix_cleaned_spans"] += 1
        new_name = clean_name(e.get("name", ""))
        if new_name != e.get("name"):
            e = dict(e)
            e["name"] = new_name
            STAGE_STATS["autofix_cleaned_names"] += 1
        cleaned.append(e)
    return cleaned


def auto_remove_invalid_tech_result_relations(entities, relations):
    """Операция 3. TECH_RESULT участвует только в SYSTEM -[HAS-TECH-RESULT]-> TR:
    перевёрнутое направление разворачивается, прочие связи с TR удаляются."""
    tr_ids     = {e["id"] for e in entities if e["type"] == "TECH-RESULT"}
    system_ids = {e["id"] for e in entities if e["type"] == "SYSTEM"}
    if not tr_ids:
        return relations

    clean = []
    for r in relations:
        fr, to, rtype = r.get("from"), r.get("to"), r.get("type")

        if rtype == "HAS-TECH-RESULT":
            # перевёрнутое направление TR→SYSTEM — развернуть
            if fr in tr_ids and to in system_ids:
                r = dict(r)
                r["from"], r["to"] = r["to"], r["from"]
                fr, to = r["from"], r["to"]
            # from должен быть SYSTEM, to — TR; иначе связь удалить
            if fr not in system_ids or to not in tr_ids:
                continue
            clean.append(r)
            continue

        # любая другая связь с участием TR — удалить
        if fr in tr_ids or to in tr_ids:
            continue

        clean.append(r)
    return clean


def auto_remove_invalid_cf_relations(entities, relations):
    """Операция 4. COMPONENT_FUNCTION только как цель COMPONENT -[HCF]-> CF:
    CF не может быть источником; CF как цель допустим только в HCF."""
    cf_ids   = {e["id"] for e in entities if e["type"] == "COMPONENT-FUNCTION"}
    comp_ids = {e["id"] for e in entities if e["type"] == "COMPONENT"}
    if not cf_ids:
        return relations

    clean = []
    for r in relations:
        fr, to, rtype = r.get("from"), r.get("to"), r.get("type")

        if rtype == "HAS-COMPONENT-FUNCTION":
            # from должен быть COMPONENT, to — CF; иначе связь удалить
            if fr not in comp_ids or to not in cf_ids:
                continue
            clean.append(r)
            continue

        if fr in cf_ids:
            continue  # CF как источник — нельзя
        if to in cf_ids:
            continue  # CF как цель другой связи — нельзя

        clean.append(r)
    return clean


def auto_invert_relations(entities, relations):
    """Операция 5. Разворачивает перевёрнутые PART-OF: модель иногда пишет
    SYSTEM -[PART-OF]-> COMPONENT («система — часть компонента»)."""
    etype = {e["id"]: e["type"] for e in entities}
    new_relations = []
    for r in relations:
        if r["type"] != "PART-OF":
            new_relations.append(r)
            continue
        src_type = etype.get(r["from"])
        dst_type = etype.get(r["to"])
        if src_type == "SYSTEM" and dst_type == "COMPONENT":
            r["from"], r["to"] = r["to"], r["from"]
        new_relations.append(r)
    return new_relations


def auto_fix_component_function_direction(entities, relations):
    """Операция 6. Разворачивает перевёрнутые HAS-COMPONENT-FUNCTION:
    правильное направление COMPONENT → COMPONENT_FUNCTION."""
    etype = {e["id"]: e["type"] for e in entities}
    for r in relations:
        if r.get("type") != "HAS-COMPONENT-FUNCTION":
            continue
        if etype.get(r["from"]) == "COMPONENT-FUNCTION" and etype.get(r["to"]) == "COMPONENT":
            r["from"], r["to"] = r["to"], r["from"]
    return relations


def auto_fix_missing_tech_result_links(entities, relations):
    """Операция 7. Добавляет недостающие SYSTEM -[HAS-TECH-RESULT]-> TR
    (от первой SYSTEM к каждому непривязанному TR)."""
    systems = [e["id"] for e in entities if e["type"] == "SYSTEM"]
    tech_results = [e["id"] for e in entities if e["type"] == "TECH-RESULT"]
    if not systems or not tech_results:
        return relations
    linked = {
        r["to"] for r in relations
        if r.get("type") == "HAS-TECH-RESULT" and r.get("from") in systems
    }
    for tr in tech_results:
        if tr not in linked:
            relations.append({
                "from": systems[0], "to": tr,
                "type": "HAS-TECH-RESULT", "text_fragment": "auto-added"
            })
    return relations


def auto_deduplicate_entities(entities, relations):
    """Операция 8. Слияние одноимённых COMPONENT/COMPONENT_FUNCTION (имя после
    нормализации), но ТОЛЬКО когда контекст PART_OF не противоречит:
      - родитель есть у обоих → сливаем, только если родитель общий
        (одноимённые компоненты из разных ветвей иерархии остаются раздельными);
      - родитель есть только у одного → сливаем (заодно чинит «нет PART_OF»);
      - один является предком другого → не сливаем (получился бы цикл).
    После слияния концы связей переписываются, возникшие самопетли удаляются."""
    # текущие родители PART_OF: id_ребёнка -> {id_родителей}
    parents = {}
    for r in relations:
        if r.get("type") == "PART-OF":
            parents.setdefault(r["from"], set()).add(r["to"])

    remap = {}  # старый id → канонический id

    def canon(eid):
        seen = set()
        while eid in remap and eid not in seen:
            seen.add(eid)
            eid = remap[eid]
        return eid

    def canon_parents(eid):
        return {canon(p) for p in parents.get(eid, ())}

    def is_ancestor(a, b):
        # True, если a достижим из b подъёмом по PART_OF
        stack, visited = list(canon_parents(b)), set()
        while stack:
            cur = stack.pop()
            if cur == a:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(canon_parents(cur))
        return False

    name_groups = {}  # нормализованное имя → сущности по порядку
    for e in entities:
        if e["type"] in ("COMPONENT", "COMPONENT-FUNCTION"):
            name_groups.setdefault(e["name"].strip().lower(), []).append(e)

    for group in name_groups.values():
        if len(group) < 2:
            continue
        canonical = group[0]
        for cand in group[1:]:
            cp = canon_parents(cand["id"])
            kp = canon_parents(canonical["id"])
            # разные ветви иерархии — вероятно, разные детали, не сливаем
            if cp and kp and cp.isdisjoint(kp):
                print(f"    [AUTOFIX] dedup kept separate '{cand['name']}' ({cand['id']}): different PART-OF parents")
                continue
            # предок/потомок — слияние создало бы цикл
            if is_ancestor(cand["id"], canonical["id"]) or is_ancestor(canonical["id"], cand["id"]):
                print(f"    [AUTOFIX] dedup kept separate '{cand['name']}' ({cand['id']}): ancestor-descendant in PART-OF")
                continue
            remap[cand["id"]] = canonical["id"]
            parents.setdefault(canonical["id"], set()).update(cp)

    if not remap:
        return entities, relations

    # удалить дубликаты сущностей, оставить канонические
    seen_ids = set()
    new_entities = []
    for e in entities:
        canonical = canon(e["id"])
        if canonical not in seen_ids:
            seen_ids.add(canonical)
            new_entities.append(e)

    # переписать концы связей, убрать самопетли, возникшие от слияния
    new_relations = []
    for r in relations:
        r = dict(r)
        r["from"] = remap.get(r["from"], r["from"])
        r["to"]   = remap.get(r["to"],   r["to"])
        if r["from"] != r["to"]:
            new_relations.append(r)

    return new_entities, new_relations


def auto_fix_multiple_partof(entities, relations):
    """Операция 9. У COMPONENT должен быть ровно один родитель PART_OF:
    остаётся первая связь (порядок списка ≈ порядок чтения моделью), дубликат
    того же родителя удаляется, каждый ДРУГОЙ родитель понижается до
    CONNECTED-WITH (информация о соединении сохраняется)."""
    comp_ids = {e["id"] for e in entities if e["type"] == "COMPONENT"}
    primary = {}  # id_ребёнка -> первый родитель
    new_relations = []

    for r in relations:
        if (r.get("type") != "PART-OF" or r.get("from") not in comp_ids
                or r.get("from") == r.get("to")):
            new_relations.append(r)
            continue
        child, parent = r["from"], r["to"]
        if child not in primary:
            primary[child] = parent
            new_relations.append(r)
        elif parent == primary[child]:
            continue  # дубликат сохранённой связи — удалить
        else:
            demoted = dict(r)
            demoted["type"] = "CONNECTED-WITH"
            new_relations.append(demoted)
            print(f"    [AUTOFIX] PART-OF conflict on {child}: kept '{primary[child]}', '{parent}' demoted to CONNECTED-WITH")

    return new_relations


def auto_deduplicate_relations(relations):
    """Операция 10. Удаляет точные дубликаты троек (from, to, type), сохраняя
    первое вхождение с его text_fragment (MERGE в Neo4j и так схлопнул бы их,
    но так success.jsonl и статистика остаются чистыми)."""
    seen = set()
    new_relations = []
    for r in relations:
        key = (r.get("from"), r.get("to"), r.get("type"))
        if key in seen:
            continue
        seen.add(key)
        new_relations.append(r)
    dropped = len(relations) - len(new_relations)
    if dropped:
        print(f"    [AUTOFIX] removed {dropped} duplicate relation(s)")
    return new_relations


def run_correction_chain(entities, relations):
    """Все 10 операций коррекции в фиксированном порядке. Дополнительных
    обращений к API нет; функции меняют структуры на месте и/или возвращают
    обновлённые списки — порядок вызовов менять нельзя."""
    entities, relations = auto_remove_unknown_types(entities, relations)         # 1
    entities = auto_clean_spans(entities)                                       # 2
    relations = auto_remove_invalid_tech_result_relations(entities, relations)  # 3
    relations = auto_remove_invalid_cf_relations(entities, relations)           # 4
    relations = auto_invert_relations(entities, relations)                      # 5
    relations = auto_fix_component_function_direction(entities, relations)      # 6
    relations = auto_fix_missing_tech_result_links(entities, relations)         # 7
    entities, relations = auto_deduplicate_entities(entities, relations)        # 8
    relations = auto_fix_multiple_partof(entities, relations)                   # 9
    relations = auto_deduplicate_relations(relations)                           # 10
    return entities, relations

# ============================================================================
# 7. ОНТОЛОГИЧЕСКАЯ ВАЛИДАЦИЯ: 20 ПРАВИЛ
# ============================================================================
# Критические (1–3): ровно один SYSTEM; хотя бы один TECH-RESULT; ацикличность
# PART_OF. Порядок сообщений важен: fix-промпт получает их списком, и enrich()
# в секции 8 распознаёт их по префиксу — тексты менять нельзя.
#
# Полный список проверок (номера условные, порядок как в коде):
#   1) нет SYSTEM                    2) несколько SYSTEM
#   3) нет TECH-RESULT               4) TR не связан с SYSTEM
#   5) COMPONENT без PART_OF         6) у COMPONENT несколько родителей
#   7) цикл в PART_OF
#   8) HCF: from не COMPONENT        9) HCF: to не COMPONENT_FUNCTION
#  10) HTR: from не SYSTEM          11) HTR: to не TECH-RESULT
#  12) CF как источник связи        13) к CF не по HCF
#  14) к TR не по HTR               15) TR как источник связи
#  16) изолированная сущность
#  17) у связи нет from             18) у связи нет to
#  19) у связи нет type             20) самопетля (from == to)

def validate_llm_structure(entities, relations):
    """Проверяет структуру по 20 правилам онтологии.
    Возвращает список текстов ошибок (пустой = структура валидна)."""
    errors = []
    systems = [e["id"] for e in entities if e["type"] == "SYSTEM"]

    # правила 1–2: ровно один SYSTEM
    if len(systems) == 0:
        errors.append("No SYSTEM entity found — exactly one SYSTEM is required")
    elif len(systems) > 1:
        errors.append(f"Multiple SYSTEM entities: {systems}")

    # правила 3–4: наличие TECH-RESULT и его привязка к SYSTEM
    tech_results = [e["id"] for e in entities if e["type"] == "TECH-RESULT"]
    if not tech_results:
        errors.append("No TECH-RESULT entity found")
    else:
        linked_tr = {
            r["to"] for r in relations
            if r.get("type") == "HAS-TECH-RESULT" and r.get("from") in systems
        }
        unlinked = [tr for tr in tech_results if tr not in linked_tr]
        if unlinked:
            errors.append(f"TECH_RESULT not linked to SYSTEM: {unlinked}")

    # правила 5–6: у каждого COMPONENT есть ровно один родитель PART_OF
    components = [e["id"] for e in entities if e["type"] == "COMPONENT"]
    partof_parents = {}
    for r in relations:
        if r.get("type") == "PART-OF":
            partof_parents.setdefault(r["from"], set()).add(r["to"])
    for comp_id in components:
        parents = partof_parents.get(comp_id, set())
        if not parents:
            errors.append(f"COMPONENT {comp_id} has no PART_OF relation")
        elif len(parents) > 1:
            errors.append(f"COMPONENT {comp_id} has multiple PART_OF parents: {sorted(parents)}")

    # правило 7: ацикличность PART_OF (поиск в глубину)
    part_of_graph = {}
    for r in relations:
        if r["type"] == "PART-OF":
            part_of_graph.setdefault(r["from"], []).append(r["to"])

    def has_cycle(node, visited, rec_stack):
        visited.add(node); rec_stack.add(node)
        for nb in part_of_graph.get(node, []):
            if nb not in visited:
                if has_cycle(nb, visited, rec_stack):
                    return True
            elif nb in rec_stack:
                return True
        rec_stack.remove(node)
        return False

    visited, rec_stack = set(), set()
    for node in part_of_graph:
        if node not in visited:
            if has_cycle(node, visited, rec_stack):
                errors.append("Cycle detected in PART-OF relations")
                break

    # правила 8–15: домены, диапазоны и роли в связях
    etype      = {e["id"]: e["type"] for e in entities}
    tr_ids     = {e["id"] for e in entities if e["type"] == "TECH-RESULT"}
    cf_ids     = {e["id"] for e in entities if e["type"] == "COMPONENT-FUNCTION"}
    system_ids = set(systems)
    comp_ids   = {e["id"] for e in entities if e["type"] == "COMPONENT"}

    for r in relations:
        rtype = r.get("type")
        fr, to = r.get("from"), r.get("to")

        if rtype == "HAS-COMPONENT-FUNCTION":
            if fr not in comp_ids:
                errors.append(f"HAS-COMPONENT-FUNCTION 'from' must be COMPONENT, got {etype.get(fr)} ({fr})")
            if to not in cf_ids:
                errors.append(f"HAS-COMPONENT-FUNCTION 'to' must be COMPONENT-FUNCTION, got {etype.get(to)} ({to})")

        if rtype == "HAS-TECH-RESULT":
            if fr not in system_ids:
                errors.append(f"HAS-TECH-RESULT 'from' must be SYSTEM, got {etype.get(fr)} ({fr})")
            if to not in tr_ids:
                errors.append(f"HAS-TECH-RESULT 'to' must be TECH-RESULT, got {etype.get(to)} ({to})")

        if fr in cf_ids:
            errors.append(f"COMPONENT_FUNCTION {fr} must not be source of any relation (type={rtype})")

        if to in cf_ids and rtype != "HAS-COMPONENT-FUNCTION":
            errors.append(f"Relation to COMPONENT_FUNCTION {to} must be HAS-COMPONENT-FUNCTION, got {rtype}")

        if to in tr_ids and rtype != "HAS-TECH-RESULT":
            errors.append(f"Relation to TECH_RESULT {to} must be HAS-TECH-RESULT, got {rtype}")

        if fr in tr_ids:
            errors.append(f"TECH_RESULT {fr} must not be source of any relation (type={rtype})")

    # правило 16: изолированные сущности
    connected = set()
    for r in relations:
        connected.add(r["from"]); connected.add(r["to"])
    for e in entities:
        if e["id"] not in connected:
            errors.append(f"Orphan entity: {e['id']} ({e['type']})")

    # правила 17–20: полнота описания связей и отсутствие петель
    for r in relations:
        if "from" not in r: errors.append(f"Relation missing 'from': {r}")
        if "to"   not in r: errors.append(f"Relation missing 'to': {r}")
        if "type" not in r: errors.append(f"Relation missing 'type': {r}")
        if r.get("from") == r.get("to"): errors.append(f"Self-loop: {r.get('from')}")

    return errors

# ============================================================================
# 8. ИСПРАВЛЯЮЩИЙ ЗАПРОС К МОДЕЛИ (fix-LLM)
# ============================================================================
# Модель получает текст реферата, текущую структуру и перечень ошибок
# (обогащённый подсказками-кандидатами) и возвращает КОНТРАКТ точечных
# исправлений, а не повторную разметку:
#   relations_to_add / relations_to_remove — добавить/удалить связи;
#   entities_to_merge                      — слить сущности (merge_into + ids);
#   entity_type_fixes                      — сменить тип сущности;
#   entities_to_add                        — добавить сущности (CF-проход).

def parent_candidates(component_id, entities, limit=5):
    """Подсказка для fix-LLM: SYSTEM + ближайшие по тексту контейнеры."""
    target = next((e for e in entities if e.get("id") == component_id), None)
    tstart = target.get("start", 0) if target else 0
    cands = [e for e in entities
             if e.get("type") in ("SYSTEM", "COMPONENT")
             and e.get("id") != component_id
             and isinstance(e.get("start"), int) and e["start"] <= tstart]
    cands.sort(key=lambda e: -(e["start"]))
    res = [f"{e['id']} ({e.get('name', '')[:30]})" for e in cands[:limit]]
    sys_first = [f"{e['id']} ({e.get('name', '')[:30]})"
                 for e in entities if e.get("type") == "SYSTEM"]
    return ", ".join(dict.fromkeys(sys_first + res))


def fix_with_llm(llm_structure: dict, val_errors: list, llm_text: str):
    """Формирует исправляющий промпт (текст + структура + ошибки с
    подсказками) и возвращает разобранный контракт либо None при сбое."""
    entities = llm_structure.get("entities", [])

    def _short(ids_names):
        return "; ".join(f"{i}={n}" for i, n in ids_names[:8])

    def enrich(err):
        # к ошибке добавляем контекст-кандидаты — не решение, выбор за моделью
        m = re.match(r"COMPONENT (\S+) has no PART_OF", err)
        if m:
            cands = parent_candidates(m.group(1), entities)
            if cands:
                return f"{err} | кандидаты в родители: {cands}"
        m = re.match(r"COMPONENT (\S+) has multiple PART_OF parents: (.+)", err)
        if m:
            return (f"{err} | оставь ОДНОГО родителя: relations_to_remove для "
                    f"лишних PART-OF (кандидаты: {m.group(2)})")
        if err.startswith("Multiple SYSTEM entities:"):
            sys_ids = re.findall(r"E\d+", err)
            info = [(e["id"], e.get("name", "?")) for e in entities if e["id"] in sys_ids]
            return (f"{err} | ровно одна SYSTEM: самую связную оставь SYSTEM, "
                    f"остальные — entities_to_merge в неё ИЛИ entity_type_fixes → COMPONENT "
                    f"(кандидаты: {_short(info)})")
        m = re.match(r"HAS-COMPONENT-FUNCTION 'from' must be COMPONENT, got \S+ \((\S+)\)", err)
        if m:
            comps = [(e["id"], e.get("name", "?")) for e in entities if e["type"] == "COMPONENT"]
            return (f"{err} | entity_type_fixes {m.group(1)} → COMPONENT, ИЛИ замени "
                    f"связь на существующий COMPONENT (есть: {_short(comps)})")
        m = re.match(r"HAS-COMPONENT-FUNCTION 'to' must be COMPONENT-FUNCTION, got \S+ \((\S+)\)", err)
        if m:
            return f"{err} | entity_type_fixes {m.group(1)} → COMPONENT-FUNCTION, ИЛИ удали связь"
        if err.startswith("No TECH-RESULT entity found"):
            return (f"{err} | найди в тексте фразу эффекта/выгоды: entity_type_fixes "
                    f"подходящей сущности → TECH-RESULT, затем relations_to_add "
                    f"HAS-TECH-RESULT от SYSTEM")
        if err.startswith("Cycle detected in PART-OF"):
            po = [f"{r.get('from')}→{r.get('to')}" for r in llm_structure.get("relations", [])
                  if str(r.get("type", "")).upper().replace("_", "-") == "PART-OF"]
            return (f"{err} | разорви цикл: relations_to_remove одной связи PART-OF "
                    f"(текущие PART-OF: {'; '.join(po[:12])})")
        return err

    try:
        prompt = (
            fix_prompt_template
            .replace("{TEXT}", llm_text)
            .replace("{JSON}", json.dumps(llm_structure, ensure_ascii=False, indent=2))
            .replace("{ERRORS}", "\n".join(f"- {enrich(e)}" for e in val_errors))
        )
        raw, _ = query_mistral(prompt)
        text    = extract_json_without_think(raw["choices"][0]["message"]["content"])
        return json.loads(text)
    except Exception as e:
        print(f"    [FIX] failed: {e}")
        return None


def cf_pass_llm(llm_structure: dict, llm_text: str):
    """CF-проход (отключён в финале): отдельный запрос «есть ли фразы-функции»;
    может вернуть entities_to_add (новые CF) + relations_to_add (HCF от
    существующих компонентов)."""
    try:
        prompt = (cf_pass_template
                  .replace("{TEXT}", llm_text)
                  .replace("{JSON}", json.dumps(llm_structure, ensure_ascii=False, indent=2)))
        raw, _ = query_mistral(prompt)
        text = extract_json_without_think(raw["choices"][0]["message"]["content"])
        return json.loads(text)
    except Exception as e:
        print(f"    [CF-PASS] failed: {e}")
        return None


def apply_llm_fix(entities, relations, fix_data):
    """Применяет контракт исправлений к структуре. Порядок важен:
    сначала добавление новых сущностей и удаления (fix-LLM формирует ключи по
    исходным id), затем слияния, затем смена типов, в конце — добавление связей
    (только между существующими id и типами из RELATION_MAP).
    Возвращает (entities, relations, добавлено_связей, удалено_связей)."""
    if not fix_data:
        return entities, relations, 0, 0
    to_add    = fix_data.get("relations_to_add") or fix_data.get("relations") or []
    to_remove = fix_data.get("relations_to_remove") or []
    to_merge  = fix_data.get("entities_to_merge") or []
    to_retype = fix_data.get("entity_type_fixes") or []
    to_add_ents = fix_data.get("entities_to_add") or []
    ids = {e.get("id") for e in entities}

    # 0) добавление сущностей (CF-проход; новые id не должны конфликтовать)
    for ne in to_add_ents:
        nid = ne.get("id")
        if not nid or nid in ids:
            continue
        if ne.get("type") in ENTITY_TYPE_MAP and ne.get("name"):
            entities.append(dict(ne))
            ids.add(nid)
            STAGE_STATS["cfpass_added_entities"] += 1

    # 1) удаления — ПЕРВЫМИ: fix-LLM формирует ключи по исходным id
    removed = 0
    if to_remove:
        drop_keys = {(r.get("from"), r.get("to"), r.get("type")) for r in to_remove
                     if r.get("from") and r.get("to") and r.get("type")}
        before = len(relations)
        relations = [r for r in relations
                     if (r.get("from"), r.get("to"), r.get("type")) not in drop_keys]
        removed = before - len(relations)

    # 2) слияние сущностей: перенаправляем связи, убираем поглощённые,
    #    схлопываем дубликаты троек и самозамыкания, возникшие от слияния
    remap = {}
    for m in to_merge:
        into = m.get("merge_into")
        if into not in ids:
            continue
        for eid in m.get("ids", []):
            if eid in ids and eid != into:
                remap[eid] = into
    if remap:
        STAGE_STATS["fixllm_merged_entities"] += len(remap)
        for r in relations:
            r["from"] = remap.get(r["from"], r["from"])
            r["to"]   = remap.get(r["to"],   r["to"])
        entities = [e for e in entities if e.get("id") not in remap]
        seen, uniq = set(), []
        for r in relations:
            k = (r["from"], r["to"], r["type"])
            if r["from"] != r["to"] and k not in seen:
                seen.add(k)
                uniq.append(r)
        relations = uniq

    # 3) смена типов (например, лишняя SYSTEM → COMPONENT)
    for tf in to_retype:
        if tf.get("id") in ids and tf.get("new_type") in ENTITY_TYPE_MAP:
            for e in entities:
                if e.get("id") == tf.get("id"):
                    e["type"] = tf["new_type"]
                    STAGE_STATS["fixllm_retyped_entities"] += 1

    # 4) добавление связей — без дубликатов, только валидные концы и типы
    existing = {(r.get("from"), r.get("to"), r.get("type")) for r in relations}
    added = 0
    for r in to_add:
        key = (r.get("from"), r.get("to"), r.get("type"))
        if (key not in existing and all(key)
                and key[0] in ids and key[1] in ids
                and r.get("type") in RELATION_MAP):
            relations.append(dict(r))
            existing.add(key)
            added += 1
    return entities, relations, added, removed

# ============================================================================
# 9. ЗАПИСЬ В NEO4J
# ============================================================================

driver = GraphDatabase.driver("bolt://localhost:7689", auth=("neo4j", "testpassword")) if NEO4J_ENABLED else None


def init_neosemantics(session):
    """Настраивает Neosemantics (n10s) и при первом запуске импортирует схему
    онтологии из Turtle-файла."""
    session.run("""
        CREATE CONSTRAINT n10s_unique_uri IF NOT EXISTS
        FOR (r:Resource) REQUIRE r.uri IS UNIQUE
    """)
    try:
        session.run("""
            CALL n10s.graphconfig.init({
                handleVocabUris: "SHORTEN",
                handleRDFTypes: "LABELS",
                applyNeo4jNaming: true,
                keepLangTag: false,
                keepCustomDataTypes: false,
                baseSchemaNamespace: $base_uri,
                baseSchemaPrefix: $prefix
            })
        """, base_uri=BASE_URI, prefix=PREFIX)
        print("✓ Neosemantics config initialized")
    except Exception as e:
        error = str(e).lower()
        if "already" in error or "non-empty" in error or "cannot be changed" in error:
            print("✓ Neosemantics config already exists")
        else:
            raise

    try:
        existing = session.run("MATCH (o:Ontology) RETURN count(o) as cnt").single()
        if existing and existing["cnt"] > 0:
            print("✓ Ontology already loaded")
            return
        resource_count = session.run("MATCH (r:Resource) RETURN count(r) as cnt").single()["cnt"]
        if resource_count > 0:
            print("! Graph has existing data — skipping ontology import")
            return
        result = session.run("""
            CALL n10s.rdf.import.fetch($url, "Turtle", {commitSize: 1000})
            YIELD triplesLoaded RETURN triplesLoaded
        """, url=ONTOLOGY_PATH).single()
        if result and result["triplesLoaded"] > 0:
            print(f"✓ Ontology imported: {result['triplesLoaded']} triples")
    except Exception as e:
        print(f"⚠ Ontology import: {e}")


def import_patent_ontology(session, patent_number: str, metadata: dict, llm_structure: dict):
    """Записывает один патент в Neo4j: библиографию (документ, изобретатели,
    правообладатель, МПК, цитирования) + технические сущности и связи.
    Возвращает (успех, список_ошибок)."""
    errors = []
    entities  = llm_structure.get("entities", [])
    relations = llm_structure.get("relations", [])

    patent_iri = make_patent_iri(patent_number)
    uid_map = {}
    for entity in entities:
        uid_map[entity["id"]] = make_iri(patent_number, entity["id"], entity["type"])

    session.run("""
        MERGE (p:Resource {uri: $patent_iri})
        ON CREATE SET p:patent:PatentDocument,
            p.`rdfs:label` = $title,
            p.`patent:patentNumber` = $patent_number,
            p.`patent:patentAbstract` = $abstract
        ON MATCH SET
            p.`rdfs:label` = $title,
            p.`patent:patentNumber` = $patent_number,
            p.`patent:patentAbstract` = $abstract
    """, patent_iri=patent_iri, title=metadata.get("title", patent_number),
        patent_number=patent_number, abstract=metadata.get("abstract", ""))

    for i, inventor in enumerate(metadata.get("inventors", [])):
        inv_iri = make_iri(patent_number, f"{i+1:03d}", "Inventor")
        session.run("""
            MERGE (inv:Resource {uri: $inv_iri})
            ON CREATE SET inv:patent:Inventor, inv.`rdfs:label` = $name,
                inv.`patent:inventorName` = $name
            WITH inv MATCH (p:Resource {uri: $patent_iri})
            MERGE (p)-[:`patent:HAS_INVENTOR`]->(inv)
        """, inv_iri=inv_iri, name=inventor, patent_iri=patent_iri)

    if metadata.get("currentAssignee"):
        ass_iri = make_iri(patent_number, "001", "Assignee")
        session.run("""
            MERGE (ass:Resource {uri: $ass_iri})
            ON CREATE SET ass:patent:Assignee, ass.`rdfs:label` = $name,
                ass.`patent:assigneeName` = $name
            WITH ass MATCH (p:Resource {uri: $patent_iri})
            MERGE (p)-[:`patent:HAS_ASSIGNEE`]->(ass)
        """, ass_iri=ass_iri, name=metadata["currentAssignee"], patent_iri=patent_iri)

    for ipc_code in metadata.get("classifications", []):
        ipc_iri = make_iri(patent_number, ipc_code, "IPC")
        session.run("""
            MERGE (ipc:Resource {uri: $ipc_iri})
            ON CREATE SET ipc:patent:IPC, ipc.`rdfs:label` = $code,
                ipc.`patent:ipcCode` = $code
            WITH ipc MATCH (p:Resource {uri: $patent_iri})
            MERGE (p)-[:`patent:HAS_IPC`]->(ipc)
        """, ipc_iri=ipc_iri, code=ipc_code, patent_iri=patent_iri)

    for citation in metadata.get("patent_citations", []):
        citation_iri = f"{BASE_URI}Cited_{citation}"
        session.run("""
            MERGE (c:Resource {uri: $citation_iri})
            ON CREATE SET c:patent:CitedPatent, c.`rdfs:label` = $citation
            WITH c MATCH (p:Resource {uri: $patent_iri})
            MERGE (p)-[:`patent:citedPatentNumber`]->(c)
        """, citation_iri=citation_iri, citation=citation, patent_iri=patent_iri)

    system_id = next((e["id"] for e in entities if e["type"] == "SYSTEM"), None)
    for entity in entities:
        etype_raw  = entity["type"]
        etype_neo  = ENTITY_TYPE_MAP.get(etype_raw, etype_raw.replace("-", "_"))
        entity_iri = uid_map[entity["id"]]
        session.run(f"""
            MERGE (n:patent:{etype_neo} {{uri: $entity_iri}})
            ON CREATE SET n:Resource, n.`rdfs:label` = $name,
                n.`patent:originalId` = $orig_id, n.`patent:patentNumber` = $patent_number
            ON MATCH SET n.`rdfs:label` = $name
        """, entity_iri=entity_iri, name=entity["name"],
            orig_id=entity["id"], patent_number=patent_number)
        if entity["id"] == system_id:
            session.run("""
                MATCH (n:Resource {uri: $entity_iri}), (p:Resource {uri: $patent_iri})
                MERGE (n)-[:`patent:DESCRIBED_IN`]->(p)
            """, entity_iri=entity_iri, patent_iri=patent_iri)

    for relation in relations:
        src_id = relation.get("from")
        dst_id = relation.get("to")
        rel_type = RELATION_MAP.get(relation.get("type"), relation.get("type", "").replace("-", "_").upper())
        if src_id not in uid_map or dst_id not in uid_map:
            errors.append(f"Unknown entity in relation: {relation}")
            continue
        session.run(f"""
            MATCH (a:Resource {{uri: $src_iri}}), (b:Resource {{uri: $dst_iri}})
            MERGE (a)-[:`patent:{rel_type}`]->(b)
        """, src_iri=uid_map[src_id], dst_iri=uid_map[dst_id])

    return len(errors) == 0, errors

# ============================================================================
# 10. ОБРАБОТКА ОДНОГО ПАТЕНТА
# ============================================================================

def _query_structure_via_llm(llm_text: str, prompt_tmpl: str, result: dict) -> dict:
    """Извлечение структуры моделью: один запрос, либо два при TWO_STAGE
    (сначала сущности, затем связи по готовому списку).
    Попутно пишет result["key_used"] после каждого запроса к API."""
    if TWO_STAGE:
        # проход 1: только сущности
        prompt = stage1_template.replace("{TEXT}", llm_text)
        raw1, key_used = query_mistral(prompt)
        result["key_used"] = key_used[:8] + "..."
        text1 = extract_json_without_think(raw1["choices"][0]["message"]["content"])
        ents1 = json.loads(text1).get("entities", [])
        # проход 2: связи по готовому списку сущностей
        prompt2 = (stage2_template.replace("{TEXT}", llm_text)
                                  .replace("{ENTITIES}",
                                           json.dumps(ents1, ensure_ascii=False, indent=1)))
        raw2, key_used = query_mistral(prompt2)
        result["key_used"] = key_used[:8] + "..."
        text2 = extract_json_without_think(raw2["choices"][0]["message"]["content"])
        rels2 = json.loads(text2).get("relations", [])
        return {"entities": ents1, "relations": rels2}

    prompt = f"{prompt_tmpl}\n\nРазметь текст:\n{llm_text}"
    raw, key_used = query_mistral(prompt)
    result["key_used"] = key_used[:8] + "..."
    text = extract_json_without_think(raw["choices"][0]["message"]["content"])
    return json.loads(text)


def _measure_raw_errors(entities, relations) -> list:
    """Ошибки валидации СЫРОГО ответа модели (до коррекции) — телеметрия
    вклада коррекции. Валидации передаются копии, оригиналы не трогаются."""
    try:
        raw_errors = validate_llm_structure([dict(e) for e in entities],
                                            [dict(r) for r in relations])
    except Exception:
        raw_errors = ["<raw validation unavailable>"]
    if raw_errors:
        STAGE_STATS["raw_with_errors"] += 1
    return raw_errors


def _patent_already_in_neo4j(patent_number: str) -> bool:
    """Проверка «уже загружен?» (только в режиме записи). При сбое проверки
    считаем, что не загружен, и продолжаем обработку."""
    try:
        with driver.session() as session:
            exists = session.run(
                "MATCH (p:PatentDocument {`patent:patentNumber`: $pn}) RETURN count(p) as cnt",
                pn=patent_number
            ).single()["cnt"]
        return exists > 0
    except Exception as e:
        print(f"  [{patent_number}] Neo4j check failed: {e} — proceeding anyway")
        return False


def run_fix_llm(llm_structure, entities, relations, val_errors, llm_text, patent_number):
    """До FIX_PASSES попыток исправляющего запроса. После каждой: дедупликация
    связей и повторная валидация. Повтор бессмыслен, если контракт ничего не
    изменил. Возвращает (entities, relations, val_errors, saved)."""
    saved = False
    for fix_pass in range(1, FIX_PASSES + 1):
        fix_data = fix_with_llm(llm_structure, val_errors, llm_text)
        entities, relations, added, removed = apply_llm_fix(entities, relations, fix_data)
        relations = auto_deduplicate_relations(relations)
        llm_structure["entities"] = entities
        llm_structure["relations"] = relations
        val_errors = validate_llm_structure(entities, relations)
        if not val_errors:
            STAGE_STATS["fixllm_saved"] += 1
            print(f"  [{patent_number}] Fix OK (pass {fix_pass}, +{added} / -{removed} relations)")
            saved = True
            break
        if not added and not removed:
            break   # fix больше ничего не меняет — повтор не поможет
        if fix_pass < FIX_PASSES:
            print(f"  [{patent_number}] Fix pass {fix_pass}: осталось {len(val_errors)} ошибок, повторяю...")
    if not saved:
        STAGE_STATS["fixllm_failed"] += 1
    return entities, relations, val_errors, saved


def _try_cf_pass(llm_structure, entities, relations, llm_text, patent_number):
    """CF-проход (отключён в финале, CF_PASS=False): для валидной структуры без
    COMPONENT-FUNCTION — отдельный запрос; приёмка целиком, при неудаче —
    жадно по единицам; единица, ломающая валидацию, отбрасывается.
    Возвращает возможно обновлённые (entities, relations)."""
    STAGE_STATS["cfpass_runs"] += 1
    try:
        cf_data = cf_pass_llm(llm_structure, llm_text)
        accepted = False
        if cf_data:
            new_ents = cf_data.get("entities_to_add") or []
            new_rels = cf_data.get("relations_to_add") or []
            if new_ents or new_rels:
                # попытка 1: принять всё сразу
                entities2, relations2, _, _ = apply_llm_fix(entities, relations, cf_data)
                if not validate_llm_structure(entities2, relations2):
                    entities, relations = entities2, relations2
                    accepted = True
                else:
                    # попытка 2 (F2): жадная частичная приёмка по единицам —
                    # каждая новая CF со своими HCF, затем CW-связи по одной;
                    # единица, ломающая валидацию, отбрасывается
                    cur_e = [dict(x) for x in entities]
                    cur_r = [dict(x) for x in relations]
                    for ne in new_ents:
                        trial = {"entities_to_add": [ne],
                                 "relations_to_add": [r for r in new_rels
                                                      if r.get("to") == ne.get("id")]}
                        e2, r2, _, _ = apply_llm_fix(cur_e, cur_r, trial)
                        if not validate_llm_structure(e2, r2):
                            cur_e, cur_r = e2, r2
                    new_ids = {ne.get("id") for ne in new_ents}
                    for r in new_rels:
                        if r.get("to") in new_ids or r.get("from") in new_ids:
                            continue
                        trial = {"relations_to_add": [r]}
                        e2, r2, _, _ = apply_llm_fix(cur_e, cur_r, trial)
                        if not validate_llm_structure(e2, r2):
                            cur_r = r2
                    if len(cur_e) > len(entities) or len(cur_r) > len(relations):
                        entities, relations = cur_e, cur_r
                        STAGE_STATS["cfpass_partial"] += 1
                        accepted = True
        if accepted and not validate_llm_structure(entities, relations):
            llm_structure["entities"] = entities
            llm_structure["relations"] = relations
            STAGE_STATS["cfpass_ok"] += 1
            n_cf = sum(1 for e in entities if e.get("type") == "COMPONENT-FUNCTION")
            print(f"  [{patent_number}] CF-pass: функций теперь {n_cf}")
        else:
            STAGE_STATS["cfpass_rejected"] += 1
    except Exception:
        STAGE_STATS["cfpass_rejected"] += 1
    return entities, relations


def process_single_patent(line_index: int, line: str, prompt_tmpl: str) -> dict:
    """Полный цикл обработки одной патентной записи:
    разбор → извлечение LLM → коррекция → валидация → (при ошибках)
    исправляющий запрос → (опц.) CF-проход → запись.
    Возвращает словарь результата для success.jsonl / errors.jsonl."""
    result = {
        "line_index": line_index,
        "success": False,
        "error": None,
        "patent_number": None,
        "llm_structure": None,
        "metadata": None,
        "key_used": None,
    }

    # ── разбор входной строки ──────────────────────────────────────────
    try:
        patent_meta = json.loads(line)
        result["metadata"] = patent_meta
    except json.JSONDecodeError as e:
        result["error"] = f"JSON parse error: {str(e)}"
        return result

    patent_number = patent_meta.get("pubnum")
    result["patent_number"] = patent_number
    if not patent_number:
        result["error"] = "Missing 'pubnum' field"
        return result

    # ── пропуск уже загруженных (только в режиме записи в Neo4j) ───────
    if NEO4J_ENABLED and _patent_already_in_neo4j(patent_number):
        print(f"  [{patent_number}] Already in Neo4j — skipping")
        result["success"] = True
        result["error"] = None
        result["skipped"] = True
        return result

    llm_text, abstract_error = extract_llm_text_safe(patent_meta)
    if abstract_error:
        result["error"] = abstract_error
        return result

    for attempt in range(1, MAX_RETRIES + 1):
        print(f"  [{patent_number}] Attempt {attempt}/{MAX_RETRIES}")

        # ── извлечение структуры моделью ───────────────────────────────
        try:
            llm_structure = _query_structure_via_llm(llm_text, prompt_tmpl, result)
        except requests.exceptions.ConnectionError as e:
            print(f"\n{'='*90}")
            print(f"FATAL: Network connection error — stopping.")
            print(f"  {e}")
            print(f"{'='*90}")
            os._exit(1)
        except Exception as e:
            result["error"] = f"LLM/JSON error: {str(e)}"
            print(f"  [{patent_number}] Error: {e}")
            continue
        result["llm_structure"] = llm_structure

        # ── коррекция и валидация ──────────────────────────────────────
        try:
            entities  = llm_structure.get("entities", [])
            relations = llm_structure.get("relations", [])
            result["llm_structure_raw"] = {
                "entities": [dict(e) for e in entities],
                "relations": [dict(r) for r in relations],
            }

            raw_errors = _measure_raw_errors(entities, relations)

            entities, relations = run_correction_chain(entities, relations)
            llm_structure["entities"] = entities
            llm_structure["relations"] = relations
            result["llm_structure_autofix"] = {
                "entities": [dict(e) for e in entities],
                "relations": [dict(r) for r in relations],
            }

            val_errors = validate_llm_structure(entities, relations)
            STAGE_STATS["autofix_remaining_errors"] += len(val_errors)
            if not val_errors and raw_errors:
                STAGE_STATS["autofix_fully_healed"] += 1

            if val_errors:
                print(f"  [{patent_number}] Validation failed ({len(val_errors)} errors), sending to fix LLM ({FIX_PASSES} pass max)...")
                entities, relations, val_errors, saved = run_fix_llm(
                    llm_structure, entities, relations, val_errors, llm_text, patent_number)
                if not saved:
                    result["error"] = "; ".join(val_errors)
                    continue
        except Exception as e:
            result["error"] = f"Validation exception: {str(e)}"
            continue

        # ── CF-проход (отключён в финале: CF_PASS=False) ───────────────
        if CF_PASS and not any(e.get("type") == "COMPONENT-FUNCTION" for e in entities):
            entities, relations = _try_cf_pass(
                llm_structure, entities, relations, llm_text, patent_number)

        # ── запись результата ──────────────────────────────────────────
        if NEO4J_ENABLED:
            try:
                with driver.session() as session:
                    ok, errs = import_patent_ontology(session, patent_number, patent_meta, llm_structure)
                if ok:
                    result["success"] = True
                    result["error"] = None
                    return result
                else:
                    result["error"] = "; ".join(errs) if errs else "Import failed (no details)"
            except Exception as db_err:
                result["error"] = f"Database error: {str(db_err)}"
                continue
        else:
            # режим сравнения: Neo4j выключен, успех = пройдена валидация
            result["success"] = True
            result["error"] = None
            return result

    return result

# ============================================================================
# 11. МАССОВАЯ ОБРАБОТКА (точка входа)
# ============================================================================

def load_input_lines() -> list:
    """Вход: EVAL_MODE — рефераты из эталонных аннотаций GOLD_DIR;
    иначе — строки patents_data.jsonl."""
    if EVAL_MODE:
        import glob as _glob
        gold_files = sorted(_glob.glob(os.path.join(GOLD_DIR, "*.json")))
        input_lines = []
        for gf in gold_files:
            try:
                g = json.load(open(gf, encoding="utf-8"))
                if not g.get("abstract"):
                    continue
                input_lines.append(json.dumps({
                    "pubnum": g["patent_number"],
                    "title": g.get("title", ""),
                    "abstract": g["abstract"],
                }, ensure_ascii=False))
            except Exception as e:
                print(f"! пропущен {gf}: {e}")
        print(f"EVAL_MODE: вход из {GOLD_DIR} — {len(input_lines)} патентов; Neo4j выключен")
        return input_lines

    if not os.path.exists(INPUT_FILE):
        print(f"Input file not found: {INPUT_FILE}")
        sys.exit(1)
    with open(INPUT_FILE, "r", encoding="utf-8-sig") as f:
        return [l.rstrip("\n").strip() for l in f if l.strip()]


def print_final_stats(total_time: float, counters: dict):
    """Итоговая сводка: счётчики, время, телеметрия постобработки и
    категории отказов (группировка по первой ключевой фразе ошибки)."""
    total_processed = counters["imported"] + counters["errors_count"]

    print(f"\n{'='*90}")
    print(f"PROCESSING COMPLETE")
    print(f"   Processed:    {total_processed}")
    print(f"   Success:      {counters['imported']} ({counters['imported']/total_processed*100:.1f}%)" if total_processed > 0 else "   Success: 0")
    print(f"   Failed:       {counters['errors_count']} (parse errors: {counters['parse_errors']})")
    print(f"   Time:         {total_time:.1f}s ({total_time/60:.1f} min)")
    if total_time > 0 and total_processed > 0:
        print(f"   Speed:        {total_processed/total_time:.2f} patents/sec")
    print(f"   Checkpoint:   {CHECKPOINT_FILE}")

    print(f"\nPOST-PROCESSING STAGES:")
    for k, v in STAGE_STATS.items():
        print(f"   {k:32} {v}")

    if os.path.exists(ERROR_FILE):
        cats = {}
        with open(ERROR_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    errs = json.loads(line).get("error") or []
                except Exception:
                    continue
                for e in errs if isinstance(errs, list) else [str(errs)]:
                    key = re.split(r"[;:]", str(e), 1)[0].strip()[:60]
                    cats[key] = cats.get(key, 0) + 1
        for k, v in sorted(cats.items(), key=lambda x: -x[1])[:10]:
            print(f"   FAIL {v:5} × {k}")
    print(f"{'='*90}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    input_lines = load_input_lines()

    # ── 1. Ключи ───────────────────────────────────────────────────────
    working = init_keys(MISTRAL_API_KEYS)
    if working == 0:
        print("No working API keys. Exiting.")
        sys.exit(1)

    monitor_keys(MISTRAL_API_KEYS, interval=60)

    num_workers = key_queue.qsize()
    print(f"Total worker slots: {num_workers}")

    # ── 2. Контрольная точка ───────────────────────────────────────────
    start_line = read_checkpoint(CHECKPOINT_FILE)
    print(f"Checkpoint: starting from line {start_line}")
    total_lines = len(input_lines)

    # ── 3. Neo4j (только в режиме загрузки) ────────────────────────────
    if NEO4J_ENABLED:
        with driver.session() as session:
            init_neosemantics(session)

    # ── 4. Счётчики ────────────────────────────────────────────────────
    counters   = {"imported": 0, "errors_count": 0, "parse_errors": 0}
    start_time = time.time()
    pending_count = total_lines - start_line

    print(f"Starting: ~{pending_count} patents | workers={num_workers} | MAX_RETRIES={MAX_RETRIES}")
    print(f"{'─'*90}")

    # ── 5. Параллельная обработка ──────────────────────────────────────
    with ThreadPoolExecutor(max_workers=num_workers) as executor:

        def handle_result(future, idx):
            """Колбэк завершённого патента: запись в success/errors, чекпоинт,
            прогресс. Любое неожиданное исключение уходит в errors.jsonl."""
            try:
                result = future.result()
                with file_lock:
                    if result["success"]:
                        append_to_jsonl(SUCCESS_FILE, {
                            "line_index":    result["line_index"],
                            "patent_number": result["patent_number"],
                            "processed_at":  time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "metadata":      result["metadata"],
                            "llm_structure_raw": result.get("llm_structure_raw"),
                            "llm_structure_autofix": result.get("llm_structure_autofix"),
                            "llm_structure": result["llm_structure"],
                            "key_used":      result.get("key_used"),
                        })
                        with progress_lock:
                            counters["imported"] += 1
                        print(f"✓ {result['patent_number']} | Line {idx} | key={result.get('key_used')} — SUCCESS")
                    else:
                        append_to_jsonl(ERROR_FILE, {
                            "line_index":    result["line_index"],
                            "patent_number": result["patent_number"],
                            "error":         [result["error"] or "Unknown error"],
                            "processed_at":  time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "metadata":      result["metadata"],
                            "llm_structure": result["llm_structure"],
                            "llm_structure_raw": result.get("llm_structure_raw"),
                        })
                        with progress_lock:
                            counters["errors_count"] += 1
                            if result["llm_structure"] is None:
                                counters["parse_errors"] += 1
                        print(f"✗ {result['patent_number']} | Line {idx} — ERROR: {(result['error'] or '')[:100]}")

                with checkpoint_lock:
                    write_checkpoint(CHECKPOINT_FILE, idx + 1)

                with progress_lock:
                    elapsed   = time.time() - start_time
                    processed = counters["imported"] + counters["errors_count"]
                    speed     = processed / elapsed if elapsed > 0 else 0
                    remaining = pending_count - processed
                    eta       = remaining / speed if speed > 0 and remaining > 0 else 0
                    print(f"│ [{processed}/{pending_count}] OK:{counters['imported']} ERR:{counters['errors_count']} | {speed:.2f} pat/s | ETA:{eta:.0f}s | queue={key_queue.qsize()}")
                    print(f"{'─'*90}")

            except Exception as e:
                print(f"✗ Unexpected error on line {idx}: {e}")
                with file_lock:
                    append_to_jsonl(ERROR_FILE, {
                        "line_index": idx,
                        "error": f"Unexpected: {str(e)}",
                        "processed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    })
                with progress_lock:
                    counters["errors_count"] += 1

        for idx, line in enumerate(input_lines):
            if idx < start_line:
                continue
            line = line.strip()
            if not line:
                continue
            future = executor.submit(process_single_patent, idx, line, prompt_template)
            future.add_done_callback(lambda f, i=idx: handle_result(f, i))

    # ── 6–7. Итоговая статистика и телеметрия ──────────────────────────
    print_final_stats(time.time() - start_time, counters)


if __name__ == "__main__":
    main()
