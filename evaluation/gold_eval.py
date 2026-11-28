#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Независимая оценка извлечения онтологии на ручном gold-стандарте.

Три уровня метрик:
  1) Entity P/R/F1 по типам: строгий (тип + точный span) и мягкий (перекрытие)
     на уровне упоминаний (mentions) — честная метрика для NER;
     объектный уровень (coref-aware): pred-упоминания выравниваются на gold-объекты.
  2) Relation P/R/F1 по парам сущностей (обе связи выравнены на gold-объекты),
     а не по количеству отношений.
  3) Ontology-level: SYS=1, TR>0, CF>0, доля изолированных узлов, orphan COMPONENT,
     циклы PART_OF, доля валидных графов.

Предсказания (JSONL): {"patent_number", "entities":[{"id","name","type","text","start","end"}],
"relations":[{"from","to","type",...}]} — формат llm_structure конвейера;
для NER-пайплайна конвертируйте его вывод в этот формат (каждый mention = сущность,
relations — по правилам пайплайна). Никакого искусственного добавления SYSTEM.

Пример:
  python gold_eval.py --gold annotations/ --pred mistral_raw.jsonl mistral_autofix.jsonl \
      pipeline.jsonl --report report.txt
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ───────────────────────── загрузка ─────────────────────────

def load_gold(path):
    """Каталог JSON-файлов или один JSONL. Gold-сущность имеет mentions[]."""
    records = {}
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.json")))
    else:
        files = [path]
    for fp in files:
        with open(fp, encoding="utf-8") as f:
            if fp.endswith(".jsonl"):
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        records[rec["patent_number"]] = rec
            else:
                rec = json.load(f)
                records[rec["patent_number"]] = rec
    return records


def load_pred(path):
    records = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                records[rec["patent_number"]] = rec
    return records


def pred_mentions(ent):
    """Pred-сущность: одиночный span (совместимость с llm_structure)."""
    if "mentions" in ent:
        return ent["mentions"]
    return [{"text": ent.get("text", ""), "start": ent.get("start"), "end": ent.get("end")}]


# ───────────────────────── выравнивание ─────────────────────────

def iou(a, b):
    inter = max(0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    if inter == 0:
        return 0.0
    union = (a["end"] - a["start"]) + (b["end"] - b["start"]) - inter
    return inter / union


def contains(a, b):
    return a["start"] <= b["start"] and b["end"] <= a["end"]


def align_entity(ent, gold_entities):
    """Лучший gold-объект того же типа: IoU>=0.5 либо взаимное вложение spans."""
    best, best_score = None, 0.0
    for g in gold_entities:
        if g["type"] != ent["type"]:
            continue
        for pm in pred_mentions(ent):
            for gm in g["mentions"]:
                score = iou(pm, gm)
                if score < 0.5 and not (contains(pm, gm) or contains(gm, pm)):
                    continue
                if score > best_score:
                    best, best_score = g["id"], score
    return best


# ───────────────────────── метрики сущностей ─────────────────────────

def entity_metrics(gold, pred):
    """Строгие/мягкие mention-метрики + объектные (coref-aware) метрики."""
    types = ["SYSTEM", "COMPONENT", "COMPONENT-FUNCTION", "TECH-RESULT"]
    strict = {t: {"tp": 0, "fp": 0, "fn": 0} for t in types}
    lenient = {t: {"tp": 0, "fp": 0, "fn": 0} for t in types}

    for g in gold["entities"]:
        for gm in g["mentions"]:
            hit = any(
                p["type"] == g["type"] and pm["start"] == gm["start"] and pm["end"] == gm["end"]
                for p in pred["entities"] for pm in pred_mentions(p))
            (strict if hit else strict)[g["type"]]["tp" if hit else "fn"] += 1
            hit_l = any(
                p["type"] == g["type"]
                and max(0, min(pm["end"], gm["end"]) - max(pm["start"], gm["start"])) > 0
                for p in pred["entities"] for pm in pred_mentions(p))
            if not hit_l:
                lenient[g["type"]]["fn"] += 1

    for p in pred["entities"]:
        for pm in pred_mentions(p):
            ghit = any(
                g["type"] == p["type"] and gm["start"] == pm["start"] and gm["end"] == pm["end"]
                for g in gold["entities"] for gm in g["mentions"])
            if not ghit:
                strict[p["type"]]["fp"] += 1
            lhit = any(
                g["type"] == p["type"]
                and max(0, min(gm["end"], pm["end"]) - max(gm["start"], pm["start"])) > 0
                for g in gold["entities"] for gm in g["mentions"])
            if lhit:
                lenient[p["type"]]["tp"] += 1
            else:
                lenient[p["type"]]["fp"] += 1

    # объектный уровень
    gold_ids = {g["id"] for g in gold["entities"]}
    hit_objects, aligned_preds = set(), 0
    for p in pred["entities"]:
        gid = align_entity(p, gold["entities"])
        if gid:
            aligned_preds += 1
            hit_objects.add(gid)

    obj = {
        "precision": aligned_preds / len(pred["entities"]) if pred["entities"] else 0.0,
        "recall": len(hit_objects) / len(gold_ids) if gold_ids else 0.0,
    }
    obj["f1"] = prf(obj["precision"], obj["recall"])
    return strict, lenient, obj


def prf(p, r):
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def counts_to_prf(c):
    p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
    r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
    return p, r, prf(p, r)


# ───────────────────────── метрики связей ─────────────────────────

def relation_metrics(gold, pred):
    """Relation считается верной при совпадении типа и BOTH выровненных концов."""
    align = {p["id"]: align_entity(p, gold["entities"]) for p in pred["entities"]}
    gold_rels = {(r["type"], r["from"], r["to"]) for r in gold["relations"]}
    tp = 0
    for r in pred["relations"]:
        gf, gt = align.get(r.get("from")), align.get(r.get("to"))
        if gf and gt and (r.get("type"), gf, gt) in gold_rels:
            tp += 1
    npred = len(pred["relations"])
    ngold = len(gold_rels)
    p = tp / npred if npred else 0.0
    r_ = tp / ngold if ngold else 0.0
    return {"tp": tp, "npred": npred, "ngold": ngold,
            "precision": p, "recall": r_, "f1": prf(p, r_)}


# ───────────────────────── онтологические метрики ─────────────────────────

def has_partof_cycle(relations):
    graph = defaultdict(list)
    for r in relations:
        if r.get("type") == "PART_OF":
            graph[r["from"]].append(r["to"])

    def dfs(node, seen, stack):
        seen.add(node)
        stack.add(node)
        for nb in graph.get(node, []):
            if nb in stack or (nb not in seen and dfs(nb, seen, stack)):
                return True
        stack.discard(node)
        return False

    seen, stack = set(), set()
    return any(n not in seen and dfs(n, seen, stack) for n in list(graph))


def ontology_metrics(struct):
    """struct: entities (с mentions или start/end) + relations."""
    ents = struct["entities"]
    rels = struct["relations"]
    etype = {e["id"]: e["type"] for e in ents}
    n = len(ents)

    partof = defaultdict(set)
    for r in rels:
        if r.get("type") == "PART_OF":
            partof[r["from"]].add(r["to"])
    comps = [e["id"] for e in ents if e["type"] == "COMPONENT"]
    orphans = sum(1 for c in comps if len(partof.get(c, set())) == 0)
    multi_parent = sum(1 for c in comps if len(partof.get(c, set())) > 1)

    connected = set()
    for r in rels:
        connected.add(r.get("from")); connected.add(r.get("to"))
    isolated = sum(1 for e in ents if e["id"] not in connected)

    sys_cnt = sum(1 for e in ents if e["type"] == "SYSTEM")
    tr_cnt = sum(1 for e in ents if e["type"] == "TECH-RESULT")
    cf_cnt = sum(1 for e in ents if e["type"] == "COMPONENT-FUNCTION")
    cyc = has_partof_cycle(rels)

    valid = (sys_cnt == 1 and tr_cnt > 0 and orphans == 0 and multi_parent == 0
             and not cyc and isolated == 0)
    return {
        "n_entities": n, "sys_eq_1": sys_cnt == 1, "tr_gt_0": tr_cnt > 0, "cf_gt_0": cf_cnt > 0,
        "orphan_components": orphans, "multi_parent": multi_parent,
        "isolated": isolated, "isolated_share": isolated / n if n else 0.0,
        "partof_cycle": cyc, "valid": valid,
    }


# ───────────────────────── агрегация и отчёт ─────────────────────────

TYPES = ["SYSTEM", "COMPONENT", "COMPONENT-FUNCTION", "TECH-RESULT"]


def evaluate(gold_records, pred_records, name):
    strict_tot = {t: {"tp": 0, "fp": 0, "fn": 0} for t in TYPES}
    lenient_tot = {t: {"tp": 0, "fp": 0, "fn": 0} for t in TYPES}
    obj_p = obj_r = obj_n = 0.0
    rel_agg = {"tp": 0, "npred": 0, "ngold": 0}
    onto_list = []
    missing = 0

    for pn, gold in gold_records.items():
        pred = pred_records.get(pn)
        if pred is None:
            missing += 1
            continue
        s, l, o = entity_metrics(gold, pred)
        for t in TYPES:
            for k in strict_tot[t]:
                strict_tot[t][k] += s[t][k]
                lenient_tot[t][k] += l[t][k]
        obj_n += 1
        obj_p += o["precision"]
        obj_r += o["recall"]
        rm = relation_metrics(gold, pred)
        for k in rel_agg:
            rel_agg[k] += rm[k]
        onto_list.append(ontology_metrics(pred))

    n = len(onto_list)
    lines = [f"===== {name} ====="]
    if n == 0:
        return "\n".join(lines + ["  нет пересечений с gold"]), {}
    lines.append(f"Оценено патентов: {n}" + (f" (отсутствуют в pred: {missing})" if missing else ""))
    lines.append("")
    lines.append("Entity (mention-level, strict: тип+точный span)")
    lines.append(f"  {'Тип':<20}{'P':>7}{'R':>7}{'F1':>7}   {'F1 мягк.':>8}")
    for t in TYPES:
        p, r, f = counts_to_prf(strict_tot[t])
        pl, rl, fl = counts_to_prf(lenient_tot[t])
        lines.append(f"  {t:<20}{p:>7.3f}{r:>7.3f}{f:>7.3f}   {fl:>8.3f}")
    micro = {k: sum(strict_tot[t][k] for t in TYPES) for k in ("tp", "fp", "fn")}
    p, r, f = counts_to_prf(micro)
    lines.append(f"  {'MICRO':<20}{p:>7.3f}{r:>7.3f}{f:>7.3f}")
    lines.append("")
    lines.append("Entity (object-level, coref-aware)")
    op, orr = obj_p / n, obj_r / n
    lines.append(f"  P={op:.3f}  R={orr:.3f}  F1={prf(op, orr):.3f}")
    lines.append("")
    rp = rel_agg["tp"] / rel_agg["npred"] if rel_agg["npred"] else 0.0
    rr = rel_agg["tp"] / rel_agg["ngold"] if rel_agg["ngold"] else 0.0
    lines.append("Relation (по парам сущностей)")
    lines.append(f"  P={rp:.3f}  R={rr:.3f}  F1={prf(rp, rr):.3f}"
                 f"   (tp={rel_agg['tp']}, pred={rel_agg['npred']}, gold={rel_agg['ngold']})")
    lines.append("")
    lines.append("Ontology-level")
    lines.append(f"  SYS=1: {sum(o['sys_eq_1'] for o in onto_list)}/{n}"
                 f" ({sum(o['sys_eq_1'] for o in onto_list)/n:.1%})")
    lines.append(f"  TR>0:  {sum(o['tr_gt_0'] for o in onto_list)}/{n}"
                 f" ({sum(o['tr_gt_0'] for o in onto_list)/n:.1%})")
    lines.append(f"  CF>0:  {sum(o['cf_gt_0'] for o in onto_list)}/{n}"
                 f" ({sum(o['cf_gt_0'] for o in onto_list)/n:.1%})")
    lines.append(f"  Orphan COMPONENT: {sum(o['orphan_components'] for o in onto_list)}"
                 f" | Multi-parent: {sum(o['multi_parent'] for o in onto_list)}"
                 f" | Циклы PART_OF: {sum(o['partof_cycle'] for o in onto_list)}")
    lines.append(f"  Изолированные узлы (доля): {sum(o['isolated_share'] for o in onto_list)/n:.3f}")
    lines.append(f"  Валидные графы: {sum(o['valid'] for o in onto_list)}/{n}"
                 f" ({sum(o['valid'] for o in onto_list)/n:.1%})")
    summary = {
        "evaluated": n, "missing": missing,
        "entity_strict": {t: dict(zip(("p", "r", "f1"), counts_to_prf(strict_tot[t]))) for t in TYPES},
        "entity_micro": dict(zip(("p", "r", "f1"), counts_to_prf(micro))),
        "entity_object": {"p": op, "r": orr, "f1": prf(op, orr)},
        "relation": {"p": rp, "r": rr, "f1": prf(rp, rr), **rel_agg},
        "ontology": {
            "sys_eq_1": sum(o['sys_eq_1'] for o in onto_list) / n,
            "tr_gt_0": sum(o['tr_gt_0'] for o in onto_list) / n,
            "cf_gt_0": sum(o['cf_gt_0'] for o in onto_list) / n,
            "valid_share": sum(o['valid'] for o in onto_list) / n,
        },
    }
    return "\n".join(lines), summary


def check_gold(records):
    problems_all = 0
    for pn, rec in records.items():
        problems = []
        ents, rels = rec["entities"], rec["relations"]
        ids = {e["id"] for e in ents}
        if sum(1 for e in ents if e["type"] == "SYSTEM") != 1:
            problems.append("SYSTEM != 1")
        for e in ents:
            for m in e.get("mentions", []):
                if "abstract" in rec and rec["abstract"][m["start"]:m["end"]] != m["text"]:
                    problems.append(f"offset {e['id']}: '{m['text']}'")
        for r in rels:
            if r["from"] not in ids or r["to"] not in ids:
                problems.append(f"unknown id in relation {r}")
        triples = [(r["from"], r["to"], r["type"]) for r in rels]
        if len(triples) != len(set(triples)):
            problems.append("дубли связей")
        if problems:
            problems_all += len(problems)
            print(f"  {pn}:")
            for p in problems:
                print(f"    - {p}")
    print(f"Gold проверен: {len(records)} файлов, проблем: {problems_all}")
    return problems_all


# ───────────────────────── selftest ─────────────────────────

def selftest():
    parts, pos = [], 0
    def add(s):
        nonlocal pos
        start = pos
        parts.append(s)
        pos += len(s)
        return {"text": s, "start": start, "end": pos}
    m_sys = add("Насос")
    add(" содержит ")
    m_korp = add("корпус")
    add(" и ")
    m_val1 = add("вал")
    add(". ")
    m_val2 = add("Вал")
    add(" служит ")
    m_cf = add("для отвода тепла")
    add(". Достигается ")
    m_tr = add("повышение КПД")
    add(".")
    text = "".join(parts)

    gold = {"patent_number": "TEST1", "abstract": text, "entities": [
        {"id": "E1", "name": "насос", "type": "SYSTEM", "mentions": [m_sys]},
        {"id": "E2", "name": "корпус", "type": "COMPONENT", "mentions": [m_korp]},
        {"id": "E3", "name": "вал", "type": "COMPONENT", "mentions": [m_val1, m_val2]},
        {"id": "E4", "name": "для отвода тепла", "type": "COMPONENT-FUNCTION", "mentions": [m_cf]},
        {"id": "E5", "name": "повышение КПД", "type": "TECH-RESULT", "mentions": [m_tr]},
    ], "relations": [
        {"from": "E2", "to": "E1", "type": "PART_OF"},
        {"from": "E3", "to": "E1", "type": "PART_OF"},
        {"from": "E3", "to": "E4", "type": "HAS_COMPONENT_FUNCTION"},
        {"from": "E1", "to": "E5", "type": "HAS_TECH_RESULT"},
    ]}

    # FP-упоминание: слово «тепла» внутри CF-фразы
    m_fp = {"text": "тепла", "start": m_cf["end"] - 5, "end": m_cf["end"]}
    pred = {"patent_number": "TEST1", "entities": [
        {"id": "P1", "name": "насос", "type": "SYSTEM", **m_sys},
        {"id": "P2", "name": "корпус", "type": "COMPONENT", **m_korp},
        {"id": "P3", "name": "вал", "type": "COMPONENT", **m_val1},
        {"id": "P4", "name": "вал", "type": "COMPONENT", **m_val2},   # дубль-объект
        {"id": "P5", "name": "тепло", "type": "COMPONENT", **m_fp},   # FP
        {"id": "P6", "name": "для отвода тепла", "type": "COMPONENT-FUNCTION", **m_cf},
        {"id": "P7", "name": "повышение КПД", "type": "TECH-RESULT", **m_tr},
    ], "relations": [
        {"from": "P2", "to": "P1", "type": "PART_OF"},               # TP
        {"from": "P3", "to": "P1", "type": "PART_OF"},               # TP
        {"from": "P4", "to": "P2", "type": "PART_OF"},               # FP (вал→корпус)
        {"from": "P3", "to": "P6", "type": "HAS_COMPONENT_FUNCTION"},# TP
        {"from": "P1", "to": "P7", "type": "HAS_TECH_RESULT"},       # TP
    ]}

    fails = []
    def close(a, b, label, eps=1e-6):
        ok = abs(a - b) < eps
        print(("  PASS  " if ok else "  FAIL  ") + f"{label}: {a:.4f} (ожидалось {b:.4f})")
        if not ok:
            fails.append(label)

    s, l, o = entity_metrics(gold, pred)
    p, r, f = counts_to_prf(s["COMPONENT"])
    close(p, 3/4, "COMPONENT strict P (3/4)")
    close(r, 3/3, "COMPONENT strict R (3/3)")
    close(o["precision"], 6/7, "object P (6/7)")
    close(o["recall"], 5/5, "object R (5/5)")
    p, r, f = counts_to_prf(s["SYSTEM"])
    close(f, 1.0, "SYSTEM F1")
    rm = relation_metrics(gold, pred)
    close(rm["precision"], 4/5, "relation P (4/5)")
    close(rm["recall"], 4/4, "relation R (4/4)")
    om = ontology_metrics(pred)
    print(("  PASS  " if om["sys_eq_1"] else "  FAIL  ") + "ontology SYS=1"); ok = om["sys_eq_1"] or fails.append("sys")
    print(("  PASS  " if om["orphan_components"] == 1 else "  FAIL  ") + "orphan COMPONENT = 1 (P5)")
    if om["orphan_components"] != 1: fails.append("orphan")
    print(("  PASS  " if om["valid"] is False else "  FAIL  ") + "граф невалиден (orphan P5)")
    if om["valid"]: fails.append("valid")
    om_gold = ontology_metrics(gold)
    print(("  PASS  " if om_gold["valid"] else "  FAIL  ") + "gold-граф валиден")
    if not om_gold["valid"]: fails.append("gold valid")

    print("=" * 50)
    if fails:
        print("SELFTEST ПРОВАЛЕН:", fails)
        sys.exit(1)
    print("SELFTEST ПРОЙДЕН")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", help="каталог annotations/ или gold JSONL")
    ap.add_argument("--pred", nargs="*", default=[], help="файлы предсказаний JSONL")
    ap.add_argument("--report", help="файл отчёта (по умолчанию stdout)")
    ap.add_argument("--json", help="JSON-сводка для таблиц статьи")
    ap.add_argument("--check-gold", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.gold:
        ap.error("укажите --gold")

    gold = load_gold(args.gold)
    print(f"Gold: {len(gold)} патентов")
    if args.check_gold:
        if check_gold(gold):
            sys.exit(2)

    sections, summaries = [], {}
    for pred_path in args.pred:
        preds = load_pred(pred_path)
        text_block, summary = evaluate(gold, preds, os.path.basename(pred_path))
        sections.append(text_block)
        if summary:
            summaries[os.path.basename(pred_path)] = summary

    report = "\n\n".join(sections) if sections else "Предсказания не заданы (--pred)."
    print("\n" + report)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(report + "\n")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summaries, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
