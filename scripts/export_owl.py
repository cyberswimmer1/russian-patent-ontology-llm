# export_full_ontology.py — полная замена export_with_rdflib()
import re
import time
from neo4j import GraphDatabase
from rdflib import Graph, Namespace, Literal, URIRef, RDF, RDFS, OWL, XSD

# === НАСТРОЙКИ ===
NEO4J_URI = "bolt://localhost:7689"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "testpassword"
BASE_URI = "http://example.org/patent-component-ontology#"
ONTOLOGY_FILE = "ontology4.ttl"
OUTPUT_TTL = "2_exported_patents_v3.6_full.ttl"  # ← само-содержательный файл
OUTPUT_OWL = "2_exported_patents_v3.6_full.owl"

def export_full_ontology():
    """Экспорт: онтология + данные в один валидный файл"""
    
    # 1. Загружаем онтологию из файла
    print(f"📥 Loading ontology from {ONTOLOGY_FILE}...")
    full_graph = Graph()
    full_graph.parse(ONTOLOGY_FILE, format="turtle")
    print(f"   ✓ Ontology: {len(full_graph)} triples")
    
    # 2. Биндинги для удобного доступа
    PATENT = Namespace(BASE_URI)
    full_graph.bind("", PATENT)
    full_graph.bind("owl", OWL)
    full_graph.bind("rdf", RDF)
    full_graph.bind("rdfs", RDFS)
    full_graph.bind("xsd", XSD)
    
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    with driver.session() as session:
        
        # === Метаданные экспорта (добавляем к онтологии) ===
        exported_onto = PATENT[f"ExportedData_{time.strftime('%Y%m%d')}"]
        full_graph.add((exported_onto, RDF.type, OWL.Ontology))
        full_graph.add((exported_onto, RDFS.label, Literal("Exported Patent Data")))
        full_graph.add((exported_onto, RDFS.comment, 
                       Literal(f"Экспорт из Neo4j на {time.strftime('%Y-%m-%d %H:%M:%S')}")))
        # Не добавляем owl:imports — онтология уже включена!
        
        # === 1. Патенты ===
        for row in session.run("""
            MATCH (p:Resource:patent:PatentDocument)
            WHERE p.`patent:patentNumber` IS NOT NULL
            RETURN p.uri, p.`patent:patentNumber`, p.`rdfs:label`, 
                   p.`patent:patentAbstract`, p.`patent:technicalField`,
                   p.`patent:patentPublicationDate`
        """):
            uri = URIRef(row["p.uri"])
            full_graph.add((uri, RDF.type, PATENT.PatentDocument))
            if row["p.`rdfs:label`"]:
                full_graph.add((uri, RDFS.label, Literal(row["p.`rdfs:label`"])))
            if row["p.`patent:patentNumber`"]:
                full_graph.add((uri, PATENT.patentNumber, Literal(row["p.`patent:patentNumber`"])))
            if row["p.`patent:patentAbstract`"]:
                full_graph.add((uri, PATENT.patentAbstract, Literal(row["p.`patent:patentAbstract`"])))
            if row["p.`patent:technicalField`"]:
                full_graph.add((uri, PATENT.technicalField, Literal(row["p.`patent:technicalField`"])))
            if row["p.`patent:patentPublicationDate`"]:
                full_graph.add((uri, PATENT.patentPublicationDate, 
                               Literal(row["p.`patent:patentPublicationDate`"], datatype=XSD.date)))
        
        # === 2. Технические сущности ===
        for row in session.run("""
            MATCH (n:Resource)
            WHERE ANY(l IN labels(n) WHERE l IN ['SYSTEM','COMPONENT','COMPONENT_FUNCTION','TECH_RESULT'])
            AND n.uri IS NOT NULL AND n.`patent:patentNumber` IS NOT NULL
            RETURN n.uri, n.`rdfs:label`, n.`patent:originalId`, n.`patent:textSpan`,
                   [l IN labels(n) WHERE l IN ['SYSTEM','COMPONENT','COMPONENT_FUNCTION','TECH_RESULT']][0] AS cls,
                   n.`patent:patentNumber` AS pnum
        """):
            uri = URIRef(row["n.uri"])
            cls = PATENT[row["cls"]]
            full_graph.add((uri, RDF.type, cls))
            if row["n.`rdfs:label`"]:
                full_graph.add((uri, RDFS.label, Literal(row["n.`rdfs:label`"])))
            if row["n.`patent:originalId`"]:
                full_graph.add((uri, PATENT.originalId, Literal(row["n.`patent:originalId`"])))
            if row["n.`patent:textSpan`"]:
                full_graph.add((uri, PATENT.textSpan, Literal(row["n.`patent:textSpan`"])))
            # Связь с патентом (только для SYSTEM)
            if row["cls"] == "SYSTEM":
                patent_uri = PATENT[f"Patent_{row['pnum']}"]
                full_graph.add((uri, PATENT.DESCRIBED_IN, patent_uri))
        
        # === 3. Библиографические сущности ===
        for row in session.run("""
            MATCH (n:Resource)
            WHERE ANY(l IN labels(n) WHERE l IN ['Inventor','Assignee','IPC'])
            AND n.uri IS NOT NULL
            RETURN n.uri, n.`rdfs:label`, 
                   CASE 
                     WHEN 'Inventor' IN labels(n) THEN 'inventorName'
                     WHEN 'Assignee' IN labels(n) THEN 'assigneeName'
                     WHEN 'IPC' IN labels(n) THEN 'ipcCode'
                   END AS prop
        """):
            uri = URIRef(row["n.uri"])
            if "Inventor" in str(uri):
                full_graph.add((uri, RDF.type, PATENT.Inventor))
                if row["n.`rdfs:label`"]:
                    full_graph.add((uri, PATENT.inventorName, Literal(row["n.`rdfs:label`"])))
            elif "Assignee" in str(uri):
                full_graph.add((uri, RDF.type, PATENT.Assignee))
                if row["n.`rdfs:label`"]:
                    full_graph.add((uri, PATENT.assigneeName, Literal(row["n.`rdfs:label`"])))
            elif "IPC" in str(uri):
                full_graph.add((uri, RDF.type, PATENT.IPC))
                if row["n.`rdfs:label`"]:
                    full_graph.add((uri, PATENT.ipcCode, Literal(row["n.`rdfs:label`"])))
            if row["n.`rdfs:label`"]:
                full_graph.add((uri, RDFS.label, Literal(row["n.`rdfs:label`"])))
        
        # === 4а. citedPatentNumber — DatatypeProperty, экспортируем как строковый литерал ===
        for row in session.run("""
            MATCH (p:Resource:patent:PatentDocument)-[:`patent:citedPatentNumber`]->(c:Resource)
            WHERE p.uri IS NOT NULL AND c.`rdfs:label` IS NOT NULL
            RETURN p.uri, c.`rdfs:label` AS cited_num
        """):
            subj = URIRef(row["p.uri"])
            full_graph.add((subj, PATENT.citedPatentNumber, Literal(row["cited_num"])))

        # === 4. Отношения между техническими сущностями (только object properties) ===
        for row in session.run("""
            MATCH (a:Resource)-[r]->(b:Resource)
            WHERE type(r) STARTS WITH 'patent:'
            AND type(r) <> 'patent:citedPatentNumber'
            AND a.uri IS NOT NULL AND b.uri IS NOT NULL
            RETURN a.uri, type(r) AS pred, b.uri
        """):
            subj = URIRef(row["a.uri"])
            obj = URIRef(row["b.uri"])
            pred_name_raw = row["pred"].split(":")[-1]
            pred_name = sanitize_for_uri(pred_name_raw)  # ваша функция санитизации
            # Маппинг известных исправлений
            known_mapping = {
                "HAS_TEHNICHESKIJ_REZULTAT": "HAS_TECH_RESULT",
                "ATTRIBUTE_DLYA": "ATTRIBUTE_FOR",
            }
            pred_name = known_mapping.get(pred_name, pred_name)
            pred = PATENT[pred_name]
            full_graph.add((subj, pred, obj))
        
        # === 5. Cross-domain связи ===
        for row in session.run("""
            MATCH (p:Resource:patent:PatentDocument)-[r]->(t:Resource)
            WHERE type(r) IN ['patent:HAS_INVENTOR','patent:HAS_ASSIGNEE','patent:HAS_IPC']
            RETURN p.uri, type(r) AS pred, t.uri
        """):
            subj = URIRef(row["p.uri"])
            obj = URIRef(row["t.uri"])
            pred_name_raw = row["pred"].split(":")[-1]
            pred_name = sanitize_for_uri(pred_name_raw)
            pred = PATENT[pred_name]
            full_graph.add((subj, pred, obj))
    
    driver.close()
    
    # === Сохранение: онтология + данные в одном файле ===
    # Формат "turtle" для читаемости, "xml" для OWL-совместимости
    full_graph.serialize(destination=OUTPUT_TTL, format="turtle")
    full_graph.serialize(destination=OUTPUT_OWL, format="xml")

    print(f"\n✅ Экспорт завершён (само-содержательные файлы):")
    print(f"   📄 Turtle: {OUTPUT_TTL} ({len(full_graph)} triples)")
    print(f"   🦉 OWL/RDF-XML: {OUTPUT_OWL} ({len(full_graph)} triples)")
    print(f"   📚 Включено: определения классов, свойств, ограничений + данные")

    check_consistency(full_graph)

    return full_graph


def check_consistency(g):
    """
    Проверяет OWL-консистентность графа через owlrl.
    Выявляет нарушения disjointWith, domain/range, restrictions.

    Установка: pip install owlrl
    """
    try:
        import owlrl
    except ImportError:
        print("\n⚠️  owlrl не установлен. Пропуск проверки консистентности.")
        print("   Установите: pip install owlrl")
        return

    import threading, sys, time
    from rdflib import OWL, RDF, Graph as RDFGraph

    print(f"\n🔍 Проверка консистентности онтологии ({len(g)} троек)...")

    # ── Копируем граф ──────────────────────────────────────────
    sys.stdout.write("   [1/4] Копирование графа... ")
    sys.stdout.flush()
    t0 = time.time()
    check_g = RDFGraph()
    for triple in g:
        check_g.add(triple)
    print(f"готово ({time.time()-t0:.1f}с)")

    # ── Spinner для reasoner (долгая операция) ─────────────────
    done_flag = threading.Event()

    def spinner():
        frames = ["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"]
        i = 0
        start = time.time()
        while not done_flag.is_set():
            elapsed = time.time() - start
            sys.stdout.write(f"\r   [2/4] OWL RL reasoning... {frames[i % len(frames)]} {elapsed:.0f}с  ")
            sys.stdout.flush()
            time.sleep(0.1)
            i += 1
        sys.stdout.write("\r" + " " * 55 + "\r")
        sys.stdout.flush()

    spin_thread = threading.Thread(target=spinner, daemon=True)
    spin_thread.start()

    t0 = time.time()
    error = None
    try:
        owlrl.DeductiveClosure(
            owlrl.OWLRL_Semantics,
            rdfs_closure=False,
            axiomatic_triples=False,
            datatype_axioms=False,
        ).expand(check_g)
    except owlrl.InconsistentOntology as e:
        error = ("inconsistent", str(e))
    except Exception as e:
        error = ("error", str(e))
    finally:
        done_flag.set()
        spin_thread.join()

    reasoning_time = time.time() - t0
    print(f"   [2/4] OWL RL reasoning... готово ({reasoning_time:.1f}с, "
          f"{len(check_g)} троек после инференса)")

    if error:
        kind, msg = error
        if kind == "inconsistent":
            print(f"   ❌ ОНТОЛОГИЯ НЕСОСТОЯТЕЛЬНА: {msg}")
        else:
            print(f"   ⚠️  Ошибка reasoner: {msg}")
        return

    # ── Проверки ───────────────────────────────────────────────
    sys.stdout.write("   [3/4] Проверка owl:Nothing... ")
    sys.stdout.flush()
    instances_of_nothing = list(check_g.subjects(RDF.type, OWL.Nothing))
    print(f"найдено {len(instances_of_nothing)}")

    sys.stdout.write("   [4/4] Проверка disjointWith и domain/range... ")
    sys.stdout.flush()
    disjoint_violations = _check_disjoint(check_g)
    domain_violations   = _check_domain_range(check_g)
    print(f"готово")

    issues = instances_of_nothing + disjoint_violations + domain_violations

    if not issues:
        print("   ✅ Консистентность OK — нарушений не обнаружено")
    else:
        print(f"   ❌ Найдено нарушений: {len(issues)}")
        if instances_of_nothing:
            print(f"      owl:Nothing экземпляров: {len(instances_of_nothing)}")
            for n in instances_of_nothing[:3]:
                print(f"        {n}")
        for v in (disjoint_violations + domain_violations)[:10]:
            print(f"      {v}")


def _check_disjoint(g):
    """Находит пары классов помеченных disjointWith у которых есть общий экземпляр."""
    from rdflib import RDF, OWL
    violations = []
    for cls_a, _, cls_b in g.triples((None, OWL.disjointWith, None)):
        instances_a = set(g.subjects(RDF.type, cls_a))
        instances_b = set(g.subjects(RDF.type, cls_b))
        overlap = instances_a & instances_b
        for node in list(overlap)[:3]:
            violations.append(
                f"disjointWith: {_short(cls_a)} ∩ {_short(cls_b)} → {_short(node)}"
            )
    return violations


def _check_domain_range(g):
    """Проверяет нарушения domain/range для object properties."""
    from rdflib import RDF, RDFS
    violations = []
    for prop, _, domain in g.triples((None, RDFS.domain, None)):
        for subj, _, _ in g.triples((None, prop, None)):
            types = set(g.objects(subj, RDF.type))
            if domain not in types:
                violations.append(
                    f"domain: {_short(subj)} используется как {_short(prop)} "
                    f"но не является {_short(domain)}"
                )
                if len(violations) >= 10:
                    return violations
    return violations


def _short(uri) -> str:
    """Сокращает URI для читаемого вывода."""
    s = str(uri)
    if "#" in s:
        return s.split("#")[-1]
    return s.split("/")[-1]

# Утилита санитизации (если ещё не добавлена)
def sanitize_for_uri(name: str) -> str:
    """Конвертирует строку в безопасное имя для URI (только ASCII)"""
    translit = {
        'А': 'A', 'Б': 'B', 'В': 'V', 'Г': 'G', 'Д': 'D', 'Е': 'E', 'Ё': 'E',
        'Ж': 'ZH', 'З': 'Z', 'И': 'I', 'Й': 'Y', 'К': 'K', 'Л': 'L', 'М': 'M',
        'Н': 'N', 'О': 'O', 'П': 'P', 'Р': 'R', 'С': 'S', 'Т': 'T', 'У': 'U',
        'Ф': 'F', 'Х': 'KH', 'Ц': 'TS', 'Ч': 'CH', 'Ш': 'SH', 'Щ': 'SCH',
        'Ъ': '', 'Ы': 'Y', 'Ь': '', 'Э': 'E', 'Ю': 'YU', 'Я': 'YA',
        'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'e',
        'ж': 'zh', 'з': 'z', 'и': 'i', 'й': 'y', 'к': 'k', 'л': 'l', 'м': 'm',
        'н': 'n', 'о': 'o', 'п': 'p', 'р': 'r', 'с': 's', 'т': 't', 'у': 'u',
        'ф': 'f', 'х': 'kh', 'ц': 'ts', 'ч': 'ch', 'ш': 'sh', 'щ': 'sch',
        'ъ': '', 'ы': 'y', 'ь': '', 'э': 'e', 'ю': 'yu', 'я': 'ya',
    }
    result = ''.join(
        translit.get(c, c if re.match(r'[A-Za-z0-9_\-.]', c) else '_')
        for c in name
    )
    result = re.sub(r'_+', '_', result).strip('_')
    if result and not re.match(r'^[A-Za-z_]', result):
        result = '_' + result
    return result or 'unknown'

if __name__ == "__main__":
    export_full_ontology()