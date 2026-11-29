# Russian Patent Ontology LLM

**A Method for Automated Construction of the Invention Structure Ontology from Russian-Language Patent Abstracts**

Code, ontology schema, prompts and manually annotated gold standard for the paper. The method extracts a typed ontological structure of an invention (SYSTEM, COMPONENT, COMPONENT_FUNCTION, TECH_RESULT) from Russian-language patent abstracts using instruction prompting of a large language model, followed by deterministic correction (10 operations), ontology validation (20 rules) and a corrective re-prompt, storing the result in a Neo4j property graph.

* Код и OWL-схема: метод извлечения онтологической структуры из русскоязычных патентных рефератов
  (инструкционный промптинг LLM + автоматическая коррекция + онтологическая валидация + графовая база Neo4j).

## Contents / Состав

| Path | Description / Описание |
|---|---|
| `pipeline/extract_pipeline.py` | Final extraction pipeline (readable copy) / финальный конвейер извлечения |
| `ontology/invention_structure.ttl` | OWL 2 schema "Invention Structure" (Turtle) / схема онтологии |
| `prompts/` | Final prompts: main markup prompt + corrective prompt / промпты разметки и исправления |
| `gold/annotations/` | Manually annotated gold standard, 280 patent abstracts / эталонная разметка |
| `gold/annotations_tr_comp.jsonl` | Main evaluation subset, 227 documents / основная выборка |
| `evaluation/` | Predictions of the final version + evaluation report / предсказания и отчёт |
| `embeddings.py` | Vectorization (Giga-Embeddings-instruct, 2048-dim, HNSW) |
| `scripts/` | OWL export, graph re-import, analytical Cypher queries / экспорт OWL, запросы |
| `docker-compose.yml` | Neo4j 5.26 + neosemantics setup |
| `docs/ОТЧЁТ_ЭКСПЕРИМЕНТЫ.md` | Experiment report (RU) / отчёт по экспериментам |

## Reproduction / Воспроизведение

1. `docker compose up -d` — start Neo4j 5.26 with the neosemantics plugin.
2. `pip install -r requirements.txt`
3. Import the ontology and corpus, then run the pipeline:
   `python scripts/reimport.py` (schema + corpus → Neo4j),
   `python pipeline/extract_pipeline.py` (LLM extraction → correction → validation → Neo4j).
4. Vectorize and index: `python embeddings.py`
5. Export OWL for Protégé: `python scripts/export_owl.py`
6. Evaluate against the gold standard: `python gold_standard/gold_eval.py --gold gold/annotations_tr_comp.jsonl --pred evaluation/pred_final.jsonl --report report.txt`

The LLM is accessed via an OpenAI-compatible API (Mistral Small 4, v26.03, 119B, Apache 2.0; temperature 0.2, max 6000 tokens, key rotation). Local quantized models can be used as drop-in replacements (OpenAI-compatible server).

## Evaluation results / Результаты

Gold standard: 280 manually annotated abstracts; main subset 227. Final version: 97.4% processed, Object F1 = 0.721, Relation F1 = 0.394, 100% structures satisfy critical ontology constraints. Corpus run: 15 666 records → 11 850 structures, 370 K relations. Semantic search: cited-pair similarity 0.448 vs random 0.217–0.220 (permutation test p < 0.0001). Details: `docs/ОТЧЁТ_ЭКСПЕРИМЕНТЫ.md`.

## License

Code — MIT. Gold annotations and ontology schema — CC BY 4.0.

## Archive / Архивная версия

Archived version of this repository: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24658514.svg)](https://doi.org/10.5281/zenodo.24658514)

## Citation / Для цитирования

Korobkin D.M., Korolev A.E. A Method for Automated Construction of the Invention Structure Ontology from Russian-Language Patent Abstracts. (DOI will be added upon publication.)
