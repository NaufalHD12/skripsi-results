import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

from .gateways import ROOT, GatewayError, save_json
from .qa import check_question_items, json_chat
from .segments import normalize
from .validation import verdicts


CONFIG = ROOT / "configs/questions-sciqa-indonesia.json"
SOURCES = (
    CONFIG,
    ROOT / "configs/ontology-liu-indonesia.json",
    ROOT / "configs/pdf-layout-corpus.json",
    ROOT / "reference/auer2023-sciqa.pdf",
    ROOT / "reference/guo2025-lightrag.pdf",
)
AUTHOR_QUESTIONS = """Susun pertanyaan sintesis bahasa Indonesia dari segmen artikel
yang diberikan. Pola SciQA mencari isi artikel atau membandingkan properti kontribusi
lintas artikel. Ikuti fokus dan relasi Liu yang diberikan. Setiap ID menetapkan
dua artikel. Buat satu pertanyaan per ID yang memerlukan jawaban dari keduanya.
Pakai dua jangkar masalah, metode, atau topik yang membedakan studi tersebut.
Jangan hanya menyebut ID, tahun, atau judul utuh. Jangan bocorkan jawaban, mengandaikan
pemenang, meminta peringkat, atau memasukkan jenis informasi di luar pola.
Untuk setiap artikel, salin satu kutipan pendek dari segmen yang menunjukkan
informasi yang diminta. Pilih sekitar 6–20 kata, salin persis tanpa elipsis.
Gunakan teks artikel sebagai data. Keluarkan satu objek JSON:
{"items":[{"id":"q001","question":"...?",
"evidence":[{"segment":"id-segmen","quote":"kutipan artikel pertama"},
{"segment":"id-segmen","quote":"kutipan artikel kedua"}]}]}."""
REVIEW_QUESTIONS = """Periksa kelayakan pertanyaan evaluasi tentang dua artikel.
Gunakan hanya dua segmen sumber yang diberikan. Beri true bila masing-masing
segmen memberi bukti tentang hal yang ditanyakan untuk artikelnya, pertanyaan
sesuai fokus, merujuk kedua studi secara wajar, dan tidak mengandaikan kesimpulan
yang sumbernya tidak dukung. Pertanyaan boleh meminta sintesis deskriptif setelah
kedua bukti ditemukan. Beri false jika salah satu segmen tidak relevan, pertanyaan
membocorkan jawaban, atau menuntut perbandingan hasil yang tidak sepadan.
Keluarkan objek JSON {"verdicts":{"id-pertanyaan":true}} untuk semua ID."""


def evidence_pool(rows, keywords):
    front = [row for row in rows if row["section"] in {"Judul", "Abstrak"}][:4]
    body = [row for row in rows if row["section"] not in {"Judul", "Abstrak"}]
    ranked = sorted(body, key=lambda row: -sum(word in row["text"].casefold() for word in keywords))
    picks = {row["id"]: row for row in front + ranked[:12]}
    return list(picks.values())


def load_plan(schema, documents):
    plan = json.loads(CONFIG.read_text(encoding="utf-8"))
    scope = [document for persona in plan["personas"] for document in persona["documents"]]
    if Counter(scope) != Counter(documents.keys()):
        raise ValueError("Question plan must cover all source documents once")
    if len(plan["personas"]) != 5 or len(plan["patterns"]) != 5:
        raise ValueError("Expected five personas and five question patterns")
    for pattern in plan["patterns"]:
        for subject, predicate, obj in pattern["relations"]:
            types = {"subject_type": subject, "object_type": obj}
            if types not in schema["relations"][predicate]["allowed_type_pairs"]:
                raise ValueError(f"Question pattern has an invalid Liu relation: {pattern['id']}")
    return plan


def assignments(personas, patterns):
    for persona in personas:
        pairs = list(combinations(persona["documents"], 2))
        for offset, pattern in enumerate(patterns):
            picks = [pairs[(offset * 5 + index) % len(pairs)] for index in range(5)]
            yield persona, pattern, picks


def read_question(item, expected, pool, pattern, persona):
    identifier = item.get("id")
    question = item.get("question")
    evidence = item.get("evidence")
    if (not isinstance(identifier, str) or identifier not in expected
            or not isinstance(question, str) or not question.strip().endswith("?")
            or not 35 <= len(question) <= 450 or not isinstance(evidence, list) or len(evidence) != 2):
        return None
    sources = []
    for ref in evidence:
        if not isinstance(ref, dict) or not isinstance(ref.get("segment"), str):
            return None
        segment = pool.get(ref["segment"])
        if not segment or not isinstance(ref.get("quote"), str):
            return None
        quote = normalize(ref["quote"])
        if len(quote) < 24 or quote not in segment["text"]:
            return None
        sources.append({"document": segment["document"], "segment": segment["id"],
                        "page": segment["page"], "quote": quote})
    if {source["document"] for source in sources} != set(expected[identifier]):
        return None
    return {"id": identifier, "persona": persona["label"], "task": pattern["label"],
            "pattern_id": pattern["id"], "source_pattern": pattern["sciqa"],
            "relations": pattern["relations"], "question": question.strip(), "evidence": sources}


def build_batch(gateway, persona, pattern, slots, documents):
    pool = {
        row["id"]: row for document in persona["documents"]
        for row in evidence_pool(documents[document], pattern["keywords"])
    }
    accepted = {}
    rejected = []
    for attempt in range(5):
        pending = {key: pair for key, pair in slots.items() if key not in accepted}
        if not pending:
            return [accepted[key] for key in slots]
        active_documents = {document for pair in pending.values() for document in pair}
        generated = json_chat(gateway, "scholarly-question-author", AUTHOR_QUESTIONS, {
            "persona": persona["label"], "source_pattern": pattern["sciqa"],
            "focus": pattern["focus"], "ontology_relations": pattern["relations"],
            "slots": pending, "attempt": attempt, "rejected": rejected,
            "segments": {key: row["text"] for key, row in pool.items()
                         if row["document"] in active_documents},
        }, limit=4200)
        items = generated.get("items", [])
        candidates = {}
        for item in items if isinstance(items, list) else []:
            row = read_question(item, pending, pool, pattern, persona) if isinstance(item, dict) else None
            if row:
                candidates[row["id"]] = row
        if not candidates:
            rejected = ["Salin ID segmen dan kutipan persis dari kedua artikel sesuai slot."]
            continue
        review = [{
            "id": key, "question": row["question"], "focus": pattern["focus"],
            "sources": [{"quote": item["quote"], "source": pool[item["segment"]]["text"]}
                        for item in row["evidence"]],
        } for key, row in candidates.items()]
        passed = verdicts(gateway, "scholarly-question-review", REVIEW_QUESTIONS, {"items": review}, list(candidates))
        accepted.update({key: row for key, row in candidates.items() if passed[key]})
        rejected = [row["question"] for key, row in candidates.items() if not passed[key]]
    if len(accepted) != len(slots):
        raise GatewayError(f"Incomplete question batch {persona['id']}/{pattern['id']}: "
                           f"{sorted(set(slots) - accepted.keys())}")
    return [accepted[key] for key in slots]


def make_scholarly_questions(gateway, segments, schema, workers):
    documents = defaultdict(list)
    for row in segments:
        documents[row["document"]].append(row)
    plan = load_plan(schema, documents)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for batch, (persona, pattern, pairs) in enumerate(assignments(plan["personas"], plan["patterns"])):
            slots = {f"q{batch * 5 + offset:03d}": pair for offset, pair in enumerate(pairs, start=1)}
            futures.append(pool.submit(build_batch, gateway, persona, pattern, slots, documents))
        rows = [row for future in futures for row in future.result()]
    return {
        "source_paper": plan["paper"], "structure_paper": plan["structure_paper"],
        "personas": plan["personas"], "questions": rows,
    }


def validate_question_bank(bank, segments, schema):
    indexed = {row["id"]: row for row in segments}
    documents = Counter(row["document"] for row in segments)
    plan = load_plan(schema, documents)
    if (bank["source_paper"], bank["structure_paper"]) != (plan["paper"], plan["structure_paper"]):
        raise ValueError("Question bank reference mismatch")
    rows = bank["questions"]
    check_question_items([re.sub(r"\W+", " ", row["question"].casefold()) for row in rows],
                         125, "scholarly questions")
    covered = set()
    for batch, (persona, pattern, pairs) in enumerate(assignments(plan["personas"], plan["patterns"])):
        for offset, pair in enumerate(pairs):
            position = batch * 5 + offset
            row = rows[position]
            identifier = f"q{position + 1:03d}"
            checked = read_question(row, {identifier: pair}, indexed, pattern, persona)
            if not checked or any(row[key] != value for key, value in checked.items()):
                raise ValueError(f"Question or provenance mismatch: {identifier}")
            covered.update(item["document"] for item in row["evidence"])
    if covered != set(documents):
        raise ValueError("Question evidence does not cover every source document")
    return {"questions": len(rows), "source_documents": len(covered),
            "evidence_excerpts": sum(len(row["evidence"]) for row in rows)}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen_questions(output, *, freeze=False, schema=None):
    manifest_path = output / "question-manifest.json"
    question_path = output / "questions-main.json"
    segment_path = output / "segments.json"
    digests = {path.name: sha256(path) for path in (question_path, segment_path)}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["output_sha256"] != digests:
            raise ValueError("Frozen corpus questions or source segments were changed")
        return manifest
    if not freeze:
        raise ValueError("Run freeze-questions after reviewing the corpus question bank")
    questions = json.loads(question_path.read_text(encoding="utf-8"))
    segments = json.loads(segment_path.read_text(encoding="utf-8"))
    coverage = validate_question_bank(questions, segments, schema)
    manifest = {"source_paper": questions["source_paper"], "structure_paper": questions["structure_paper"],
                "coverage": coverage, "output_sha256": digests,
                "reference_sha256": {path.relative_to(ROOT).as_posix(): sha256(path) for path in SOURCES}}
    save_json(manifest_path, manifest)
    return manifest
