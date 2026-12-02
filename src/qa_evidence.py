import json
import math
import re
from collections import Counter

from .segments import sentences


WORDS = re.compile(r"[^\W_]+")
STOP_WORDS = set("""
apa apakah bagaimana berbagai kedua lebih mana mengapa
yang dan atau dari dalam dengan untuk pada terhadap antara suatu sebuah
oleh ke di itu ini serta adalah yaitu sebagai saja studi penelitian
artikel tersebut secara dapat
""".split())
EXCERPT_LIMIT = 300


def terms(text):
    return {word for word in WORDS.findall(text.casefold()) if len(word) > 1} - STOP_WORDS


def index_fact_sources(graph, segments):
    return {
        (edge["subject"], edge["predicate"], edge["object"]): [
            segments[segment_id] for segment_id in dict.fromkeys(
                support["segment"] for support in edge["supports"]
            )
        ]
        for edge in graph["edges"]
    }


def excerpt(text, focus):
    if len(text) <= EXCERPT_LIMIT:
        return text
    matches = [match for match in WORDS.finditer(text) if match.group().casefold() in focus]
    pivot = matches[0].start() if matches else 0
    start = max(0, pivot - EXCERPT_LIMIT // 3)
    if start:
        start = text.rfind(" ", 0, start) + 1
    end = min(len(text), start + EXCERPT_LIMIT)
    if end < len(text):
        end = text.rfind(" ", start, end)
    return text[start:end] if end > start else text[start:start + EXCERPT_LIMIT]


def select_evidence(sources, focus, endpoints):
    best = None
    best_score = (-1, -1, 0)
    for source in sources:
        for sentence in sentences(source["text"]):
            candidate = excerpt(sentence, focus or endpoints)
            words = terms(candidate)
            score = (len(endpoints & words), len(focus & words), -len(candidate))
            if score > best_score and candidate:
                best_score = score
                best = {
                    "source": f"{source['document']}#p{source['page']}",
                    "segment": source["id"], "excerpt": candidate,
                }
    return best if best_score[0] > 0 else None


def rerank_with_evidence(question, rows, sources_by_fact):
    query_terms = terms(question)
    fact_terms = [terms(f"{row['subject']} {row['predicate']} {row['object']}") for row in rows]
    frequency = Counter(word for words in fact_terms for word in words & query_terms)
    weights = {word: math.log1p((len(rows) + 1) / (frequency[word] + 1)) for word in query_terms}
    ranked = []
    for row, words in zip(rows, fact_terms):
        endpoints = terms(f"{row['subject']} {row['object']}")
        evidence = select_evidence(sources_by_fact.get(fact_key(row), ()), query_terms, endpoints)
        relevance = 2 * sum(weights[word] for word in sorted(words & query_terms))
        if evidence:
            relevance += sum(weights[word] for word in sorted(terms(evidence["excerpt"]) & query_terms))
            row = {**row, "evidence": evidence}
        ranked.append((relevance, row))
    return [row for _, row in sorted(ranked, key=lambda item: item[0], reverse=True)]


def fact_key(row):
    return row["subject_id"], row["predicate"], row["object_id"]


def pack_evidence_context(selected, ranked, byte_limit):
    articles = {}
    triples = []
    row_numbers = {}
    for index, row in enumerate(selected, start=1):
        sources = []
        for source in row["sources"]:
            document, page = source.rsplit("#p", 1)
            article = articles.setdefault(document, f"A{len(articles) + 1}")
            sources.append(f"{article}#p{page}")
        triples.append([index, row["subject"], row["predicate"], row["object"], sources])
        row_numbers[fact_key(row)] = index
    bundle = {"articles": {ref: document for document, ref in articles.items()},
              "triples": triples, "evidence": []}

    def serialize():
        return json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))

    context = serialize()
    seen = set()
    for row in ranked:
        row_number = row_numbers.get(fact_key(row))
        evidence = row.get("evidence")
        if row_number is None or evidence is None:
            continue
        document, page = evidence["source"].rsplit("#p", 1)
        origin = (evidence["segment"], evidence["excerpt"])
        if origin in seen:
            continue
        bundle["evidence"].append({
            "triple": row_number, "source": f"{articles[document]}#p{page}",
            "segment": evidence["segment"].rsplit(":", 1)[-1], "excerpt": evidence["excerpt"],
        })
        candidate = serialize()
        if len(candidate.encode("utf-8")) <= byte_limit:
            context = candidate
            seen.add(origin)
        else:
            bundle["evidence"].pop()
    return context
