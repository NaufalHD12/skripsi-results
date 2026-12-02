import hashlib
import json
import os
import re
import unicodedata
from base64 import b64encode
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .gateways import GatewayError, GatewayTimeout, REASONING_TOKEN_RESERVE, parse_json, request_json, save_json
from .provenance import add_article_provenance, article_citations


LINKING = """Tautkan setiap sebutan ke paling banyak satu kandidat yang benar-benar
merujuk konsep atau entitas yang sama dalam konteks. Konsep terkait, varian berbeda,
dan singkatan ambigu tetap terpisah. Gunakan kandidat yang diberikan saja.
Keluarkan JSON {"links":{"id sebutan":"id kandidat"}}. Beri satu keputusan per
ID sebutan. Gunakan null jika tidak pasti atau sebutan perlu tetap terpisah."""
LINKING_REPAIR = LINKING + "\nSalin ID kandidat persis dari daftar. Kembalikan null bila tidak cocok."
HIGH_LINKING_MAX_TOKENS = 16_000
ACRONYMS = """Temukan pasangan singkatan dan bentuk panjang yang disebutkan sebagai
pasangan secara eksplisit dalam artikel ilmiah ini. Kutipan harus persis dari satu segmen
dan memuat keduanya. Keluarkan {"pairs":[{"short":"SVM","long":"support vector machine",
"segment":"ID segmen","quote":"kalimat asli"}]}. Jika tidak ada pasangan, kembalikan pairs kosong."""


def compact_key(name):
    return re.sub(r"\s+", " ", name.strip()).casefold()


def is_abbreviation(name):
    return 2 <= len(name) <= 12 and bool(re.fullmatch(r"[A-Z0-9-]+", name))


def mention_key(kind, name, segment, contextual):
    if not contextual:
        return kind, " ".join(name.split()), ""
    scope = segment["id"] if is_abbreviation(name) else segment["document"]
    return kind, compact_key(name), scope


def collect_mentions(triples, segments, contextual):
    mentions = {}
    for triple in triples:
        segment = segments[triple["segment"]]
        for endpoint in ("subject", "object"):
            kind, name = triple[f"{endpoint}_type"], triple[endpoint]
            if not kind:
                continue
            key = mention_key(kind, name, segment, contextual)
            entry = mentions.setdefault(key, {
                "id": f"ent-{len(mentions)+1:04d}", "name": name, "type": kind,
                "aliases": set(), "segments": set(), "contexts": {},
                "document": segment["document"],
            })
            entry["aliases"].add(name)
            entry["segments"].add(segment["id"])
            evidence = triple.get("quote") if triple.get("quote_found") else None
            entry["contexts"][segment["id"]] = evidence or segment["text"]
    return mentions


def acronym_pairs(gateway, document_segments):
    source = {row["id"]: row["text"] for row in document_segments}
    plausible = {key: value for key, value in source.items()
                 if re.search(r"\([A-Z][A-Z0-9-]{1,11}\)", value)}
    if not plausible:
        return {}
    result = defaultdict(set)
    for row in request_acronyms(gateway, plausible):
        short, long = row.get("short"), row.get("long")
        segment, quote = row.get("segment"), row.get("quote")
        if all(isinstance(v, str) and v for v in (short, long, segment, quote)):
            pair_pattern = (
                rf"{re.escape(long)}\s*\(\s*{re.escape(short)}\s*\)"
                rf"|{re.escape(short)}\s*\(\s*{re.escape(long)}\s*\)"
            )
            if quote in plausible.get(segment, "") and re.search(pair_pattern, quote, re.I):
                result[compact_key(short)].add(compact_key(long))
    return result


def request_acronyms(gateway, plausible):
    limit = 2200 if gateway.effort_for("acronyms") == "none" else 5800
    text, finish = gateway.chat("acronyms", ACRONYMS, plausible, max_tokens=limit)
    pairs = decode_acronyms(text, finish)
    if pairs is not None:
        return pairs
    if len(plausible) > 1:
        items = list(plausible.items())
        middle = len(items) // 2
        return (request_acronyms(gateway, dict(items[:middle]))
                + request_acronyms(gateway, dict(items[middle:])))
    text, finish = gateway.chat(
        "acronyms", ACRONYMS + "\nKembalikan satu objek JSON lengkap.",
        plausible, max_tokens=limit * 2,
    )
    pairs = decode_acronyms(text, finish)
    if pairs is None:
        raise GatewayError("Acronym extraction did not return a valid JSON response")
    return pairs


def decode_acronyms(text, finish):
    if finish == "length":
        return None
    try:
        pairs = parse_json(text)["pairs"]
    except (KeyError, TypeError, ValueError):
        return None
    return pairs if isinstance(pairs, list) and all(isinstance(row, dict) for row in pairs) else None


def embed_batches(gateway, texts, batch_size=24, *, workers=1):
    batches = [texts[start:start+batch_size] for start in range(0, len(texts), batch_size)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        vectors = [vector for batch in pool.map(gateway.embeddings, batches) for vector in batch]
    if not vectors:
        return np.empty((0, 0), dtype=np.float32)
    matrix = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(matrix).all() or np.any(lengths <= 0):
        raise ValueError("Embedding vectors must be finite and nonzero")
    return matrix / lengths


def context_profile(mention):
    context = " ".join(mention["contexts"][key] for key in sorted(mention["contexts"])[:2])
    return f"{mention['name']} ({mention['type']}): {context[:1400]}"


def explicit_target(key, records, acronym_index):
    kind, name, _ = key
    document = records[key]["document"]
    targets = acronym_index.get(document, {}).get(name, set())
    if len(targets) != 1:
        return None
    long = next(iter(targets))
    candidate = records.get((kind, long, document))
    return candidate["id"] if candidate and not is_abbreviation(candidate["name"]) else None


def spelling(name, kind):
    normalized = unicodedata.normalize("NFKD", name.casefold())
    without_marks = "".join(char for char in normalized if not unicodedata.combining(char))
    tokens = re.findall(r"[^\W_]+", without_marks)
    if kind in {"Metode", "Method"} and len(tokens) > 1 and tokens[0] in {"metode", "algoritma", "model"}:
        tokens = tokens[1:]
    return " ".join(tokens)


def grounded_name(entry, acronym_index):
    name, kind = entry["name"], entry["type"]
    document_aliases = acronym_index.get(entry["document"], {})
    expansions = document_aliases.get(compact_key(name), set())
    if expansions:
        return spelling(next(iter(expansions)), kind) if len(expansions) == 1 else None
    if is_abbreviation(name):
        return None
    parenthetical = re.fullmatch(r"(.+?)\s*\(([A-Z0-9-]+)\)", name)
    if parenthetical:
        full, short = parenthetical.groups()
        if document_aliases.get(compact_key(short)) == {compact_key(full)}:
            return spelling(full, kind)
    return spelling(name, kind)


def require_equivalence(links, records, acronym_index):
    by_id = {entry["id"]: entry for entry in records}
    names = {key: grounded_name(entry, acronym_index) for key, entry in by_id.items()}
    for identifier, (target, decision) in list(links.items()):
        if decision == "context" and (not names[identifier] or names[identifier] != names[target]):
            links[identifier] = identifier, "unsupported_equivalence"
    return links


def resolve_mentions(gateway, mentions, segments, workers):
    by_doc = defaultdict(list)
    for row in segments.values():
        by_doc[row["document"]].append(row)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        acronym_index = dict(zip(by_doc, pool.map(
            lambda rows: acronym_pairs(gateway, rows), by_doc.values()
        )))
    records = list(mentions.values())
    profiles = [context_profile(entry) for entry in records]
    names = {entry["id"]: grounded_name(entry, acronym_index) for entry in records}
    vectors = embed_batches(gateway, profiles, workers=min(workers, 4))
    resolved, requests = {}, []
    for i, key in enumerate(mentions):
        entry = records[i]
        known = explicit_target(key, mentions, acronym_index)
        options = [
            j for j, item in enumerate(records[:i]) if item["type"] == entry["type"]
            and not is_abbreviation(item["name"])
        ]
        if known:
            resolved[entry["id"]] = (known, "explicit_acronym")
        elif options:
            scores = vectors[options] @ vectors[i]
            ranking = sorted(zip(scores, options), key=lambda row: (
                compact_key(records[row[1]]["name"]) != key[1], -float(row[0]), row[1]
            ))
            candidates = [records[j]["id"] for _, j in ranking[:4]]
            requests.append((entry["id"], profiles[i], candidates,
                             {records[j]["id"]: profiles[j] for _, j in ranking[:4]}))
        else:
            resolved[entry["id"]] = (entry["id"], "separate")
    batches = [requests[start:start+8] for start in range(0, len(requests), 8)]
    pending = []
    for batch in batches:
        if any(names[identifier] and any(names[candidate] == names[identifier] for candidate in candidates)
               for identifier, _, candidates, _ in batch):
            pending.append(batch)
        else:
            resolved.update((identifier, (identifier, "no_equivalent_candidate"))
                            for identifier, _, _, _ in batch)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for decisions in pool.map(lambda batch: link_batch(gateway, batch), pending):
            resolved.update(decisions)
    return require_equivalence(resolved, records, acronym_index)


def link_batch(gateway, batch, *, repair=False):
    payload = [{"id": identifier, "mention": profile, "candidates": candidates}
               for identifier, profile, _, candidates in batch]
    links = read_links(gateway, payload, LINKING_REPAIR if repair else LINKING)
    decisions = {}
    missing = []
    for item in batch:
        identifier, _, allowed, _ = item
        if identifier not in links:
            missing.append(item)
            continue
        target = links[identifier]
        if target is None:
            decisions[identifier] = (identifier, "separate")
        elif isinstance(target, str) and target in allowed:
            decisions[identifier] = (target, "context")
        else:
            missing.append(item)

    if len(missing) > 1:
        middle = len(missing) // 2
        decisions.update(link_batch(gateway, missing[:middle], repair=True))
        decisions.update(link_batch(gateway, missing[middle:], repair=True))
    elif missing:
        identifier = missing[0][0]
        if repair and len(batch) == 1:
            decisions[identifier] = (identifier, "unresolved_output")
        else:
            decisions.update(link_batch(gateway, missing, repair=True))
    return decisions


def read_links(gateway, payload, instruction):
    effort = gateway.effort_for("entity-linker")
    limit = 1000 if effort == "none" else HIGH_LINKING_MAX_TOKENS - REASONING_TOKEN_RESERVE
    try:
        text, finish = gateway.chat("entity-linker", instruction, {"items": payload}, max_tokens=limit)
    except GatewayTimeout:
        return {}
    if finish == "length":
        return {}
    try:
        links = parse_json(text)["links"]
        return links if isinstance(links, dict) else {}
    except (KeyError, TypeError, ValueError):
        return {}


def canonical_ids(links):
    result = {}
    for identifier, (target, _) in links.items():
        seen = {identifier}
        while links[target][0] != target and target not in seen:
            seen.add(target)
            target = links[target][0]
        result[identifier] = target if target not in seen or links[target][0] == target else identifier
    return result


def materialize(triples, segments, mentions, links, contextual):
    roots = canonical_ids(links)
    entities, facts = {}, {}
    for entry in mentions.values():
        root = roots[entry["id"]]
        if root == entry["id"]:
            entities[root] = {
                "id": root, "name": entry["name"], "type": entry["type"],
                "aliases": [], "segments": [],
            }
    for entry in mentions.values():
        entity = entities[roots[entry["id"]]]
        entity["aliases"] = sorted(set(entity["aliases"]).union(entry["aliases"]))
        entity["segments"] = sorted(set(entity["segments"]).union(entry["segments"]))
    for triple in triples:
        segment = segments[triple["segment"]]
        endpoint_ids = []
        for field in ("subject", "object"):
            kind, name = triple[f"{field}_type"], triple[field]
            key = mention_key(kind, name, segment, contextual)
            if key in mentions:
                endpoint_ids.append(roots[mentions[key]["id"]])
        if len(endpoint_ids) != 2:
            continue
        subject, obj = endpoint_ids
        key = (subject, triple["relation"], obj)
        edge = facts.setdefault(key, {
            "subject": subject, "predicate": triple["relation"], "object": obj, "supports": [],
        })
        edge["supports"].append({
            "segment": segment["id"], "document": segment["document"], "page": segment["page"],
            "section": segment["section"], "quote": triple.get("quote"),
            "offsets": triple.get("quote_offsets"), "original_subject": triple["subject"],
            "original_object": triple["object"], "triple": triple["id"],
        })
    return {"nodes": list(entities.values()), "edges": list(facts.values())}


def build_graph(gateway, triples, segments, path, workers, *, resolve):
    mentions = collect_mentions(triples, segments, resolve)
    links = resolve_mentions(gateway, mentions, segments, workers) if resolve else {
        entry["id"]: (entry["id"], "exact") for entry in mentions.values()
    }
    graph = materialize(triples, segments, mentions, links, resolve)
    roots = canonical_ids(links)
    graph["links"] = [
        {"id": entry["id"], "mention": entry["name"], "type": entry["type"],
         "segments": sorted(entry["segments"]), "target": links[entry["id"]][0],
         "canonical": roots[entry["id"]], "decision": links[entry["id"]][1]}
        for entry in mentions.values()
    ]
    graph = add_article_provenance(graph, segments)
    save_json(path, graph)
    return graph


FORBIDDEN_CYPHER = re.compile(
    r"\b(?:CREATE|MERGE|SET|DELETE|DETACH|REMOVE|DROP|ALTER|GRANT|DENY|REVOKE|"
    r"LOAD|CALL|FOREACH|TERMINATE|SHOW|USE|START|STOP|PROFILE|EXPLAIN)\b", re.I
)
CYPHER_LITERAL = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"")
NEO4J_LOCAL = "http://127.0.0.1:17474/db/neo4j/query/v2"


def neo_query(statement, parameters=None, *, read=False):
    endpoint = os.environ.get("NEO4J_QUERY_URL", NEO4J_LOCAL)
    basic_auth = os.environ.get("NEO4J_AUTH")
    headers = {}
    if basic_auth:
        username, _, password = basic_auth.partition("/")
        credential = b64encode(f"{username}:{password}".encode()).decode()
        headers["Authorization"] = f"Basic {credential}"
    data = request_json(endpoint, {
        "statement": statement, "parameters": parameters or {},
        "accessMode": "Read" if read else "Write",
    }, headers)
    if data.get("errors"):
        raise GatewayError(data["errors"][0].get("code", "Cypher failure"))
    result = data.get("data", {"fields": [], "values": []})
    return [dict(zip(result["fields"], row)) for row in result["values"]]


def load_neo4j(graph, *, run_id=None):
    fingerprint = run_id or hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()[:16]
    neo_query("""UNWIND $items AS row MERGE (n:Entity {run: $run, id: row.id})
       SET n.name = row.name, n.type = row.type, n.aliases = row.aliases""",
              {"run": fingerprint, "items": graph["nodes"]})
    items = []
    for edge in graph["edges"]:
        items.append({
            **edge, "source_ids": sorted({
                f"{support['document']}#p{support['page']}" for support in edge["supports"]
            }),
        })
    neo_query("""UNWIND $items AS row
       MATCH (a:Entity {run: $run, id: row.subject}), (b:Entity {run: $run, id: row.object})
       MERGE (a)-[r:FACT {predicate: row.predicate}]->(b) SET r.sources = row.source_ids""",
              {"run": fingerprint, "items": items})
    if "articles" in graph:
        load_article_provenance(graph, fingerprint)
    return fingerprint


def load_article_provenance(graph, fingerprint):
    neo_query("""UNWIND $items AS row
       MERGE (article:Article {run: $run, id: row.id}) SET article.title = row.title""",
              {"run": fingerprint, "items": graph["articles"]})
    items = [
        {"id": edge["assertion_id"], "subject": edge["subject"], "predicate": edge["predicate"],
         "object": edge["object"], "citations": article_citations(edge["supports"])}
        for edge in graph["edges"]
    ]
    neo_query("""UNWIND $items AS row
       MATCH (a:Entity {run: $run, id: row.subject})-[r:FACT {predicate: row.predicate}]->
             (b:Entity {run: $run, id: row.object})
       MERGE (claim:Assertion {run: $run, id: row.id})
       SET claim.predicate = row.predicate, r.assertion_id = row.id
       MERGE (claim)-[:HAS_SUBJECT]->(a)
       MERGE (claim)-[:HAS_OBJECT]->(b)
       WITH claim, row
       UNWIND row.citations AS citation
       MATCH (article:Article {run: $run, id: citation.article})
       MERGE (claim)-[source:SUPPORTED_BY]->(article)
       SET source.pages = citation.pages, source.segments = citation.segments""",
              {"run": fingerprint, "items": items})


def graph_query(statement, fingerprint):
    body = CYPHER_LITERAL.sub("''", statement)
    if (not re.match(r"^\s*MATCH\b", body, re.I) or not re.search(r"\bRETURN\b", body, re.I)
            or FORBIDDEN_CYPHER.search(body) or any(c in body for c in (";", "`", "\\", "//", "/*"))):
        raise GatewayError("Generated Cypher is outside the read-only grammar")
    if "$run" not in body or not re.search(r"\bLIMIT\s+\d+\s*$", body, re.I):
        raise GatewayError("Generated Cypher must scope the graph and limit rows")
    return neo_query(statement, {"run": fingerprint}, read=True)[:40]
