from collections import defaultdict


def add_article_provenance(graph, segments):
    titles = {
        segment["document"]: segment["text"]
        for segment in segments.values() if segment["section"] == "Judul"
    }
    documents = {segment["document"] for segment in segments.values()}
    missing = sorted(document for document in documents if not titles.get(document, "").strip())
    if missing:
        raise ValueError(f"Missing article titles: {', '.join(missing)}")

    edges = []
    for index, edge in enumerate(graph["edges"], 1):
        if not edge["supports"]:
            raise ValueError(f"Graph fact {index} has no recorded source")
        for support in edge["supports"]:
            segment = segments.get(support["segment"])
            if segment is None or any(
                segment[field] != support[field] for field in ("document", "page")
            ):
                raise ValueError(f"Graph fact {index} has an inconsistent source: {support['segment']}")
        edges.append({**edge, "assertion_id": f"assertion-{index:05d}"})

    articles = [{"id": document, "title": titles[document]} for document in sorted(documents)]
    return {**graph, "edges": edges, "articles": articles}


def article_citations(supports):
    by_article = defaultdict(list)
    for support in supports:
        by_article[support["document"]].append(support)
    return [
        {"article": article, "pages": sorted({source["page"] for source in sources}),
         "segments": sorted({source["segment"] for source in sources})}
        for article, sources in sorted(by_article.items())
    ]


def final_graph_connectivity(graph):
    adjacency = {("Entity", row["id"]): set() for row in graph["nodes"]}
    adjacency.update({("Article", row["id"]): set() for row in graph["articles"]})
    edge_count = 0
    for edge in graph["edges"]:
        subject = ("Entity", edge["subject"])
        obj = ("Entity", edge["object"])
        assertion = ("Assertion", edge["assertion_id"])
        adjacency[assertion] = set()
        links = [(subject, obj), (assertion, subject), (assertion, obj)]
        links.extend(
            (assertion, ("Article", citation["article"]))
            for citation in article_citations(edge["supports"])
        )
        for start, end in links:
            adjacency[start].add(end)
            adjacency[end].add(start)
        edge_count += len(links)

    sizes = component_sizes(adjacency)
    largest = max(sizes, default=0)
    return {
        "nodes": len(adjacency), "edges": edge_count, "article_nodes": len(graph["articles"]),
        "assertion_nodes": len(graph["edges"]), "weakly_connected_components": len(sizes),
        "largest_component_nodes": largest,
        "largest_component_ratio": largest / len(adjacency) if adjacency else None,
    }


def component_sizes(adjacency):
    unseen = set(adjacency)
    sizes = []
    while unseen:
        frontier = [unseen.pop()]
        size = 0
        while frontier:
            node = frontier.pop()
            size += 1
            neighbors = adjacency[node] & unseen
            unseen.difference_update(neighbors)
            frontier.extend(neighbors)
        sizes.append(size)
    return sizes
