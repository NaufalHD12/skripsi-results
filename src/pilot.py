import argparse
import json
import math
from collections import Counter
from pathlib import Path

from .extraction import DEFAULT_BATCH_SIZE, load_schema, run_extraction
from .gateways import ROOT, Gateways, parse_json, save_json
from .graph import build_graph
from .provenance import add_article_provenance, final_graph_connectivity
from .qa import (
    check_question_items, make_questions, repeat_qa_with_ranked_graph, run_graph_qa_comparison, run_qa,
)
from .qa_reassessment import run_qa_reassessment
from .scholarly_questions import frozen_questions, make_scholarly_questions
from .segments import segment_collection
from .validation import evaluate_kg, ontology_conformance, quality, stage_ablation


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_kg(gateways, segments, output, workers, *, context_scope="adjacent"):
    extractions = {
        role: load(output / f"extraction-{role}.json")
        for role in ("baseline", "proposed")
    }
    schema = load_schema()
    statuses = {
        role: dict(Counter(item["status"] for item in rows))
        for role, rows in extractions.items()
    }
    save_json(output / "extraction-status.json", statuses)
    eligible = {
        role: {row["segment"] for row in rows if row["status"] in {"ok", "empty"}}
        for role, rows in extractions.items()
    }
    common = eligible["baseline"] & eligible["proposed"]
    shared_segments = [row for row in segments if row["id"] in common]
    if len({row["document"] for row in shared_segments}) != len({row["document"] for row in segments}):
        raise RuntimeError("At least one pilot article has no paired extraction")
    baseline, raw, proposed = evaluate_kg(
        gateways, schema, shared_segments, extractions, output, workers, context_scope=context_scope,
    )
    summary = {
        "documents": len({row["document"] for row in segments}),
        "segments": len(segments),
        "paired_segments": len(shared_segments),
        "excluded_segment_ids": [row["id"] for row in segments if row["id"] not in common],
        "extraction": statuses,
        "baseline": quality(baseline),
        "proposed_raw": quality(raw),
        "proposed_verified": quality(proposed),
        "ontology_conformance": {
            role: ontology_conformance(
                [triple for item in rows for triple in item["triples"]], schema
            )
            for role, rows in extractions.items()
        },
        "ablation": stage_ablation(raw),
        "generation_model": gateways.generation_model,
        "transport_model": gateways.transport_model,
        "reasoning_effort": gateways.effort_for("triplet-evaluator"),
        "validator_reasoning_effort": gateways.effort_for("semantic-validator"),
        "validator_context": context_scope,
    }
    save_json(output / "kg-metrics.json", summary)
    return summary


def run_graph(gateways, segments, output, workers):
    decisions = load(output / "triplet-decisions.json")
    segment_index = {row["id"]: row for row in segments}
    baseline = [triple for row in decisions for triple in row["baseline"]]
    proposed = [triple for row in decisions for triple in row["proposed"]
                if triple["schema"] and triple["quote_found"] and triple["semantic"]]
    graphs = {}
    for role, triples in (("baseline", baseline), ("proposed", proposed)):
        graphs[role] = build_graph(gateways, triples, segment_index,
                                  output / f"graph-{role}.json", workers, resolve=role == "proposed")
    return save_graph_statistics(graphs, output)


def save_graph_statistics(graphs, output):
    stats = {
        role: {
            "nodes": len(graph["nodes"]), "edges": len(graph["edges"]),
            "mention_decisions": dict(Counter(row["decision"] for row in graph["links"])),
            "edges_with_multiple_documents": sum(
                len({source["document"] for source in edge["supports"]}) > 1
                for edge in graph["edges"]
            ),
            "final_graph": final_graph_connectivity(graph),
        }
        for role, graph in graphs.items()
    }
    save_json(output / "graph-stats.json", stats)
    return stats


def enrich_saved_graphs(output):
    segments = {row["id"]: row for row in load(output / "segments.json")}
    graphs = {
        role: add_article_provenance(load(output / f"graph-{role}.json"), segments)
        for role in ("baseline", "proposed")
    }
    for role, graph in graphs.items():
        save_json(output / f"graph-{role}.json", graph)
    return save_graph_statistics(graphs, output)


def probe_zero_temperature(gateway, output):
    trials = []
    for temperature in (0.0, 0.1):
        text, finish = gateway.chat(
            "temperature-probe", 'Balas dengan JSON {"accepted":true}.',
            {"check": "temperature zero without top_p"},
            max_tokens=100, temperature=temperature, top_p=None,
        )
        try:
            decoded = parse_json(text)
        except ValueError:
            decoded = None
        trials.append({
            "temperature": temperature,
            "finish_reason": finish,
            "response": text,
            "expected_json": decoded == {"accepted": True},
        })
    summary = {
        "transport_model": gateway.transport_model,
        "top_p_sent": False,
        "trials": trials,
    }
    save_json(output / "temperature-probe.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Tahap eksperimen AKGC pada pilot atau korpus utama")
    parser.add_argument(
        "stage", choices=("prepare", "extract", "kg", "graph", "provenance", "questions",
                          "freeze-questions", "qa", "qa-ranked", "qa-graphs", "reassess-qa",
                          "temperature-probe"),
    )
    pilot_output = ROOT / "results/m3/iterasi-2/pilot"
    parser.add_argument("--output", type=Path, default=pilot_output)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--opencode-interval", type=float, default=1.2)
    parser.add_argument("--extraction-batch-size", type=int, choices=range(1, 5),
                        default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--ontology-labels", choices=("id", "en"), default="id")
    parser.add_argument("--validator-context", choices=("adjacent", "quote"), default="adjacent")
    parser.add_argument("--qa-context", choices=("evidence", "triples"), default="triples")
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--collection", choices=("pilot", "corpus"), default="pilot")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not math.isfinite(args.opencode_interval) or args.opencode_interval <= 0:
        parser.error("--opencode-interval must be a positive, finite number")
    output = args.output
    if args.collection == "corpus" and output.resolve() == pilot_output.resolve():
        parser.error("Use a separate --output for the main corpus")
    if args.collection == "corpus" and args.ontology_labels != "id":
        parser.error("English extraction labels are only available for the pilot comparison")
    if args.collection == "corpus" and args.stage in {"qa", "qa-ranked"}:
        parser.error("Use qa-graphs for the main corpus")
    if args.collection != "corpus" and args.stage == "freeze-questions":
        parser.error("freeze-questions requires the main corpus")
    if args.collection != "corpus" and args.stage == "reassess-qa":
        parser.error("reassess-qa requires the main corpus")
    if args.stage in {"qa", "qa-ranked"} and output.resolve().is_relative_to(ROOT / "results"):
        parser.error("Use an output directory outside results for exploratory QA")
    question_path = output / f"questions-{'main' if args.collection == 'corpus' else 'pilot'}.json"
    qa_suffix = "evidence" if args.qa_context == "evidence" else "refined"
    if args.stage == "provenance":
        print(json.dumps(enrich_saved_graphs(output), indent=2))
        return
    if args.stage == "freeze-questions":
        manifest = frozen_questions(output, freeze=True, schema=load_schema())
        print(json.dumps(manifest["coverage"], indent=2))
        return
    if args.stage == "prepare":
        layout = args.layout or ROOT / "configs" / f"pdf-layout-{args.collection}.json"
        segments = segment_collection(ROOT / "data" / args.collection, layout)
        expected_documents = 30 if args.collection == "corpus" else 5
        bodies = {row["document"] for row in segments if row["section"] != "Judul"}
        if len(bodies) != expected_documents:
            raise RuntimeError(f"Expected substantive text from {expected_documents} PDFs, found {len(bodies)}")
        save_json(output / "segments.json", segments)
        print(f"{len(segments)} segments from {len({s['document'] for s in segments})} PDFs")
        return
    cache_dir = args.cache or ROOT / ".cache" / "akgc" / args.collection / "requests"
    gateways = Gateways(cache_dir, open_code_interval=args.opencode_interval,
                        reasoning_effort="none" if args.stage == "temperature-probe" else None)
    if args.stage == "questions":
        if question_path.exists():
            print(f"Using existing questions: {question_path.name}")
            return
        segments = load(output / "segments.json")
        questions = (make_scholarly_questions(gateways, segments, load_schema(), args.workers)
                     if args.collection == "corpus" else make_questions(gateways, segments))
        save_json(question_path, questions)
        print(f"Saved {len(questions['questions'])} questions")
        return
    if args.stage == "temperature-probe":
        print(json.dumps(probe_zero_temperature(gateways, output), indent=2))
        return
    if args.stage == "reassess-qa":
        frozen_questions(output)
        questions = load(question_path)["questions"]
        original_path = output / f"qa-pairs-graph-{qa_suffix}.json"
        saved = load(original_path)
        anchors = [(row["id"], row["question"]) for row in questions]
        if [(row["id"], row["question"]) for row in saved] != anchors:
            raise ValueError("Saved QA pairs do not match the frozen questions")
        summary = run_qa_reassessment(gateways, saved, output, args.workers)
        reassessment_name = ("qa-metrics-reassessed-evidence.json" if qa_suffix == "evidence"
                             else "qa-metrics-reassessed.json")
        save_json(output / reassessment_name, summary)
        print(json.dumps(summary, indent=2))
        return
    if args.stage == "qa-graphs":
        if args.collection == "corpus":
            frozen_questions(output)
        graphs = {system: load(output / f"graph-{system}.json") for system in ("proposed", "baseline")}
        questions = load(question_path)["questions"]
        check_question_items([row["question"] for row in questions],
                             125 if args.collection == "corpus" else 6, "frozen questions")
        segments = load(output / "segments.json") if args.qa_context == "evidence" else None
        summary = run_graph_qa_comparison(
            gateways, graphs, questions, output, args.workers, segments=segments, artifact_suffix=qa_suffix,
        )
        save_json(output / f"qa-metrics-graph-{qa_suffix}.json", summary)
        print(json.dumps(summary, indent=2))
        return
    if args.stage == "qa-ranked":
        summary = repeat_qa_with_ranked_graph(
            gateways, load(output / "graph-proposed.json"), load(output / "qa-pairs.json"),
            output, args.workers,
        )
        save_json(output / "qa-metrics-ranked.json", summary)
        print(json.dumps(summary, indent=2))
        return
    segments = load(output / "segments.json")
    if args.stage == "extract":
        checkpoint = ROOT / ".cache" / "akgc" / "checkpoints" / args.collection / output.parent.name / output.name
        results = run_extraction(gateways, segments, output, args.workers, checkpoint_dir=checkpoint,
                                 batch_size=args.extraction_batch_size, labels=args.ontology_labels)
        summary = {role: dict(Counter(row["status"] for row in rows))
                   for role, rows in results.items()}
    elif args.stage == "kg":
        kg = run_kg(gateways, segments, output, args.workers, context_scope=args.validator_context)
        summary = {key: kg[key] for key in ("paired_segments", "baseline", "proposed_verified")}
    elif args.stage == "graph":
        summary = run_graph(gateways, segments, output, args.workers)
    else:
        summary = run_qa(gateways, load(output / "graph-proposed.json"),
                         segments, load_schema(), output, args.workers)
        save_json(output / "qa-metrics.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
