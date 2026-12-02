from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .gateways import save_json
from .qa import (
    CRITERIA, SENTENCE_FAITHFULNESS_PROTOCOL, judge_both_orders,
    pair_judgment_winners, qa_evaluation_efforts, sentence_faithfulness,
)
from .validation import rate


SYSTEMS = ("proposed", "baseline")
OUTCOMES = (*SYSTEMS, "tie")


def swap_outcomes(order_judgments):
    first, second = order_judgments
    if any(set(order) != set(CRITERIA) or not set(order.values()) <= set(SYSTEMS)
           for order in order_judgments):
        raise ValueError("Expected one vote per criterion and order on the two saved answers")
    return {criterion: first[criterion] if first[criterion] == second[criterion] else "tie"
            for criterion in CRITERIA}


def reassess_pair(gateway, saved):
    efforts = qa_evaluation_efforts(gateway)
    saved_efforts = saved.get("evaluation_efforts", {})
    if saved_efforts.get("pairwise") == efforts["pairwise"]:
        pair_winners = saved["pair_winners"]
        pair_judgments = saved.get("pair_judgments")
    else:
        pair_judgments = judge_both_orders(gateway, saved["question"], saved["answers"], SYSTEMS, reasons=True)
        pair_winners = pair_judgment_winners(pair_judgments)

    if (saved.get("faithfulness_protocol") == SENTENCE_FAITHFULNESS_PROTOCOL
            and saved_efforts.get("faithfulness") == efforts["faithfulness"]):
        faithfulness = saved["faithfulness"]
    else:
        faithfulness = {system: sentence_faithfulness(
            gateway, saved["question"], saved["answers"][system], saved["retrievals"][system]["context"],
        ) for system in SYSTEMS}
    return {"id": saved["id"], "swap_outcomes": swap_outcomes(pair_winners),
            "evaluation_efforts": efforts, "pair_winners": pair_winners,
            "pair_judgments": pair_judgments, "faithfulness": faithfulness}


def summarize_reassessment(rows):
    summary = {"questions": len(rows), "position_swap": {}, "faithfulness": {}}
    for criterion in CRITERIA:
        counts = Counter(row["swap_outcomes"][criterion] for row in rows)
        summary["position_swap"][criterion] = {outcome: counts[outcome] for outcome in OUTCOMES}
    for system in SYSTEMS:
        scores = [row["faithfulness"][system]["score"] for row in rows]
        defined = [score for score in scores if score is not None]
        summary["faithfulness"][system] = {
            "defined": len(defined), "undefined": len(scores) - len(defined),
            "mean": rate(sum(defined), len(defined)),
        }
    return summary


def run_qa_reassessment(gateway, saved, output, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda row: reassess_pair(gateway, row), saved))
    summary = summarize_reassessment(rows)
    summary["evaluation_efforts"] = qa_evaluation_efforts(gateway)
    save_json(output / "qa-reassessment.json", rows)
    return summary
