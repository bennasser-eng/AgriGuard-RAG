"""
Benchmark for the hybrid search and the router.

Structure:
    load_dataset()      -> read tests/test_data/dataset.json
    evaluate_router()   -> accuracy, per-class accuracy
    evaluate_retrieval()-> Hit Rate, Recall, Precision, MRR, latency
    report()            -> print + return a dict (usable in CI)
    main()              -> argparse: --dataset --k --output

- IntentRouter() and HybridRetriever() are created ONCE, not per query.
- One failing query no longer crashes the whole benchmark.
- Results are returned and optionally saved as JSON, not only printed.
- k is a single parameter (was 5 by default, 10 in __main__).
"""

import argparse
import configparser
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List


# --- Config ----
config_path = Path(".config")
if config_path.exists():
    cfg = configparser.ConfigParser()
    cfg.read(config_path)
    if cfg.has_section("qdrant"):
        os.environ["QDRANT_URL"] = cfg.get("qdrant", "QDRANT_URL")
        os.environ["QDRANT_API_KEY"] = cfg.get("qdrant", "QDRANT_API_KEY")
        os.environ["COLLECTION_NAME"] = cfg.get("qdrant", "COLLECTION_NAME")
    
    if cfg.has_section("groq"):
        os.environ["GROQ_API_KEY"] = cfg.get("groq", "GROQ_API_KEY")
    

from src.retrieval.hybrid_search import HybridRetriever
from src.router.router import IntentRouter


# Router labels in the dataset: 0 = SIMPLE, 1 = COMPLEX, 2 = HORS_CONTEXT
ROUTE_MAPPING = {
    "SIMPLE": 0,
    "COMPLEXE": 1,
    "HORS_CONTEXT": 2,
}
CLASS_NAMES = {0: "SIMPLE", 1: "COMPLEX", 2: "HORS_CONTEXT"}


def load_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier de test introuvable : {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_router(data: List[Dict[str, Any]], router: IntentRouter) -> Dict[str, Any]:
    """Accuracy of the router, overall and per class."""
    correct = 0
    total = 0
    by_class: Dict[int, Dict[str, int]] = {
        cls: {"correct": 0, "total": 0} for cls in CLASS_NAMES
    }
    failures: List[Dict[str, Any]] = []

    for item in data:
        expected = item.get("router_label")
        if expected is None:
            continue
        try:
            decision = router.route(query=item["question"])
            val = getattr(decision.complexity, "value", str(decision.complexity)).upper()
            predicted = ROUTE_MAPPING.get(val, -1)
        except Exception as e:    # one query must not kill the benchmark
            failures.append({"question": item["question"], "error": str(e)})
            continue

        total += 1
        if expected in by_class:
            by_class[expected]["total"] += 1
        if predicted == expected:
            correct += 1
            if expected in by_class:
                by_class[expected]["correct"] += 1
        else:
            failures.append({
                "question": item["question"],
                "expected": CLASS_NAMES.get(expected, expected),
                "predicted": CLASS_NAMES.get(predicted, predicted),
            })

    return {
        "total": total,
        "accuracy": (correct / total * 100) if total else 0.0,
        "by_class": {
            CLASS_NAMES[cls]: {
                "accuracy": (s["correct"] / s["total"] * 100) if s["total"] else 0.0,
                "correct": s["correct"],
                "total": s["total"],
            }
            for cls, s in by_class.items()
        },
        "failures": failures,
    }


def evaluate_retrieval(data: List[Dict[str, Any]], retriever: HybridRetriever, k: int) -> Dict[str, Any]:
    """Hit Rate, Recall, Precision, MRR and latency, at top-k."""
    count = 0
    hits = 0
    recalls, precisions, mrr_scores, latencies = [], [], [], []
    failures: List[Dict[str, Any]] = []

    for item in data:
        expected_amms = [str(a).strip() for a in item.get("expected_amm", []) if a]
        if not expected_amms or item.get("type") == "salutation":
            continue

        try:
            t0 = time.perf_counter()
            results = retriever.search(query=item["question"], top_k=k)
            latencies.append((time.perf_counter() - t0) * 1000)
        except Exception as e:
            failures.append({"question": item["question"], "error": str(e)})
            continue

        count += 1
        retrieved = [str(r.get("numero_amm", "")).strip() for r in results]
        expected_set = set(expected_amms)
        matched_set = set(a for a in retrieved if a in expected_set)

        hits += 1 if matched_set else 0
        recalls.append(len(matched_set) / len(expected_set))
        # Precision on UNIQUE matched docs, over k returned docs
        precisions.append(len(matched_set) / k)

        rr = 0.0
        for rank, amm in enumerate(retrieved, start=1):
            if amm in expected_set:
                rr = 1.0 / rank
                break
        mrr_scores.append(rr)

    def mean(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return {
        "queries": count,
        "hit_rate": (hits / count * 100) if count else 0.0,
        "recall": mean(recalls) * 100,
        "precision": mean(precisions) * 100,
        "mrr": mean(mrr_scores),
        "latency_ms": mean(latencies),
        "failures": failures,
    }


def report(router_res: Dict[str, Any], retrieval_res: Dict[str, Any], k: int) -> Dict[str, Any]:
    """Print a readable summary and return the full results dict."""
    results = {"k": k, "router": router_res, "retrieval": retrieval_res}

    print("=" * 50)
    print(" 1. PERFORMANCE DU ROUTEUR")
    print("=" * 50)
    print(f"Accuracy globale : {router_res['accuracy']:.2f}% "
          f"({router_res['total']} requêtes)")
    for name, s in router_res["by_class"].items():
        print(f" - {name:<13}: {s['accuracy']:.1f}% ({s['correct']}/{s['total']})")

    print("\n" + "=" * 50)
    print(f" 2. PERFORMANCE DU RETRIEVAL (k={k})")
    print("=" * 50)
    print(f"Hit Rate@{k}     : {retrieval_res['hit_rate']:.2f}%")
    print(f"Recall@{k}       : {retrieval_res['recall']:.2f}%")
    print(f"Precision@{k}    : {retrieval_res['precision']:.2f}%")
    print(f"MRR@{k}          : {retrieval_res['mrr']:.3f}")
    print(f"Latence moyenne : {retrieval_res['latency_ms']:.1f} ms")
    print("=" * 50)
    return results


def run_benchmark(dataset_path: str = "tests/evaluation/questions.json", k: int = 5) -> Dict[str, Any]:
    data = load_dataset(dataset_path)
    print(f"Lancement du benchmark sur {len(data)} requêtes (Top-k = {k})...\n")

    # Created ONCE: loading them per query was the main cost of the old version.
    router = IntentRouter()
    retriever = HybridRetriever()

    router_res = evaluate_router(data, router)
    retrieval_res = evaluate_retrieval(data, retriever, k)
    return report(router_res, retrieval_res, k)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark hybrid search + router")
    parser.add_argument("--dataset", default="tests/evaluation/questions.json")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", default=None, help="Save results as JSON, e.g. results.json")
    args = parser.parse_args()

    results = run_benchmark(dataset_path=args.dataset, k=args.k)
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"\nRésultats sauvegardés dans {args.output}")


if __name__ == "__main__":
    main()
