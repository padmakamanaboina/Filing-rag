"""Offline analysis script for SEC filings RAG.
Week 3: Analyze results and generate reports.
"""
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


@dataclass
class ExperimentResult:
    name: str
    hit1: float
    hit5: float
    hit10: float
    mrr10: float
    n: int
    ms_per_query: int


def load_results(path: Path) -> list[ExperimentResult]:
    """Load results from JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    results = []
    for r in data.get("results", []):
        results.append(ExperimentResult(
            name=r.get("experiment", r.get("config", "unknown")),
            hit1=r.get("hit@1", 0),
            hit5=r.get("hit@5", 0),
            hit10=r.get("hit@10", 0),
            mrr10=r.get("mrr@10", 0),
            n=r.get("n", 0),
            ms_per_query=r.get("ms_per_query", 0)
        ))
    return results


def analyze_failures(path: Path) -> dict:
    """Analyze failure patterns from results."""
    data = json.loads(path.read_text(encoding="utf-8"))
    all_failures = []

    for r in data.get("results", []):
        for f in r.get("failures", []):
            all_failures.append({
                "experiment": r.get("experiment", r.get("config", "unknown")),
                "id": f["id"],
                "question": f["question"][:100],
                "gold": f["gold"][:3] if f.get("gold") else [],
                "top3": f["top3"][:3] if f.get("top3") else []
            })

    by_exp = {}
    for f in all_failures:
        exp = f["experiment"]
        by_exp[exp] = by_exp.get(exp, 0) + 1

    return {
        "total_failures": len(all_failures),
        "by_experiment": dict(sorted(by_exp.items(), key=lambda x: -x[1])[:10])
    }


def generate_report(dev_path: Path, test_path: Path) -> dict:
    """Generate a comparison report between dev and test splits."""
    dev_results = load_results(dev_path)
    test_results = load_results(test_path)

    report = {"dev": [], "test": [], "comparison": []}

    for d, t in zip(dev_results, test_results):
        report["dev"].append({
            "experiment": d.name,
            "hit@1": d.hit1, "hit@5": d.hit5, "hit@10": d.hit10, "mrr@10": d.mrr10
        })
        report["test"].append({
            "experiment": t.name,
            "hit@1": t.hit1, "hit@5": t.hit5, "hit@10": t.hit10, "mrr@10": t.mrr10
        })
        report["comparison"].append({
            "experiment": d.name,
            "dev_hit5": d.hit5,
            "test_hit5": t.hit5,
            "gap": t.hit5 - d.hit5
        })

    return report


def main():
    """Run offline analysis."""
    data_dir = Path("data")
    results_dir = Path("results")

    # BM25 baseline
    print("=" * 60)
    print("WEEK 1 & 2 RESULTS ANALYSIS")
    print("=" * 60)

    # Week 1
    week1_path = results_dir / "week1_bm25.json"
    if week1_path.exists():
        results = load_results(week1_path)
        print("\nWeek 1 BM25 Baseline:")
        print("-" * 40)
        for r in results:
            print(f"{r.name:45} hit@5={r.hit5:.3f} mrr@10={r.mrr10:.3f}")

    # Week 2 Dev
    week2_dev_path = results_dir / "week2_dev.json"
    if week2_dev_path.exists():
        results = load_results(week2_dev_path)
        print("\nWeek 2 Dev Split Results:")
        print("-" * 40)
        for r in results:
            print(f"{r.name:40} h@1={r.hit1:.2f} h@5={r.hit5:.2f} h@10={r.hit10:.2f} mrr={r.mrr10:.3f} ms={r.ms_per_query}")

    # Week 2 Test
    week2_test_path = results_dir / "week2_test.json"
    if week2_test_path.exists():
        results = load_results(week2_test_path)
        print("\nWeek 2 Test Split Results (final):")
        print("-" * 40)
        for r in results:
            print(f"{r.name:40} h@1={r.hit1:.2f} h@5={r.hit5:.2f} h@10={r.hit10:.2f} mrr={r.mrr10:.3f}")

    # Analysis
    print("\n" + "=" * 60)
    print("KEY INSIGHTS")
    print("=" * 60)

    # Best BM25 configuration
    bm25_results = [r for r in load_results(week2_dev_path) if "bm25" in r.name]
    if bm25_results:
        best = max(bm25_results, key=lambda r: r.hit5)
        print(f"\n1. Best BM25 config: {best.name}")
        print(f"   hit@5 = {best.hit5:.3f} (vs oracle: 0.313)")

    # Filter effectiveness (from full results)
    data = json.loads(week2_dev_path.read_text()) if week2_dev_path.exists() else {}
    for r in data.get("results", []):
        if "filter" in r and r["filter"]:
            print(f"\n2. Company filter effectiveness for {r['experiment']}:")
            print(f"   Applied to {r['filter']['applied']*100:.0f}% of queries")
            print(f"   Gold doc kept when applied: {r['filter']['gold_doc_kept']*100:.0f}%")

    # Failure analysis
    failures = analyze_failures(week2_dev_path)
    print(f"\n3. Total failures (miss@5): {failures['total_failures']}")
    print("   Breakdown by experiment:")
    for exp, count in list(failures.get("by_experiment", {}).items())[:5]:
        print(f"   - {exp}: {count} failures")

    # Output JSON report
    report = generate_report(week2_dev_path, week2_test_path) if week2_test_path.exists() else {}
    report_path = results_dir / "analysis.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n4. Full report saved to: {report_path}")


if __name__ == "__main__":
    main()