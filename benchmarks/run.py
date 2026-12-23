import asyncio
import argparse
import json
import sys
import uuid
import logging
from pathlib import Path
from datetime import datetime

# Setup basic logging for CLI
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

from benchmarks.core.dataset import load_dataset
from benchmarks.core.collector import BenchmarkCollector
from benchmarks.core.runner import BenchmarkRunner
from benchmarks.core.reporter import BenchmarkReporter
from benchmarks.evaluators import default_evaluators


async def run_one(dataset_path: Path, output_dir: Path, suite_id: str, engine: str) -> dict:
    dataset = load_dataset(dataset_path)
    run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    print(f"\n=== {dataset.dataset_id} ({run_id}) ===")
    print(f"Question: {dataset.question}")

    collector = BenchmarkCollector(run_id, output_dir)
    await BenchmarkRunner(run_id, collector, engine).run(dataset)
    collector.archive()

    reporter = BenchmarkReporter(run_id, output_dir)
    artifacts = collector.get_all()
    scores = {}
    for evaluator in default_evaluators():
        result = await evaluator.evaluate(artifacts, dataset)
        reporter.add_result(evaluator.name, result)
        scores[evaluator.name] = result.score
    reporter.generate(dataset)

    print("  " + "  ".join(f"{name}={score:.2f}" for name, score in scores.items()))
    return {"dataset_id": dataset.dataset_id, "run_id": run_id, "suite_id": suite_id, "scores": scores}


async def main():
    parser = argparse.ArgumentParser(description="Run ResearchOS benchmarks.")
    parser.add_argument(
        "--dataset", required=True,
        help="A YAML dataset file, or a directory of them (e.g. benchmarks/datasets/core).",
    )
    parser.add_argument("--output", default="benchmarks/results", help="Directory to store benchmark outputs.")
    parser.add_argument("--engine", choices=["pipeline", "agent"], default="pipeline",
                        help="Fixed research rounds, or the agent that chooses its own searches.")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if dataset_path.is_dir():
        dataset_files = sorted(dataset_path.glob("*.yaml"))
    elif dataset_path.exists():
        dataset_files = [dataset_path]
    else:
        print(f"Dataset not found: {args.dataset}")
        sys.exit(1)
    if not dataset_files:
        print(f"No .yaml datasets in {args.dataset}")
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    suite_id = f"suite_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    results = []
    for path in dataset_files:
        results.append(await run_one(path, output_dir, suite_id, args.engine))

    # Mean score per evaluator across all questions
    names = list(results[0]["scores"].keys())
    means = {n: sum(r["scores"][n] for r in results) / len(results) for n in names}

    print(f"\n=== Summary: {len(results)} question(s) ===")
    width = max(len(n) for n in names)
    for n in names:
        print(f"  {n.ljust(width)}  {means[n]:.3f}")

    summary_path = output_dir / f"{suite_id}_summary.json"
    summary_path.write_text(json.dumps({"suite_id": suite_id, "engine": args.engine, "mean_scores": means, "runs": results}, indent=2))
    print(f"\nSummary written to {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())
