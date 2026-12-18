import json
import argparse
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Compare two benchmark runs.")
    parser.add_argument("baseline", help="Path to baseline benchmark_report.json")
    parser.add_argument("current", help="Path to current benchmark_report.json")
    
    args = parser.parse_args()
    
    try:
        with open(args.baseline, "r") as f:
            base_data = json.load(f)
        with open(args.current, "r") as f:
            curr_data = json.load(f)
    except Exception as e:
        print(f"Error reading report files: {e}")
        sys.exit(1)
        
    base_results = base_data.get("results", {})
    curr_results = curr_data.get("results", {})
    
    print(f"Comparison: {base_data.get('run_id')} (Baseline) vs {curr_data.get('run_id')} (Current)")
    print("-" * 50)
    
    all_metrics = set(base_results.keys()) | set(curr_results.keys())
    
    for metric in sorted(all_metrics):
        base_score = base_results.get(metric, {}).get("score", None)
        curr_score = curr_results.get(metric, {}).get("score", None)
        
        if base_score is None:
            print(f"{metric:25} : N/A -> {curr_score*100:.1f}% (NEW)")
        elif curr_score is None:
            print(f"{metric:25} : {base_score*100:.1f}% -> N/A (REMOVED)")
        else:
            diff = curr_score - base_score
            sign = "+" if diff >= 0 else ""
            print(f"{metric:25} : {curr_score*100:.1f}% ({sign}{diff*100:.1f}%)")

if __name__ == "__main__":
    main()
