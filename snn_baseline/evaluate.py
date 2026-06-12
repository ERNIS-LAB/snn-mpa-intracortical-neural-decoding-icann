"""
CLI Entry Point for SNN Evaluation

Usage:
    uv run snn_baseline/evaluate.py --model path/to/model.pt --data-dir snn_baseline/data
    uv run snn_baseline/evaluate.py --model-dir ./snn_baseline --data-dir snn_baseline/data
"""

import argparse
import glob
import os
import sys

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from snn_baseline.config import SNNConfig
    from snn_baseline.test import load_and_benchmark, print_benchmark_results
else:
    from .config import SNNConfig
    from .test import load_and_benchmark, print_benchmark_results


SESSIONS = [
    "indy_20161005_06.mat",
    "indy_20161006_02.mat",
    "indy_20161007_02.mat",
    "indy_20161011_03.mat",
    "indy_20161013_03.mat",
    "indy_20161014_04.mat",
]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained SNN on Primate Reaching sessions"
    )

    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        "--model",
        type=str,
        metavar="PATH",
        help="Single model checkpoint used for all sessions",
    )
    model_group.add_argument(
        "--model-dir",
        type=str,
        metavar="DIR",
        help="Directory to auto-discover per-session models matching best_model_{session}*.pt",
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Directory containing dataset files (default: ./data)",
    )
    parser.add_argument(
        "--sessions",
        nargs="+",
        metavar="SESSION",
        default=None,
        help="Sessions to evaluate (default: all 6 sessions)",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=64,
        help="Hidden layer size matching the trained checkpoint (default: 128)",
    )
    parser.add_argument(
        "--no-download",
        dest="download",
        action="store_false",
        help="Skip downloading dataset if not found",
    )

    args = parser.parse_args()

    sessions = args.sessions if args.sessions is not None else SESSIONS

    all_results = {}

    for session in sessions:
        if args.model:
            model_path = args.model
        else:
            pattern = os.path.join(args.model_dir, f"best_model_{session}*.pt")
            matches = glob.glob(pattern)
            if not matches:
                print(f"Warning: no model found for {session} (pattern: {pattern}), skipping.")
                continue
            model_path = matches[0]

        print(f"\n{'=' * 60}")
        print(f"Session: {session}")
        print(f"Model:   {model_path}")

        config = SNNConfig(
            data_dir=args.data_dir,
            filename=session,
            hidden_size=args.hidden_size,
        )

        results = load_and_benchmark(model_path, config, download=args.download)
        print_benchmark_results(results)
        all_results[session] = results

    if all_results:
        r2_scores = [r["r2"] for r in all_results.values()]
        print(f"\n{'=' * 60}")
        print(f"SUMMARY: Average R² across {len(r2_scores)} session(s): {sum(r2_scores) / len(r2_scores):.6f}")
        print("=" * 60)


if __name__ == "__main__":
    main()
