"""Command-line entry point for DigitLab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from PIL import Image
from sklearn.metrics import classification_report

from digitlab.images import predict_digit
from digitlab.modeling import benchmark_models
from digitlab.visualization import plot_confusion_matrix, plot_model_comparison


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark handwritten-digit models and optionally classify one image."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--image", type=Path, help="Optional image containing one handwritten digit.")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = benchmark_models(
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        random_state=args.random_state,
    )

    print("\nModel comparison (sorted by training-split CV accuracy):")
    print(result.comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected model: {result.best_model_name}")

    report = classification_report(
        result.y_test,
        result.y_pred,
        labels=list(range(10)),
        output_dict=True,
        zero_division=0,
    )
    (args.output_dir / "model_comparison.csv").write_text(
        result.comparison.to_csv(index=False), encoding="utf-8"
    )
    (args.output_dir / "classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    joblib.dump(result.best_model, args.output_dir / "best_digit_model.joblib")

    comparison_figure = plot_model_comparison(result.comparison)
    comparison_figure.savefig(args.output_dir / "model_comparison.png", dpi=160, bbox_inches="tight")
    plot_confusion_matrix(result).savefig(
        args.output_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight"
    )
    import matplotlib.pyplot as plt
    plt.close(comparison_figure)
    plt.close("all")

    if args.image:
        with Image.open(args.image) as uploaded:
            prediction, scores = predict_digit(result.best_model, uploaded)
        top_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:3]
        print(f"\nImage prediction: {prediction}")
        print("Top probabilities:")
        for digit, probability in top_scores:
            print(f"  {digit}: {probability:.1%}")

    print(f"\nArtifacts saved to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
