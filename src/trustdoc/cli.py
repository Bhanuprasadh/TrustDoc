import argparse
import json
from pathlib import Path

from trustdoc.pipeline import TrustDocPipeline, render_evidence_overlay


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trustdoc",
        description="TrustDoc — Evidence-Aware Selective Document Question Answering CLI",
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to document image")
    parser.add_argument("--question", type=str, required=True, help="Question to answer")
    parser.add_argument(
        "--estimator",
        type=Path,
        default=Path("artifacts/models/trustdoc_reliability_rapidocr.joblib"),
        help="Path to fitted reliability estimator joblib",
    )
    parser.add_argument(
        "--overlay-out",
        type=Path,
        default=None,
        help="Optional path to save annotated evidence bounding-box overlay PNG",
    )
    parser.add_argument("--device", type=str, default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    estimator, tau_low, tau_high = TrustDocPipeline.load_estimator(args.estimator)
    pipeline = TrustDocPipeline(
        reliability_estimator=estimator,
        tau_low=tau_low,
        tau_high=tau_high,
        device=args.device,
    )
    response = pipeline.run_on_image(args.image, args.question)
    if args.overlay_out is not None:
        render_evidence_overlay(args.image, response, args.overlay_out)

    print(json.dumps(response.model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
