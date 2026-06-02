"""Command-line interface for acdentnet."""

from __future__ import annotations

import argparse
import json
import sys

from acdentnet import DiscrepancyPredictor


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="acdentnet",
        description="Predict tooth discrepancy from a maxilla or mandible dental image.",
    )
    p.add_argument("image", help="Path to the input dental image.")
    p.add_argument(
        "--model", "-m", default=None,
        help="Path to heatmap_best.pth weights. "
             "If omitted, downloads automatically from Hugging Face Hub.",
    )
    p.add_argument(
        "--arch", "-a", choices=["maxilla", "mandible"], default=None,
        help="Jaw arch. Auto-detected from heatmap if not specified.",
    )
    p.add_argument(
        "--gender", "-g", choices=["male", "female"], default="male",
        help="Patient gender for Moyers table (default: male).",
    )
    p.add_argument(
        "--incisor-sum", type=float, default=None,
        help="Sum of 4 lower incisor widths in mm (required for maxilla with scale).",
    )
    p.add_argument(
        "--output", "-o", default=None,
        help="Save annotated image to this path.",
    )
    p.add_argument("--json", action="store_true", help="Print result as JSON.")

    scale_group = p.add_mutually_exclusive_group()
    scale_group.add_argument(
        "--scale", action="store_true", default=None,
        help="Image contains a 5mm scale reference line (enables mm measurements).",
    )
    scale_group.add_argument(
        "--no-scale", action="store_true", default=False,
        help="No scale reference in image — measurements shown in pixels only.",
    )
    return p


def _ask_scale() -> bool:
    """Interactively ask the user if a scale reference is present."""
    while True:
        ans = input("Does the image contain a 5mm scale reference line? [Y/n]: ").strip().lower()
        if ans in ("", "y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("Please enter 'y' or 'n'.")


def _print_result(result) -> None:
    print(f"Arch   : {result.arch}")
    print(f"Gender : {result.gender}")
    print(f"Scale  : {'yes' if result.has_scale else 'no'}")
    print()

    if not result.has_scale:
        print("No scale reference — measurements in pixels only.")
        print(f"Lower incisor sum   : {result.lower_incisor_sum_px:.1f} px")
        print(f"Left available      : {result.left_available_px:.1f} px")
        print(f"Right available     : {result.right_available_px:.1f} px")
        print()
        print("Tanaka-Johnston / Moyers formulas require mm measurements.")
        print("Add a 5mm scale reference to the image and re-run with --scale.")
        return

    print(f"Lower incisor sum   : {result.lower_incisor_sum_mm:.2f} mm")
    print(f"Left available      : {result.left_available_mm:.2f} mm")
    print(f"Right available     : {result.right_available_mm:.2f} mm")
    print()
    print(f"Tanaka-Johnston  predicted/side : {result.tanaka.predicted_per_side_mm:.2f} mm")
    print(f"  Left  discrepancy : {result.tanaka.left_discrepancy_mm:+.2f} mm")
    print(f"  Right discrepancy : {result.tanaka.right_discrepancy_mm:+.2f} mm")
    tanaka_interp = result.tanaka.interpretation()
    print(f"  Mean  discrepancy : {result.tanaka.mean_discrepancy_mm:+.2f} mm  → {tanaka_interp}")
    print()
    print(f"Moyers           predicted/side : {result.moyers.predicted_per_side_mm:.2f} mm")
    print(f"  Left  discrepancy : {result.moyers.left_discrepancy_mm:+.2f} mm")
    print(f"  Right discrepancy : {result.moyers.right_discrepancy_mm:+.2f} mm")
    moyers_interp = result.moyers.interpretation()
    print(f"  Mean  discrepancy : {result.moyers.mean_discrepancy_mm:+.2f} mm  → {moyers_interp}")


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)

    # Resolve has_scale: explicit flag > interactive prompt
    if args.no_scale:
        has_scale = False
    elif args.scale:
        has_scale = True
    else:
        has_scale = _ask_scale()

    try:
        predictor = DiscrepancyPredictor(args.model)
        result = predictor.predict(
            args.image,
            arch=args.arch,
            gender=args.gender,
            has_scale=has_scale,
            lower_incisor_sum_mm=args.incisor_sum,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        _print_result(result)

    if args.output:
        out = predictor.annotate_and_save(
            args.image, args.output,
            arch=args.arch, gender=args.gender,
            has_scale=has_scale,
            lower_incisor_sum_mm=args.incisor_sum,
        )
        print(f"\nAnnotated image saved to: {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
