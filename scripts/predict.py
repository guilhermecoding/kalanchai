"""CLI to classify one or more bean leaf images using a trained PyTorch checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bean_disease.inference import BeanDiseasePredictor


def _print_result(result: dict) -> None:
    print(f"\nImage: {result.get('image_path', '<in-memory>')}")
    print(f"Predicted class : {result['predicted_class']} ({result['confidence'] * 100:.2f}%)")
    print("Class probabilities:")
    for cls_name, prob in result["probabilities"].items():
        bar = "#" * int(round(prob * 25))
        print(f"  - {cls_name:<20s}: {prob * 100:6.2f}%  {bar}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run bean leaf disease prediction with PyTorch.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained best.pt checkpoint.")
    parser.add_argument("--image", type=str, required=True, help="Path to a bean leaf image or directory of images.")
    parser.add_argument("--device", type=str, default=None, help="Force 'cpu' or 'cuda'.")
    parser.add_argument("--tta", action="store_true", help="Enable 3-view Test-Time Augmentation.")
    parser.add_argument("--json", action="store_true", help="Output raw JSON instead of formatted text.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictor = BeanDiseasePredictor(checkpoint_path=args.checkpoint, device=args.device)
    target = Path(args.image)

    if target.is_dir():
        results = predictor.predict_directory(target, tta=args.tta)
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            for item in results:
                _print_result(item)
    else:
        result = predictor.predict_image(target, tta=args.tta)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            _print_result(result)


if __name__ == "__main__":
    main()
