"""Predict a real image with a local trained bundle, without network access."""
import argparse
import json
import sys
from pathlib import Path
from dataclasses import asdict
from PIL import Image
from animallens.inference import load_predictor


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    try:
        predictor = load_predictor(args.bundle, args.device)
        with Image.open(args.image) as image:
            result = predictor.predict(image)
        payload = asdict(result)
        payload['stages'] = {key: {'mode': value.mode, 'size': value.size} for key, value in result.stages.items()}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        parser.exit(2, str(exc) + '\n')


if __name__ == '__main__':
    main()
