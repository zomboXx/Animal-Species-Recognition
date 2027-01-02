"""Explicit weight setup and reproducible T1 pilot training."""
import argparse
import sys
from pathlib import Path
from animallens.experiments import read_experiment
from animallens.cnn import train_head

ROOT = Path(__file__).resolve().parents[1]


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', choices=['T0', 'T1', 'T2', 'T3'], default='T1')
    parser.add_argument('--show-config', action='store_true', help='Inspect settings without training')
    parser.add_argument('--prepare-weights', action='store_true', help='Explicitly download ImageNet weights, then exit')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--train-per-class', type=int, default=100)
    parser.add_argument('--validation-per-class', type=int, default=20)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/runs/T1-pilot')
    args = parser.parse_args()
    config = read_experiment(ROOT/'configs/experiments.toml', args.run)
    config.update(device=args.device, train_per_class=args.train_per_class,
                  validation_per_class=args.validation_per_class)
    for name in ['epochs', 'batch_size']:
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    if args.show_config:
        import json
        print(json.dumps(config, indent=2))
        return
    try:
        if args.prepare_weights:
            from animallens.cnn import build_extractor
            build_extractor(device=args.device, allow_download=True)
            print('ImageNet IMAGENET1K_V2 weights ready in .cache/torch/checkpoints.')
            return
        import json
        result = train_head(config, ROOT/config['manifest'], args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, str(exc) + '\n')


if __name__ == '__main__':
    main()
