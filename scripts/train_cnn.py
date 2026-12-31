"""Entry point prepared for Phát. Does not pretend training is implemented."""
import argparse
from pathlib import Path
from animallens.experiments import read_experiment
from animallens.cnn import train_head

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', choices=['T0', 'T1', 'T2', 'T3'], default='T1')
    parser.add_argument('--show-config', action='store_true', help='Inspect planned settings without training')
    args = parser.parse_args()
    config = read_experiment(ROOT/'configs/experiments.toml', args.run)
    if args.show_config:
        import json
        print(json.dumps(config, indent=2))
        return
    try:
        train_head(config, ROOT/config['manifest'], ROOT/'artifacts/runs'/args.run)
    except NotImplementedError as exc:
        parser.exit(2, str(exc) + '\n')


if __name__ == '__main__':
    main()
