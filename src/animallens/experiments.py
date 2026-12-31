"""Config and result-file readers shared by CLI and UI; no fabricated metrics."""
import json
from pathlib import Path
import tomllib
from .contracts import RunResult


def read_experiment(path, run_id: str) -> dict:
    with Path(path).open('rb') as f:
        data = tomllib.load(f)
    if run_id not in data['runs']:
        raise ValueError(f'Unknown run: {run_id}')
    return {'run_id': run_id, **data['shared'], **data['runs'][run_id]}


def read_results(directory) -> list[RunResult]:
    results = []
    for path in sorted(Path(directory).glob('*/result.json')):
        result = RunResult(**json.loads(path.read_text(encoding='utf-8')))
        if result.evidence_kind != 'measured':
            raise ValueError(f'{path}: fixture cannot appear in experiment results')
        results.append(result)
    return results
