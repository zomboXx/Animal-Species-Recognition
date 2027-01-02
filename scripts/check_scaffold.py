"""Smoke checks for the handoff, not model quality or student completion."""
from pathlib import Path
from datetime import datetime, timezone
import json
import sys
import time

import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest
from animallens.contracts import Prediction, RunResult
from animallens.experiments import read_experiment
from animallens.inference import FixturePredictor, UnavailablePredictor

ROOT = Path(__file__).resolve().parents[1]


def main():
    started = time.perf_counter()
    checks = {}
    unavailable = UnavailablePredictor().predict(Image.new('RGB', (8, 8)))
    checks['normal_mode_no_fabricated_prediction'] = unavailable.status == 'unavailable' and unavailable.label is None
    fixture = FixturePredictor().predict(Image.new('RGB', (8, 8)))
    checks['fixture_explicitly_identified'] = fixture.status == 'fixture' and fixture.model_role == 'fixture'
    try:
        Prediction(status='unavailable', label='cat')
    except ValueError:
        checks['rejects_unavailable_with_label'] = True
    try:
        RunResult('invalid', 'test', 1, {}, 90, .5, .5, .5, 1)
    except ValueError:
        checks['rejects_percentage_as_ratio'] = True
    configs = {run: read_experiment(ROOT/'configs/experiments.toml', run) for run in ['T0', 'T1', 'T2', 'T3']}
    checks['four_configs_share_fixed_protocol'] = all(c['freeze_backbone'] and c['num_classes'] == 10 for c in configs.values())
    mapping = json.loads((ROOT/'data/metadata/class_mapping.json').read_text(encoding='utf-8'))
    manifest = pd.read_csv(ROOT/'data/metadata/manifest.csv')
    counts = manifest['split'].value_counts().to_dict()
    checks['manifest_v2_counts'] = counts == {'train': 18307, 'validation': 3941, 'test': 3930}
    checks['ten_labels_match_mapping'] = set(manifest.label) == {c['label'] for c in mapping} and len(mapping) == 10
    checks['no_path_checksum_group_cross_split'] = all(manifest.groupby(col)['split'].nunique().max() == 1 for col in ['path', 'sha256', 'group_id'])
    app = AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    checks['app_initializes_without_torch_or_model'] = not app.exception and any('Chưa có model' in x.value for x in app.info)
    app.button[0].click().run()
    checks['app_empty_upload_handled'] = not app.exception and any('chọn ảnh' in x.value for x in app.warning)
    app.checkbox[0].check().run()
    app.button[1].click().run()
    checks['ui_fixture_path_labeled'] = not app.exception and any('không phải kết quả' in x.value for x in app.warning) and len(app.dataframe) >= 1
    # Inspect config without training or downloading anything.
    import subprocess
    proc = subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'scripts/train_cnn.py'), '--show-config'], capture_output=True, text=True, encoding='utf-8', cwd=ROOT)
    checks['config_cli_inspects_without_training'] = proc.returncode == 0 and json.loads(proc.stdout)['run_id'] == 'T1'
    assert len(checks) == 12 and all(checks.values()), checks
    result = {'verified_at_utc': datetime.now(timezone.utc).isoformat(), 'passed': True,
              'checks': checks, 'machine_runtime_seconds': time.perf_counter()-started,
              'validation_method': 'Python smoke checks, metadata integrity and Streamlit AppTest; no browser visual inspection',
              'limitations': 'Scaffold regression checks only. CNN quality, CUDA, test inference and student readiness are outside this script.'}
    path = ROOT/'artifacts/evidence/scaffold_regression_checks.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'passed': True, 'checks': len(checks), 'evidence': path.relative_to(ROOT).as_posix()}))


if __name__ == '__main__':
    main()
