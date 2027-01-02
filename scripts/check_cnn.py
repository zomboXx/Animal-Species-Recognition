"""Verify frozen backbone, real bundle round-trip, pilot metrics and errors.

Requires a completed T1 pilot. Synthetic images below test contracts only.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from animallens.cnn import build_extractor, view_tensor, select_rows, sha256, write_json
from animallens.inference import load_predictor
from animallens.experiments import read_results
from animallens.preprocessing import prepare_view

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT/'artifacts/runs/T1-pilot')
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(4)
    directory = args.run_dir
    checks = {}
    bundle = torch.load(directory/'bundle.pt', map_location='cpu', weights_only=True)
    config = json.loads((directory/'config.json').read_text(encoding='utf-8'))
    meta = bundle['metadata']
    mapping = meta['class_mapping']
    labels = [m['label'] for m in mapping]
    extractor = build_extractor(None)
    extractor.load_state_dict(bundle['extractor_state'])
    pretrained = build_extractor()
    checks['trained_backbone_identical_to_pretrained'] = all(
        torch.equal(v, pretrained.state_dict()[k]) for k, v in extractor.state_dict().items())
    del pretrained
    extractor.train()
    before = {k: v.clone() for k, v in extractor.state_dict().items()}
    inputs = view_tensor(prepare_view(Image.new('RGB', (320, 180), 'white'))).unsqueeze(0)
    vectors = extractor(inputs.requires_grad_())
    checks['frozen_eval_no_grad_1280_finite'] = (
        vectors.shape == (1, 1280) and torch.isfinite(vectors).all().item()
        and not vectors.requires_grad and not any(p.requires_grad for p in extractor.parameters())
        and not any(m.training for m in extractor.modules()))
    checks['batchnorm_buffers_unchanged'] = all(torch.equal(v, extractor.state_dict()[k]) for k, v in before.items())
    expected = torch.tensor([(1 - m) / s for m, s in zip([.485, .456, .406], [.229, .224, .225])])
    checks['normalization_exact_and_no_second_resize'] = torch.allclose(inputs[0, :, 0, 0], expected) and inputs.shape == (1, 3, 224, 224)
    from torchvision.models import MobileNet_V2_Weights
    weights_transform = MobileNet_V2_Weights.IMAGENET1K_V2.transforms()
    checks['normalization_matches_weights_metadata'] = weights_transform.mean == [.485, .456, .406] and weights_transform.std == [.229, .224, .225]
    original = Image.new('RGBA', (80, 60), (255, 0, 0, 128))
    original.getexif()[274] = 6
    view = prepare_view(original)
    checks['shared_exif_alpha_input_unmodified'] = (view.stages['original_rgb'].size == (60, 80)
        and view.rgb.getpixel((0, 0)) == (255, 127, 127) and original.size == (80, 60) and original.getexif()[274] == 6)

    # Fail immediately if inference tries to download weights.
    with patch('torch.hub.download_url_to_file', side_effect=AssertionError('Unexpected network download')):
        predictor = load_predictor(directory/'bundle.pt')
    head = torch.nn.Linear(1280, 10).eval()
    head.load_state_dict(bundle['head_state'])
    samples = pd.read_csv(directory/'validation_selection.csv').groupby('label', sort=True).head(1)
    saved = pd.read_csv(directory/'predictions.csv').set_index('path')
    max_error, direct_error, examples = 0., 0., []
    for row in samples.to_dict('records'):
        with Image.open(ROOT/row['path']) as image:
            prediction = predictor.predict(image)
            tensor = view_tensor(prepare_view(image)).unsqueeze(0)
        with torch.no_grad():
            direct = head(extractor(tensor)).softmax(1)[0]
        returned = {s.label: s.score for s in prediction.top_k}
        direct_error = max(direct_error, max(abs(returned[label] - direct[i].item()) for i, label in enumerate(labels)))
        max_error = max(max_error, max(abs(returned[label] - saved.loc[row['path'], f'score_{label}']) for label in labels))
        checks[f'prediction_contract_{row["label"]}'] = (prediction.status == 'ok' and prediction.model_role == 'T1-pilot'
            and prediction.score_type == 'softmax' and len(prediction.top_k) == 10
            and abs(sum(returned.values()) - 1) < 1e-5 and prediction.elapsed_ms > 0
            and set(prediction.stages) == {'original_rgb', 'view_rgb'})
        examples.append({'path': row['path'], 'truth': row['label'], 'label': prediction.label,
                         'top_k': [asdict(s) for s in prediction.top_k], 'elapsed_ms': prediction.elapsed_ms})
    checks['direct_vs_loaded_model_consistent'] = direct_error < 1e-6
    checks['cpu_reload_vs_gpu_validation_consistent'] = max_error < 1e-4

    result = json.loads((directory/'result.json').read_text(encoding='utf-8'))
    table = pd.read_csv(directory/'predictions.csv')
    p, r, f1, _ = precision_recall_fscore_support(table.true_label, table.predicted_label, labels=labels, average='macro', zero_division=0)
    values = [accuracy_score(table.true_label, table.predicted_label), p, r, f1]
    checks['metrics_independently_recomputed'] = np.allclose(values, [result[k] for k in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']])
    selections = {split: pd.read_csv(directory/f'{split}_selection.csv') for split in ['train', 'validation']}
    regenerated = select_rows(ROOT/config['manifest'], mapping, config['seed'], config['train_per_class'], config['validation_per_class'])
    checks['selection_deterministic_and_no_test'] = all(
        set(t.split) == {split} and t.path.tolist() == [row['path'] for row in regenerated[split]]
        for split, t in selections.items()) and not set(selections['train'].path) & set(selections['validation'].path)
    history = pd.read_csv(directory/'history.csv')
    checks['checkpoint_selected_by_validation_loss'] = int(history.loc[history.validation_loss.idxmin(), 'epoch']) == meta['best_epoch']
    checks['manifest_and_source_traceable'] = (sha256(ROOT/config['manifest']) == meta['manifest_sha256']
        and sha256(ROOT/'src/animallens/preprocessing.py') == meta['preprocessing_sha256'])
    checks['result_compatible_with_ui_reader'] = any(r.run_id == result['run_id'] for r in read_results(directory.parent))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp/'corrupt.pt').write_bytes(b'not a torch checkpoint')
        torch.save({}, tmp/'empty.pt')
        bad_manifest = pd.read_csv(ROOT/config['manifest'], keep_default_na=False)
        train_index = bad_manifest.index[bad_manifest.split == 'train'][0]
        bad_manifest.loc[train_index, 'sha256'] = bad_manifest[bad_manifest.split == 'validation'].iloc[0].sha256
        bad_manifest.to_csv(tmp/'leak.csv', index=False)
        for name, action, errors in [
            ('missing_bundle_rejected', lambda: load_predictor(tmp/'absent.pt'), (FileNotFoundError,)),
            ('corrupt_bundle_rejected', lambda: load_predictor(tmp/'corrupt.pt'), (ValueError, RuntimeError)),
            ('missing_metadata_rejected', lambda: load_predictor(tmp/'empty.pt'), (ValueError,)),
            ('invalid_image_rejected', lambda: predictor.predict(None), (ValueError,)),
            ('cross_split_leakage_rejected', lambda: select_rows(tmp/'leak.csv', mapping, 42, 100, 20), (ValueError,)),
        ]:
            try:
                action()
                checks[name] = False
            except errors:
                checks[name] = True
        for name, field, value in [('normalization_mismatch_rejected', 'normalization', {'mean': [0, 0, 0], 'std': [1, 1, 1]}),
                                   ('preprocessing_mismatch_rejected', 'preprocessing_sha256', 'invalid')]:
            original_value = meta[field]
            meta[field] = value
            torch.save(bundle, tmp/'invalid.pt')
            meta[field] = original_value
            try:
                load_predictor(tmp/'invalid.pt')
                checks[name] = False
            except ValueError:
                checks[name] = True
    lazy = subprocess.run([sys.executable, '-c', "import sys; import animallens.inference; assert 'torch' not in sys.modules"], capture_output=True)
    checks['ui_import_stays_torch_optional'] = lazy.returncode == 0
    proc = subprocess.run([sys.executable, str(ROOT/'scripts/train_cnn.py'), '--epochs', '0'], capture_output=True)
    checks['invalid_training_cli_fails'] = proc.returncode == 2 and b'Invalid training' in proc.stderr
    cli = subprocess.run([sys.executable, str(ROOT/'scripts/predict_cnn.py'), '--bundle', str(directory/'bundle.pt'),
                          '--image', str(ROOT/samples.iloc[0]['path'])], capture_output=True)
    cli_result = json.loads(cli.stdout.decode('utf-8')) if cli.returncode == 0 else {}
    checks['prediction_cli_utf8_json_when_redirected'] = cli.returncode == 0 and cli_result.get('status') == 'ok' and bool(cli_result.get('stages'))
    checks = {k: bool(v) for k, v in checks.items()}
    evidence = {'passed': all(checks.values()), 'checks': checks, 'check_count': len(checks),
                'max_direct_reload_error': direct_error, 'max_cpu_gpu_score_error': max_error,
                'machine_runtime_seconds': time.perf_counter() - started, 'examples': examples,
                'limitations': 'Automated backend/contract checks; no browser visual inspection or human peer oral review. Pilot subset only.'}
    write_json(ROOT/'artifacts/evidence/g1_b_checks.json', evidence)
    print(json.dumps({k: v for k, v in evidence.items() if k != 'examples'}, indent=2))
    if not evidence['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
