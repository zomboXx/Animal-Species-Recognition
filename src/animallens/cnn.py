"""Frozen MobileNetV2 features and a train-only linear classification head.

Torch imports stay inside functions so the UI can start without DL packages.
"""
import hashlib
import json
from pathlib import Path
import random
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
WEIGHTS_ID = 'IMAGENET1K_V2'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def resolve_device(device='auto'):
    import torch
    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if device not in {'cpu', 'cuda'}:
        raise ValueError('device must be auto, cpu or cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    return device


def build_extractor(weights_id=WEIGHTS_ID, device='cpu', *, allow_download=False):
    """Frozen eval-mode N×1280 extractor; None creates an uninitialized model.

    Setup must explicitly permit downloads. Inference passes None and restores
    the entire backbone state, including BatchNorm running statistics.
    """
    import torch
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
    if weights_id not in {None, WEIGHTS_ID}:
        raise ValueError('Only IMAGENET1K_V2 weights are supported')
    weights = MobileNet_V2_Weights.IMAGENET1K_V2 if weights_id else None
    if weights:
        torch.hub.set_dir(str(ROOT / '.cache/torch'))
        cached = Path(torch.hub.get_dir()) / 'checkpoints' / Path(weights.url).name
        if not cached.exists() and not allow_download:
            raise FileNotFoundError('Weights absent. Run train_cnn.py --prepare-weights explicitly.')
    model = mobilenet_v2(weights=weights)

    class FrozenExtractor(torch.nn.Sequential):
        def train(self, mode=True):
            return super().train(False)

        def forward(self, inputs):
            with torch.no_grad():
                return super().forward(inputs)

    extractor = FrozenExtractor(model.features, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(1))
    extractor.requires_grad_(False)
    return extractor.to(resolve_device(device)).eval()


def view_tensor(view):
    """Only tensor conversion + pretrained normalization; no resize/crop."""
    from torchvision.transforms.functional import pil_to_tensor, normalize
    if view.rgb.mode != 'RGB' or view.rgb.size != (224, 224):
        raise ValueError('Expected shared prepare_view RGB 224x224 output')
    return normalize(pil_to_tensor(view.rgb).float().div(255), MEAN, STD)


def select_rows(manifest_path, mapping, seed, train_per_class, validation_per_class):
    """Validate fixed manifest v2, then deterministically subsample by path."""
    import pandas as pd
    rows = pd.read_csv(manifest_path, keep_default_na=False)
    labels = [m['label'] for m in mapping]
    if [m['class_id'] for m in mapping] != list(range(10)) or len(set(labels)) != 10:
        raise ValueError('Expected ordered 10-class mapping')
    if rows['split'].value_counts().to_dict() != {'train': 18307, 'validation': 3941, 'test': 3930}:
        raise ValueError('Expected locked manifest v2 counts')
    if rows.path.duplicated().any() or set(rows.label) != set(labels):
        raise ValueError('Manifest paths or labels invalid')
    if any(rows.groupby(col)['split'].nunique().max() != 1 for col in ['sha256', 'group_id']):
        raise ValueError('Cross-split duplicate group/checksum')
    folders = {m['source_folder']: m['label'] for m in mapping}
    if not (rows.source_folder.map(folders) == rows.label).all() or not (rows.status == 'valid').all():
        raise ValueError('Manifest folder/label/status mismatch')
    selected = {}
    for split, limit in [('train', train_per_class), ('validation', validation_per_class)]:
        if limit < 1:
            raise ValueError('Per-class pilot limits must be positive')
        subset = []
        for label in labels:
            candidates = rows[(rows.split == split) & (rows.label == label)].to_dict('records')
            candidates.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['path']}".encode()).hexdigest())
            if len(candidates) < limit:
                raise ValueError(f'{split}/{label}: insufficient samples')
            subset.extend(candidates[:limit])
        selected[split] = subset
    return selected


def extract_rows(extractor, rows, labels, batch_size, device, root):
    import torch
    from PIL import Image
    from .preprocessing import prepare_view
    started = time.perf_counter()
    features, targets = [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        inputs = []
        for row in batch:
            path = (root / row['path']).resolve()
            if not path.is_relative_to(root.resolve()) or sha256(path) != row['sha256']:
                raise ValueError(f"Image path/checksum mismatch: {row['path']}")
            with Image.open(path) as image:
                inputs.append(view_tensor(prepare_view(image, 'P1')))
        values = extractor(torch.stack(inputs).to(device)).cpu()
        if values.shape != (len(batch), 1280) or not torch.isfinite(values).all():
            raise ValueError('Invalid CNN features')
        features.append(values)
        targets.extend(labels.index(r['label']) for r in batch)
        print(f"features {rows[0]['split']}: {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
    return torch.cat(features), torch.tensor(targets, dtype=torch.long), time.perf_counter() - started


def train_head(config: dict, manifest_path, output_dir):
    """Run T1 pilot, select head by validation CE, never decode test images."""
    import numpy as np
    import torch
    import torchvision
    import pandas as pd
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    from .contracts import RunResult
    from dataclasses import asdict
    from matplotlib.figure import Figure

    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    if (config['run_id'] != 'T1' or config['policy'] != 'P1' or config['lbp_radii']
            or not config['freeze_backbone'] or config['num_classes'] != 10
            or config['backbone'] != 'mobilenet_v2' or config['weights'] != WEIGHTS_ID
            or config['optimizer'] != 'Adam'):
        raise ValueError('This trainer implements frozen T1 + Adam only; T0/T2/T3 are later work')
    if config['epochs'] < 1 or config['batch_size'] < 1 or not np.isfinite(config['learning_rate']) or config['learning_rate'] <= 0:
        raise ValueError('Invalid training hyperparameters')
    device = resolve_device(config.get('device', 'auto'))
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root = Path(config.get('project_root', ROOT)).resolve()
    mapping_path = root / config['class_mapping']
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
    labels = [m['label'] for m in mapping]
    selected = select_rows(manifest_path, mapping, seed, config.get('train_per_class', 100), config.get('validation_per_class', 20))
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite an existing run: {output}')
    extractor = build_extractor(device=device, allow_download=config.get('allow_download', False))
    output.mkdir(parents=True)
    write_json(output / 'config.json', config)
    env = {'python': __import__('sys').version, 'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
           'device': device, 'cuda_runtime': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           'vram_bytes': torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None}
    write_json(output / 'environment.json', env)
    tensors, extraction_seconds = {}, {}
    for split, rows in selected.items():
        pd.DataFrame(rows).to_csv(output / f'{split}_selection.csv', index=False)
        x, y, seconds = extract_rows(extractor, rows, labels, config['batch_size'], device, root)
        tensors[split] = (x.to(device), y.to(device))
        extraction_seconds[split] = seconds
    head = torch.nn.Linear(1280, 10).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=config['learning_rate'])
    criterion = torch.nn.CrossEntropyLoss()
    history, best_loss, best_epoch, best_state = [], float('inf'), 0, None
    training_started = time.perf_counter()
    x, y = tensors['train']
    vx, vy = tensors['validation']
    for epoch in range(1, config['epochs'] + 1):
        head.train()
        order = torch.randperm(len(y), device=device)
        for ids in order.split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            train_logits, val_logits = head(x), head(vx)
            record = {'epoch': epoch, 'train_loss': criterion(train_logits, y).item(),
                      'validation_loss': criterion(val_logits, vy).item(),
                      'train_accuracy': (train_logits.argmax(1) == y).float().mean().item(),
                      'validation_accuracy': (val_logits.argmax(1) == vy).float().mean().item()}
        if not all(np.isfinite(v) for v in record.values()):
            raise ValueError('Non-finite training result')
        history.append(record)
        if record['validation_loss'] < best_loss:
            best_loss, best_epoch = record['validation_loss'], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        print(json.dumps(record), flush=True)
    training_seconds = time.perf_counter() - training_started
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        probabilities = head(vx).softmax(1).cpu().numpy()
    predicted, truth = probabilities.argmax(1), vy.cpu().numpy()
    p, r, f1, _ = precision_recall_fscore_support(truth, predicted, labels=range(10), average='macro', zero_division=0)
    metadata = {'format_version': 1, 'model_role': 'T1-pilot', 'architecture': 'mobilenet_v2',
                'weights_id': WEIGHTS_ID, 'feature_dim': 1280, 'num_classes': 10,
                'policy': 'P1', 'normalization': {'mean': MEAN, 'std': STD}, 'class_mapping': mapping,
                'preprocessing_sha256': sha256(root / 'src/animallens/preprocessing.py'),
                'manifest_sha256': sha256(manifest_path), 'mapping_sha256': sha256(mapping_path),
                'best_epoch': best_epoch, 'selection_metric': 'minimum_validation_cross_entropy',
                'train_samples': len(y), 'validation_samples': len(vy), 'seed': seed,
                'source_weights_url': 'https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth'}
    torch.save({'metadata': metadata, 'extractor_state': {k: v.cpu() for k, v in extractor.state_dict().items()},
                'head_state': best_state}, output / 'bundle.pt')
    write_json(output / 'bundle_metadata.json', metadata)
    pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
    prediction_rows = []
    for row, values, guess in zip(selected['validation'], probabilities, predicted):
        prediction_rows.append({'path': row['path'], 'true_label': row['label'], 'predicted_label': labels[guess],
                                **{f'score_{label}': float(value) for label, value in zip(labels, values)}})
    pd.DataFrame(prediction_rows).to_csv(output / 'predictions.csv', index=False)
    pd.DataFrame(confusion_matrix(truth, predicted, labels=range(10)), index=labels, columns=labels).to_csv(output / 'confusion_matrix.csv')
    fig = Figure(figsize=(10, 4), layout='constrained')
    axes = fig.subplots(1, 2)
    for ax, key, title in zip(axes, ['loss', 'accuracy'], ['Cross-entropy loss', 'Accuracy (ratio)']):
        for split in ['train', 'validation']:
            ax.plot([v['epoch'] for v in history], [v[f'{split}_{key}'] for v in history], label=split)
        ax.set(xlabel='Epoch', title=title)
        ax.legend()
        ax.axvline(best_epoch, color='gray', linestyle=':')
    fig.savefig(output / 'learning_curves.png', dpi=160)
    runtime = time.perf_counter() - started
    result = RunResult(output.name, 'validation', len(vy), {**config, 'best_epoch': best_epoch,
                       'manifest_sha256': metadata['manifest_sha256'], 'subset': True},
                       float(accuracy_score(truth, predicted)), float(p), float(r), float(f1), runtime * 1000)
    write_json(output / 'result.json', asdict(result))
    write_json(output / 'timing.json', {'started_at_utc': started_at, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
               'feature_extraction_seconds': extraction_seconds, 'head_training_seconds': training_seconds,
               'total_machine_runtime_seconds': runtime, 'test_images_decoded': 0})
    sources = ['src/animallens/cnn.py', 'src/animallens/inference.py', 'src/animallens/preprocessing.py',
               'scripts/train_cnn.py', 'configs/experiments.toml']
    write_json(output / 'provenance.json', {'source_sha256': {p: sha256(root / p) for p in sources},
               'bundle_sha256': sha256(output / 'bundle.pt'), 'preprocessing_source': 'PR #4 c56d699a0dd514be502a3b3e6160ec880d321e2d',
               'environment': env, 'limitations': 'Balanced pilot subset only; no test evaluation, no T0/T2/T3 comparison, no peer oral acceptance.'})
    return asdict(result)
