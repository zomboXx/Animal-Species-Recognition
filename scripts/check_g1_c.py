"""Verification checks for task G1-C (UI, adapter, error paths, RunResult, ablation plan)."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image, UnidentifiedImageError
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as app_module  # noqa: E402
from animallens.contracts import Prediction, RunResult, Score  # noqa: E402


def _make_png_bytes(mode: str = 'RGBA', size: tuple[int, int] = (16, 12)) -> bytes:
    buf = BytesIO()
    Image.new(mode, size, (120, 80, 40, 255) if mode == 'RGBA' else (120, 80, 40)).save(buf, format='PNG')
    return buf.getvalue()


def main() -> None:
    started = time.perf_counter()
    checks: dict[str, bool] = {}

    # 1. Class mapping covers all 10 Animals-10 classes cleanly.
    mapping = app_module.load_class_mapping()
    checks['mapping_has_10_classes'] = len(mapping) == 10 and app_module.format_class_label('cat', mapping) == 'Mèo (cat)'

    # 2. Input image validation handles valid RGBA PNG, 0-byte file, and corrupted bytes.
    rgb, meta = app_module.load_uploaded_image(SimpleNamespace(name='sample.png', getvalue=lambda: _make_png_bytes('RGBA')))
    checks['valid_rgba_converted_to_rgb'] = rgb.mode == 'RGB' and rgb.size == (16, 12) and meta['format'] == 'PNG'

    try:
        app_module.load_uploaded_image(SimpleNamespace(name='empty.png', getvalue=lambda: b''))
        checks['empty_bytes_rejected'] = False
    except ValueError:
        checks['empty_bytes_rejected'] = True

    try:
        app_module.load_uploaded_image(SimpleNamespace(name='bad.jpg', getvalue=lambda: b'not-a-valid-image'))
        checks['corrupt_bytes_rejected'] = False
    except (OSError, ValueError, UnidentifiedImageError):
        checks['corrupt_bytes_rejected'] = True

    # 3. Prediction contract validation rejects malformed backend objects.
    try:
        app_module.validate_prediction({'label': 'cat'})
        checks['invalid_prediction_rejected'] = False
    except ValueError:
        checks['invalid_prediction_rejected'] = True

    # 4. Planned ablation protocol T0-T3 matches configs/experiments.toml dimensions.
    planned = app_module.load_planned_configs()
    protocol_md = app_module.format_planned_protocol_markdown(planned)
    checks['planned_ablation_dimensions_documented'] = all(
        token in protocol_md for token in ('`T0`', '`T1`', '`T2`', '`T3`', '`1280`', '`1440`', '`1600`')
    )

    # 5. Live AppTest on app.py: unavailable, empty upload, fixture, missing/unimplemented bundle path.
    st_app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=30)
    checks['ui_starts_unavailable'] = not st_app.exception and any('Chưa có model' in m.value for m in st_app.info)
    checks['ui_shows_planned_ablation_markdown'] = any('`T1`' in m.value and '`T3`' in m.value for m in st_app.markdown)

    st_app.button[0].click().run()
    checks['ui_empty_upload_warning'] = not st_app.exception and any('chọn ảnh' in w.value for w in st_app.warning)

    st_app.text_input[0].set_value('artifacts/models/nonexistent_bundle').run()
    checks['ui_missing_bundle_error_handled'] = not st_app.exception and any('Không tìm thấy' in e.value for e in st_app.error)

    st_app.text_input[0].set_value('configs/baseline.toml').run()
    checks['ui_unimplemented_load_predictor_handled'] = not st_app.exception and any('chưa được triển khai' in e.value for e in st_app.error)

    st_app.checkbox[0].check().run()
    st_app.button[1].click().run()
    checks['ui_fixture_shows_vi_label_and_metrics'] = (
        not st_app.exception
        and any('không phải kết quả' in w.value for w in st_app.warning)
        and any(m.value == 'Mèo (cat)' for m in st_app.metric)
        and len(st_app.dataframe) == 1
    )

    # 6. AppTest for real-shaped backend Prediction + stages + RunResult compare tab in isolated temp dir.
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_runs = Path(tmpdir)
        t1_dir = tmp_runs / 'T1'
        t1_dir.mkdir(parents=True)
        measured = RunResult(
            run_id='T1',
            split='validation',
            n_samples=3941,
            config={'policy': 'P1', 'lbp_radii': []},
            accuracy=0.8123,
            macro_precision=0.8011,
            macro_recall=0.7995,
            macro_f1=0.8002,
            elapsed_ms=4200.0,
            evidence_kind='measured',
        )
        (t1_dir / 'result.json').write_text(json.dumps(measured.__dict__), encoding='utf-8')

        probe_script = f"""
import numpy as np
from PIL import Image
from pathlib import Path
import app as app_module
from animallens.contracts import Prediction, Score

mapping = app_module.load_class_mapping()
pred = Prediction(
    status='ok',
    label='dog',
    top_k=(Score('dog', 0.85), Score('cat', 0.15)),
    score_type='softmax',
    elapsed_ms=12.4,
    stages={{
        'original_rgb': Image.new('RGB', (16, 16), (10, 20, 30)),
        'view_rgb': Image.new('RGB', (224, 224), (40, 50, 60)),
        'lbp_r1': np.zeros((16, 16), dtype=np.float32),
    }},
    model_role='mock_real_shape_test',
)
app_module.show_prediction(pred, mapping)
app_module.render_compare_tab(runs_dir=Path({str(tmp_runs)!r}), config_path=app_module.EXPERIMENTS_CONFIG_PATH)
"""
        probe_app = AppTest.from_string(probe_script).run(timeout=30)
        checks['ui_renders_real_shape_prediction_and_compare'] = (
            not probe_app.exception
            and any('Chó (dog)' in s.value for s in probe_app.success)
            and any('12.4 ms' in m.value for m in probe_app.metric)
            and len(probe_app.dataframe) == 2
        )

        # Fixture RunResult must be rejected by compare tab.
        bad_dir = tmp_runs / 'FIX'
        bad_dir.mkdir(parents=True)
        (bad_dir / 'result.json').write_text(
            json.dumps({**measured.__dict__, 'run_id': 'FIX', 'evidence_kind': 'fixture'}),
            encoding='utf-8',
        )
        bad_probe = f"""
from pathlib import Path
import app as app_module
app_module.render_compare_tab(runs_dir=Path({str(tmp_runs)!r}), config_path=app_module.EXPERIMENTS_CONFIG_PATH)
"""
        bad_app = AppTest.from_string(bad_probe).run(timeout=30)
        checks['compare_tab_rejects_fixture_runresult'] = (
            not bad_app.exception and any('fixture cannot appear' in e.value for e in bad_app.error)
        )

    assert all(checks.values()), checks
    evidence_path = ROOT / 'artifacts/evidence/g1_c_ui_checks.json'
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'task': 'G1-C',
        'owner': 'Lê Cao Việt Tín (C)',
        'passed': True,
        'checks': checks,
        'machine_runtime_seconds': time.perf_counter() - started,
        'validation_method': 'Python unit checks + Streamlit AppTest using synthetic/fixture data; no trained CNN or live browser check.',
        'limitations': 'No real trained CNN bundle (waiting for Phát #2) or live browser screenshot yet.',
    }
    evidence_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'passed': True, 'checks': len(checks), 'evidence': evidence_path.relative_to(ROOT).as_posix()}))


if __name__ == '__main__':
    main()
