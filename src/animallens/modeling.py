"""Model construction, trusted local bundles and shared inference."""
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import Config
from .features import extract_features


def build_classifier(config: Config):
    return Pipeline([
        ('scale', StandardScaler()),
        ('svm', LinearSVC(C=config.svm_c, random_state=config.seed, dual='auto', max_iter=5000)),
    ])


def package_versions():
    return {name: version(name) for name in ['numpy', 'Pillow', 'opencv-python-headless', 'scikit-image', 'scikit-learn', 'streamlit', 'joblib']}


def save_bundle(path, model, config, class_mapping, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'format_version': 1, 'model': model, 'config': config.to_dict(), 'class_mapping': class_mapping,
                 'metadata': {**metadata, 'versions': package_versions()}}, path)


def load_bundle(path):
    # Only load project-produced trusted bundles; joblib is not an untrusted upload format.
    bundle = joblib.load(path)
    if bundle.get('format_version') != 1:
        raise ValueError('Unsupported model bundle')
    Config(**bundle['config'])
    return bundle


def predict_image(source, bundle, visualize=False):
    started = time.perf_counter()
    vector, stages = extract_features(source, Config(**bundle['config']), visualize=visualize)
    model = bundle['model']
    label = str(model.predict(vector.reshape(1, -1))[0])
    scores = np.asarray(model.decision_function(vector.reshape(1, -1))).ravel()
    classes = model.classes_
    if len(classes) == 2 and len(scores) == 1:
        scores = np.array([-scores[0], scores[0]])
    return {'label': label, 'decision_scores': dict(zip(map(str, classes), map(float, scores))),
            'feature_dimensions': len(vector), 'wall_ms': (time.perf_counter()-started)*1000,
            'includes_visualization': visualize, 'stages': stages}
