import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

FEATURES = ['H_m', 'Th_K', 'dT_K', 'u_Apm', 'J_Apm2', 'invH_1pm', 'gradT_Kpm', 'u2_over_H']
TARGETS = ['qc_Wpm2', 'V_V']
RANGES = ['H_m', 'Th_K', 'Tc_K', 'dT_K', 'u_Apm', 'J_Apm2']


def features(data):
    d = data.copy()
    required = ['H_m', 'Th_K', 'dT_K', 'u_Apm']
    if not set(required).issubset(d):
        raise ValueError(f'Required columns: {required}')
    d[required] = d[required].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(d[required].to_numpy()).all() or (d.H_m <= 0).any():
        raise ValueError('Inputs must be finite and H_m must be positive')
    tc = d.Th_K - d.dT_K
    if 'Tc_K' in d and not np.allclose(d.Tc_K, tc, rtol=0, atol=1e-6):
        raise ValueError('Tc_K must equal Th_K - dT_K')
    d['Tc_K'] = tc
    if (d[['Th_K', 'Tc_K']] <= 0).any().any():
        raise ValueError('Temperatures must be in kelvin')
    d['J_Apm2'] = d.u_Apm / d.H_m
    d['invH_1pm'] = 1 / d.H_m
    d['gradT_Kpm'] = d.dT_K / d.H_m
    d['u2_over_H'] = d.u_Apm**2 / d.H_m
    if not np.isfinite(d[list(dict.fromkeys(FEATURES + RANGES))].to_numpy()).all():
        raise ValueError('Derived inputs must be finite')
    return d


def load_data(path):
    path = Path(path)
    raw = pd.read_excel(path) if path.suffix.lower() == '.xlsx' else pd.read_csv(path)
    d = features(raw)
    if not set(TARGETS).issubset(d):
        raise ValueError(f'Required response columns: {TARGETS}')
    d[TARGETS] = d[TARGETS].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(d[TARGETS].to_numpy()).all():
        raise ValueError('Responses must be finite')
    return d.reset_index(drop=True)


def domain_mask(bundle, data):
    ok = np.ones(len(data), dtype=bool)
    for key in RANGES:
        if key not in bundle.get('training_ranges', {}):
            raise ValueError(f'Missing model range: {key}')
        lo, hi = bundle['training_ranges'][key]
        if not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError(f'Invalid model range: {key}')
        tolerance = 1e-10 * max(1, abs(lo), abs(hi))
        ok &= data[key].between(lo - tolerance, hi + tolerance).to_numpy()
    return ok


def space_filling_order(groups, seed):
    x = groups.to_numpy(float)
    x = (x - x.min(axis=0)) / np.where(np.ptp(x, axis=0) > 0, np.ptp(x, axis=0), 1)
    rng = np.random.default_rng(seed)
    selected = [int(np.argmin(np.linalg.norm(x - 0.5, axis=1) + 1e-12 * rng.random(len(x))))]
    distances = np.linalg.norm(x - x[selected[0]], axis=1)
    while len(selected) < len(x):
        remaining = np.setdiff1d(np.arange(len(x)), selected)
        nxt = int(remaining[np.argmax(distances[remaining] + 1e-12 * rng.random(len(remaining)))])
        selected.append(nxt)
        distances = np.minimum(distances, np.linalg.norm(x - x[nxt], axis=1))
    return np.asarray(selected)


def split_conditions(data, seed=20260829):
    d = data.copy()
    coordinates = d[['H_m', 'Th_K', 'dT_K']].round({'H_m': 12, 'Th_K': 8, 'dT_K': 8})
    d['group'] = coordinates.groupby(['H_m', 'Th_K', 'dT_K'], sort=True).ngroup()
    groups = d.groupby('group')[['H_m', 'Th_K', 'dT_K']].first()
    if len(groups) < 10:
        raise ValueError('At least ten distinct condition groups are required')
    order = space_filling_order(groups, seed)
    count = max(1, round(0.2 * len(order)))
    selected = groups.index[order[np.linspace(0, len(order) - 1, count, dtype=int)]]
    test = d[d.group.isin(selected)].copy()
    pool = d[~d.group.isin(selected)].copy()
    return pool, test


def fit_regressor(data, y=None, columns=FEATURES, seed=42, max_iter=5000):
    if len(data) < 20 or max_iter < 1:
        raise ValueError('At least 20 training rows and a positive max_iter are required')
    x = data[list(columns)].to_numpy(float)
    y = data[TARGETS].to_numpy(float) if y is None else np.asarray(y, float)
    if y.shape != (len(data), 2) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Expected finite inputs and two response columns')
    xs, ys = StandardScaler(), StandardScaler()
    model = MLPRegressor(hidden_layer_sizes=(128, 128, 64), activation='relu', solver='adam',
        alpha=1e-5, learning_rate_init=2e-3, max_iter=max_iter, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=80, tol=1e-8, random_state=seed)
    with threadpool_limits(limits=1):
        model.fit(xs.fit_transform(x), ys.fit_transform(y))
    return dict(model=model, x_scaler=xs, y_scaler=ys, feature_columns=list(columns))


def predict_regressor(bundle, data):
    columns = bundle.get('feature_columns', FEATURES)
    x = data[columns].to_numpy(float)
    if 'x_scaler' in bundle:
        x = bundle['x_scaler'].transform(x)
    with threadpool_limits(limits=1):
        y = np.asarray(bundle['model'].predict(x), float)
    if y.shape != (len(data), 2):
        raise ValueError('Expected one heat-flux and one voltage output per row')
    y = bundle['y_scaler'].inverse_transform(y) if 'y_scaler' in bundle else y
    if not np.isfinite(y).all():
        raise ValueError('Model predictions must be finite')
    return y


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    result = {}
    for j, name in enumerate(TARGETS):
        y, error = actual[:, j], predicted[:, j] - actual[:, j]
        variance, scale = np.sum((y - y.mean())**2), np.sum(abs(y))
        result[name] = dict(MAE=float(np.mean(abs(error))), RMSE=float(np.sqrt(np.mean(error**2))),
            WAPE_pct=float(100 * np.sum(abs(error)) / scale) if scale > 0 else None,
            R2=float(1 - np.sum(error**2) / variance) if len(y) > 1 and variance > 0 else None)
    return result


def model_bundle(regressor, data, material):
    if not material.startswith(('p-', 'n-')):
        raise ValueError('Material identifiers must start with p- or n-')
    return dict(regressor, kind='direct', material_id=material, leg_type=material[0],
        target_columns=TARGETS, training_ranges={k: [float(data[k].min()), float(data[k].max())] for k in RANGES})


def train_direct(data, material, seed=20260829, max_iter=5000):
    pool, test = split_conditions(data, seed)
    regressor = fit_regressor(pool, seed=seed + 11, max_iter=max_iter)
    bundle = model_bundle(regressor, data, material)
    bundle.update(train_groups=pool.group.unique().tolist(), test_groups=test.group.unique().tolist())
    bundle['metrics_test'] = metrics(test[TARGETS], predict_regressor(bundle, test))
    return bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--material', required=True)
    parser.add_argument('--seed', type=int, default=20260829)
    parser.add_argument('--max-iter', type=int, default=5000)
    args = parser.parse_args()
    data = load_data(args.data)
    bundle = train_direct(data, args.material, args.seed, args.max_iter)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)
    print(json.dumps(bundle['metrics_test'], indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
