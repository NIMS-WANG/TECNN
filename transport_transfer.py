import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator

from train_legnn import FEATURES, RANGES, TARGETS, domain_mask, fit_regressor, load_data, metrics, model_bundle, predict_regressor, space_filling_order, split_conditions, train_direct

RESIDUAL_FEATURES = FEATURES + ['source_qc_pred', 'source_V_pred', 'delta_S_VpK',
    'delta_rho_Ohm_m', 'delta_kappa_WpmK', 'delta_ln_sigma', 'delta_ln_kappa',
    'phi_peltier_Wpm2', 'phi_joule_Wpm2', 'phi_fourier_Wpm2', 'phi_ohmic_V',
    'phi_seebeck_V', 'delta_qc_basic_Wpm2', 'delta_V_basic_V', 'basic_qc_prior', 'basic_V_prior']


def load_properties(path, polarity):
    d = pd.read_csv(path)[['T_K', 'S_VpK', 'sigma_Spm', 'kappa_WpmK']].astype(float).sort_values('T_K')
    if len(d) < 2 or not np.isfinite(d.to_numpy()).all() or d.T_K.duplicated().any():
        raise ValueError('Property tables need finite values at distinct temperatures')
    if (d[['T_K', 'sigma_Spm', 'kappa_WpmK']] <= 0).any().any() or polarity not in ('p', 'n'):
        raise ValueError('Positive temperatures/conductivities and p/n polarity are required')
    d['S_VpK'] *= 1 if polarity == 'p' else -1
    return d.to_numpy()


def interpolators(table):
    a = np.asarray(table, float)
    if a.ndim != 2 or a.shape[1] != 4 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError('Invalid transport table')
    if (np.diff(a[:, 0]) <= 0).any() or (a[:, [0, 2, 3]] <= 0).any():
        raise ValueError('Invalid transport temperatures or conductivities')
    return tuple(PchipInterpolator(a[:, 0], a[:, j], extrapolate=False) for j in [1, 2, 3])


def interval_values(properties, tc, th):
    s, sigma, k = properties
    lo, hi = s.x[0], s.x[-1]
    if not lo <= min(tc, th) <= max(tc, th) <= hi:
        raise ValueError('The complete boundary-temperature interval must lie inside the property data')
    dt = th - tc
    if abs(dt) <= 1e-8:
        return float(s(tc)), float(s(tc)), float(1 / sigma(tc)), float(k(tc)), float(s(tc) * dt), float(k(tc) * dt)
    si, ki = float(s.integrate(tc, th)), float(k.integrate(tc, th))
    a, b = min(tc, th), max(tc, th)
    points = sigma.x[(sigma.x > a) & (sigma.x < b)]
    integral = quad(lambda t: float(1 / sigma(t)), a, b, points=points,
        epsabs=1e-15, epsrel=1e-8, limit=max(100, 2 * len(points) + 20), full_output=1)
    if len(integral) != 3 or not np.isfinite(integral[:2]).all() or integral[0] <= 0:
        raise ValueError('Resistivity integration did not converge')
    rho = integral[0] / (b - a)
    return float(s(tc)), si / dt, rho, ki / dt, si, ki


def transport_features(data, source, properties):
    d = data.copy()
    baseline = predict_regressor(source, d)
    d['source_qc_pred'], d['source_V_pred'] = baseline.T
    pairs, inverse = np.unique(d[['Tc_K', 'Th_K']].to_numpy(), axis=0, return_inverse=True)
    values = [np.asarray([interval_values(p, tc, th) for tc, th in pairs])[inverse] for p in properties]
    a, b = values
    ds, dr, dk = b[:, 0] - a[:, 0], b[:, 2] - a[:, 2], b[:, 3] - a[:, 3]
    j, h = d.J_Apm2.to_numpy(), d.H_m.to_numpy()
    d['delta_S_VpK'] = b[:, 1] - a[:, 1]
    d['delta_rho_Ohm_m'], d['delta_kappa_WpmK'] = dr, dk
    d['delta_ln_sigma'], d['delta_ln_kappa'] = np.log(a[:, 2] / b[:, 2]), np.log(b[:, 3] / a[:, 3])
    d['phi_peltier_Wpm2'] = d.Tc_K.to_numpy() * j * ds
    d['phi_joule_Wpm2'] = -0.5 * j**2 * h * dr
    d['phi_fourier_Wpm2'] = -(b[:, 5] - a[:, 5]) / h
    d['phi_ohmic_V'], d['phi_seebeck_V'] = j * h * dr, b[:, 4] - a[:, 4]
    d['delta_qc_basic_Wpm2'] = d.phi_peltier_Wpm2 + d.phi_joule_Wpm2 + d.phi_fourier_Wpm2
    d['delta_V_basic_V'] = d.phi_ohmic_V + d.phi_seebeck_V
    d['basic_qc_prior'] = baseline[:, 0] + d.delta_qc_basic_Wpm2
    d['basic_V_prior'] = baseline[:, 1] + d.delta_V_basic_V
    return d, d[['basic_qc_prior', 'basic_V_prior']].to_numpy()


def predict_leg(bundle, data, properties=None):
    if bundle.get('kind', 'direct') == 'direct':
        return predict_regressor(bundle, data)
    if bundle.get('kind') != 'transport_transfer':
        raise ValueError('Unsupported model format')
    properties = properties or tuple(interpolators(bundle[k]) for k in ['source_properties', 'target_properties'])
    augmented, prior = transport_features(data, bundle['source'], properties)
    return prior + predict_regressor(bundle['residual'], augmented)


def transfer_train(data, source, source_table, target_table, material, fraction=0.4, seed=20260829, max_iter=5000):
    if source.get('kind', 'direct') != 'direct' or 'model' not in source:
        raise ValueError('The frozen source must be a direct LegNet bundle')
    if not 0 < fraction <= 1:
        raise ValueError('The target-data fraction must be in (0, 1]')
    source = {key: source[key] for key in ['model', 'x_scaler', 'y_scaler', 'feature_columns',
        'training_ranges', 'material_id', 'leg_type'] if key in source}
    properties = (interpolators(source_table), interpolators(target_table))
    lo, hi = max(t[0, 0] for t in [source_table, target_table]), min(t[-1, 0] for t in [source_table, target_table])
    mask = domain_mask(source, data) & (data[['Tc_K', 'Th_K']].min(axis=1) >= lo) & (data[['Tc_K', 'Th_K']].max(axis=1) <= hi)
    d = data.loc[mask].copy().reset_index(drop=True)
    pool, test = split_conditions(d, seed)
    pool_groups = pool.groupby('group')[['H_m', 'Th_K', 'dT_K']].first()
    budget_order = space_filling_order(pool_groups, seed + 2000)
    selected = pool_groups.index[budget_order[:max(1, round(fraction * len(pool_groups)))]]
    train = pool[pool.group.isin(selected)]
    augmented, prior = transport_features(train, source, properties)
    residual = fit_regressor(augmented, train[TARGETS].to_numpy() - prior, RESIDUAL_FEATURES, seed + 33, max_iter)
    bundle = model_bundle(residual, d, material)
    for key in ['model', 'x_scaler', 'y_scaler', 'feature_columns']:
        bundle.pop(key)
    bundle.update(kind='transport_transfer', source=source, residual=residual,
        source_properties=source_table, target_properties=target_table,
        target_fraction_groups=len(selected) / len(pool_groups), target_fraction_rows=len(train) / len(pool),
        train_groups=selected.to_list(), test_groups=test.group.unique().tolist())
    reference = train_direct(d, material, seed, max_iter)
    report = dict(retained_rows=len(d), target_pool_rows=len(pool), target_fit_rows=len(train),
        target_fraction_groups=bundle['target_fraction_groups'], target_fraction_rows=bundle['target_fraction_rows'],
        transfer=metrics(test[TARGETS], predict_leg(bundle, test, properties)),
        direct_full_pool=reference['metrics_test'])
    return bundle, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('target_data', type=Path)
    parser.add_argument('source_properties', type=Path)
    parser.add_argument('target_properties', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--material', required=True)
    parser.add_argument('--fraction', type=float, default=0.4)
    parser.add_argument('--seed', type=int, default=20260829)
    parser.add_argument('--max-iter', type=int, default=5000)
    args = parser.parse_args()
    source = joblib.load(args.source)
    if not args.material.startswith(('p-', 'n-')) or source.get('leg_type') not in ('p', 'n'):
        raise ValueError('Source and target material polarities must be declared as p or n')
    a = load_properties(args.source_properties, source['leg_type'])
    b = load_properties(args.target_properties, args.material[0])
    bundle, report = transfer_train(load_data(args.target_data), source, a, b, args.material,
        args.fraction, args.seed, args.max_iter)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
