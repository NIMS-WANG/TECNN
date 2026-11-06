import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares

from train_legnn import domain_mask, features
from transport_transfer import interpolators, predict_leg


@dataclass(frozen=True)
class Geometry:
    Hp_m: float
    Hn_m: float
    Ap_m2: float
    An_m2: float
    n_pairs: int = 2

    def __post_init__(self):
        if not isinstance(self.n_pairs, (int, np.integer)) or self.n_pairs < 1:
            raise ValueError('n_pairs must be a positive integer')
        for value in [self.Hp_m, self.Hn_m, self.Ap_m2, self.An_m2]:
            if not np.isfinite(value).all() or (np.asarray(value) <= 0).any():
                raise ValueError('Leg dimensions must be finite and positive')


class LegModel:
    def __init__(self, model):
        self.bundle = joblib.load(model) if isinstance(model, (str, Path)) else model
        if not isinstance(self.bundle, dict) or not ('model' in self.bundle or self.bundle.get('kind') == 'transport_transfer'):
            raise ValueError('Expected a direct or transport-transfer LegNet bundle')
        if list(self.bundle.get('target_columns', ['qc_Wpm2', 'V_V'])) != ['qc_Wpm2', 'V_V']:
            raise ValueError('LegNet output order must be qc_Wpm2, V_V')
        self.material = self.bundle.get('material_id', self.bundle.get('leg_id', ''))
        self.polarity = self.bundle.get('leg_type', self.material[:1])
        self.ranges = self.bundle.get('training_ranges', {})
        for key in ['H_m', 'Th_K', 'Tc_K', 'dT_K', 'u_Apm', 'J_Apm2']:
            value = self.ranges.get(key)
            if value is None or len(value) != 2 or not np.isfinite(value).all() or value[0] > value[1]:
                raise ValueError(f'Missing or invalid model range: {key}')
        self.properties = tuple(interpolators(self.bundle[k]) for k in ['source_properties', 'target_properties']) if self.bundle.get('kind') == 'transport_transfer' else None

    def frame(self, h, th, tc, u):
        h, th, tc, u = np.broadcast_arrays(*[np.asarray(v, float) for v in [h, th, tc, u]])
        data = features(pd.DataFrame(dict(H_m=h.ravel(), Th_K=th.ravel(), dT_K=(th - tc).ravel(), u_Apm=u.ravel())))
        return data, h.shape

    def mask(self, data):
        ok = domain_mask(self.bundle, data)
        if self.properties:
            lo = max(p[0].x[0] for p in self.properties)
            hi = min(p[0].x[-1] for p in self.properties)
            ok &= (data[['Th_K', 'Tc_K']].min(axis=1) >= lo) & (data[['Th_K', 'Tc_K']].max(axis=1) <= hi)
        return np.asarray(ok, bool)

    def predict(self, h, th, tc, u, strict=True):
        data, shape = self.frame(h, th, tc, u)
        if strict and not self.mask(data).all():
            raise ValueError('Leg prediction is outside its recorded input domain')
        y = predict_leg(self.bundle, data, self.properties)
        return y[:, 0].reshape(shape), y[:, 1].reshape(shape)


class TECModule:
    def __init__(self, p_leg, n_leg, rho_p=0.0, rho_n=0.0, rth=0.0):
        self.p = p_leg if isinstance(p_leg, LegModel) else LegModel(p_leg)
        self.n = n_leg if isinstance(n_leg, LegModel) else LegModel(n_leg)
        if self.p.polarity != 'p' or self.n.polarity != 'n':
            raise ValueError('Expected a p-type leg followed by an n-type leg')
        if not np.isfinite([rho_p, rho_n, rth]).all() or min(rho_p, rho_n, rth) < 0:
            raise ValueError('Area-specific contact parameters must be finite and nonnegative')
        self.rho_p, self.rho_n, self.rth = rho_p, rho_n, rth

    def current_bounds(self, geometry):
        low, high = 0.0, np.inf
        for leg, h, area in [(self.p, geometry.Hp_m, geometry.Ap_m2), (self.n, geometry.Hn_m, geometry.An_m2)]:
            for key, factor in [('u_Apm', area / h), ('J_Apm2', area)]:
                a, b = leg.ranges[key]
                low, high = np.maximum(low, a * factor), np.minimum(high, b * factor)
        return low, np.nextafter(high, -np.inf)

    def _at_legs(self, current, th, tc, geometry, enforce_domain=True):
        g = geometry
        values = np.broadcast_arrays(*[np.asarray(v, float) for v in [current, th, tc, g.Hp_m, g.Hn_m, g.Ap_m2, g.An_m2]])
        i, th, tc, hp, hn, ap, an = values
        fp, shape = self.p.frame(hp, th, tc, i * hp / ap)
        fn, _ = self.n.frame(hn, th, tc, i * hn / an)
        inside = self.p.mask(fp) & self.n.mask(fn)
        use = inside if enforce_domain else np.ones(len(fp), bool)
        qp, qn, vp, vn = [np.full(len(fp), np.nan) for _ in range(4)]
        if use.any():
            yp = predict_leg(self.p.bundle, fp.loc[use], self.p.properties)
            yn = predict_leg(self.n.bundle, fn.loc[use], self.n.properties)
            qp[use], vp[use], qn[use], vn[use] = yp[:, 0], yp[:, 1], yn[:, 0], yn[:, 1]
        resistance = 2 * (self.rho_p / ap.ravel() + self.rho_n / an.ravel())
        qc = g.n_pairs * (ap.ravel() * qp + an.ravel() * qn - 0.5 * i.ravel()**2 * resistance)
        voltage = g.n_pairs * (vp + vn + i.ravel() * resistance)
        power = i.ravel() * voltage
        cop = np.full(len(fp), np.nan)
        np.divide(qc, power, out=cop, where=(power > 1e-12) & (qc > 0))
        valid = inside & np.isfinite(np.column_stack([qc, voltage, power])).all(axis=1)
        result = dict(I_A=i.ravel(), Qc_W=qc, Qh_W=qc + power, V_V=voltage, Pin_W=power, COP=cop, valid=valid)
        return {key: value.reshape(shape) for key, value in result.items()}

    def predict(self, current, th, tc, geometry):
        if self.rth == 0:
            return self._at_legs(current, th, tc, geometry)
        values = np.broadcast_arrays(*[np.asarray(v, float) for v in [current, th, tc, geometry.Hp_m, geometry.Hn_m, geometry.Ap_m2, geometry.An_m2]])
        shape = values[0].shape
        records = []
        lower = np.array([max(l.ranges[k][0] for l in [self.p, self.n]) for k in ['Th_K', 'Tc_K']])
        upper = np.array([min(l.ranges[k][1] for l in [self.p, self.n]) for k in ['Th_K', 'Tc_K']])
        if np.any(lower >= upper):
            raise ValueError('Thermal-contact prediction requires a nonzero common temperature interval')
        for i, hot, cold, hp, hn, ap, an in zip(*[v.ravel() for v in values]):
            g = Geometry(hp, hn, ap, an, geometry.n_pairs)
            rside = self.rth / (g.n_pairs * (ap + an))
            def residual(t):
                q = self._at_legs(i, t[0], t[1], g, enforce_domain=False)
                return np.array([t[0] - hot - float(q['Qh_W']) * rside, t[1] - cold + float(q['Qc_W']) * rside])
            solution = least_squares(residual, np.clip([hot, cold], lower, upper), bounds=(lower, upper),
                max_nfev=150, xtol=1e-10, ftol=1e-10, gtol=1e-10)
            q = self._at_legs(i, *solution.x, g)
            q['valid'] = np.asarray(bool(q['valid']) and solution.success and np.max(abs(residual(solution.x))) < 1e-5)
            q['Th_leg_K'], q['Tc_leg_K'] = solution.x
            records.append(q)
        return {key: np.asarray([row[key] for row in records]).reshape(shape) for key in records[0]}

    def solve_temperature(self, current, th, load, geometry, bounds=None):
        if not np.isfinite([current, th, load]).all() or load < 0:
            raise ValueError('Finite current/temperature and nonnegative load are required')
        if self.rth > 0:
            if bounds is None:
                raise ValueError('External temperature bounds are required with thermal contacts')
            low, high = bounds
        else:
            low = max(l.ranges['Tc_K'][0] for l in [self.p, self.n])
            high = min(l.ranges['Tc_K'][1] for l in [self.p, self.n])
            low = max(low, *(th - l.ranges['dT_K'][1] for l in [self.p, self.n]))
            high = min(high, *(th - l.ranges['dT_K'][0] for l in [self.p, self.n]))
            if bounds is not None:
                low, high = max(low, bounds[0]), min(high, bounds[1])
        if not np.isfinite([low, high]).all() or low <= 0:
            raise ValueError('Temperature bounds must be finite and positive')
        if low >= high:
            raise ValueError('No common temperature interval')
        def residual(tc):
            q = self.predict(current, th, tc, geometry)
            return float(q['Qc_W']) - load if bool(q['valid']) else np.nan
        grid = np.linspace(low, high, 65)
        values = np.array([residual(t) for t in grid])
        roots = [float(t) for t, value in zip(grid, values) if np.isfinite(value) and abs(value) < 1e-10]
        for a, b, fa, fb in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
            if np.isfinite([fa, fb]).all() and fa * fb < 0:
                roots.append(float(brentq(residual, a, b, xtol=1e-8)))
        if not roots:
            raise ValueError('No heat-balance root found within the model domain')
        return min(roots)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('p_model', type=Path)
    parser.add_argument('n_model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--height-mm', type=float, default=2.0)
    parser.add_argument('--p-area-mm2', type=float, default=4.0)
    parser.add_argument('--n-area-mm2', type=float, default=4.0)
    parser.add_argument('--pairs', type=int, default=2)
    parser.add_argument('--th', type=float, default=320.0)
    parser.add_argument('--tc', type=float, default=300.0)
    parser.add_argument('--rho-p', type=float, default=0.0)
    parser.add_argument('--rho-n', type=float, default=0.0)
    parser.add_argument('--rth', type=float, default=0.0)
    parser.add_argument('--points', type=int, default=101)
    args = parser.parse_args()
    if args.points < 2:
        raise ValueError('At least two current points are required')
    g = Geometry(args.height_mm * 1e-3, args.height_mm * 1e-3, args.p_area_mm2 * 1e-6, args.n_area_mm2 * 1e-6, args.pairs)
    module = TECModule(args.p_model, args.n_model, args.rho_p, args.rho_n, args.rth)
    low, high = module.current_bounds(g)
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError('No finite common current interval')
    result = module.predict(np.linspace(low, high, args.points), args.th, args.tc, g)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({k: np.asarray(v).ravel() for k, v in result.items()}).to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
