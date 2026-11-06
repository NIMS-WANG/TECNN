import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from tec_assembly import Geometry, LegModel, TECModule


def rank(table):
    feasible = table.feasible.to_numpy(bool)
    score = np.where(feasible, table.score, table.violation)
    return np.lexsort((np.where(np.isfinite(score), score, np.inf), ~feasible))


class Evaluator:
    def __init__(self, p_models, n_models, config):
        self.config = config
        self.pairs = []
        for p in p_models:
            for n in n_models:
                module = TECModule(p, n)
                low = max(config.height_mm[0] * 1e-3, p.ranges['H_m'][0], n.ranges['H_m'][0])
                high = min(config.height_mm[1] * 1e-3, p.ranges['H_m'][1], n.ranges['H_m'][1])
                temperatures = all(leg.ranges[key][0] <= value <= leg.ranges[key][1]
                    for leg in [p, n] for key, value in [('Th_K', config.th), ('Tc_K', config.tc), ('dT_K', config.th - config.tc)])
                if temperatures and low <= high:
                    self.pairs.append((module, low, high))
        if not self.pairs:
            raise ValueError('No material pair supports the requested temperatures and heights')

    def repair(self, population):
        x = np.asarray(population, float).reshape(-1, 5).copy()
        x[:, 0] = np.clip(np.rint(x[:, 0]), 0, len(self.pairs) - 1)
        x[:, 1:] = np.clip(x[:, 1:], 0, 1)
        return x

    def random(self, count, rng):
        x = rng.random((count, 5))
        ids = np.concatenate([rng.permutation(len(self.pairs)) for _ in range(count // len(self.pairs) + 1)])[:count]
        x[:, 0] = ids
        rng.shuffle(x)
        return x

    def packing_violation(self, wp, wn):
        c = self.config
        usable = np.asarray(c.footprint_mm) - 2 * c.margin_mm
        best = np.full(len(wp), np.inf)
        for columns in range(1, c.pairs + 1):
            rows = int(np.ceil(c.pairs / columns))
            length = columns * (wp + wn + c.gap_mm) + (columns - 1) * c.gap_mm
            width = rows * np.maximum(wp, wn) + (rows - 1) * c.gap_mm
            for a, b in [(length, width), (width, length)]:
                best = np.minimum(best, np.maximum(0, a / usable[0] - 1) + np.maximum(0, b / usable[1] - 1))
        return best + np.maximum(0, c.min_width_mm / wp - 1) + np.maximum(0, c.min_width_mm / wn - 1)

    def evaluate(self, population):
        x = self.repair(population)
        c = self.config
        tables = []
        for k, (module, low_h, high_h) in enumerate(self.pairs):
            ids = np.flatnonzero(x[:, 0] == k)
            if not len(ids):
                continue
            genes = x[ids]
            h = low_h + genes[:, 1] * (high_h - low_h)
            ff = c.fill_factor[0] + genes[:, 2] * np.ptp(c.fill_factor)
            ratio = np.exp(np.log(c.area_ratio[0]) + genes[:, 3] * np.log(c.area_ratio[1] / c.area_ratio[0]))
            an = ff * np.prod(c.footprint_mm) * 1e-6 / (c.pairs * (1 + ratio))
            ap = ratio * an
            geometry = Geometry(h, h, ap, an, c.pairs)
            low, high = module.current_bounds(geometry)
            if c.current_cap is not None:
                high = np.minimum(high, c.current_cap)
            interval_valid = np.isfinite(low) & np.isfinite(high) & (high > low)
            current = np.where(interval_valid, low + genes[:, 4] * (high - low), 0)
            violation = self.packing_violation(np.sqrt(ap) * 1e3, np.sqrt(an) * 1e3)
            output = dict(I_A=current, Qc_W=np.full(len(ids), np.nan), Qh_W=np.full(len(ids), np.nan),
                V_V=np.full(len(ids), np.nan), Pin_W=np.full(len(ids), np.nan), COP=np.full(len(ids), np.nan), valid=np.zeros(len(ids), bool))
            valid_geometry = interval_valid & (violation <= 1e-12)
            if valid_geometry.any():
                g = Geometry(h[valid_geometry], h[valid_geometry], ap[valid_geometry], an[valid_geometry], c.pairs)
                result = module.predict(current[valid_geometry], c.th, c.tc, g)
                for name in output:
                    output[name][valid_geometry] = result[name]
            threshold = c.qload if c.objective == 'min_Pin' else 0
            powered = (output['Pin_W'] > 1e-12) & (output['V_V'] > 0)
            passive = (current == 0) & (output['Pin_W'] == 0)
            entropy = output['Qh_W'] / c.th - output['Qc_W'] / c.tc
            scale = np.maximum(np.maximum(abs(output['Qh_W']) / c.th, abs(output['Qc_W']) / c.tc), 1e-12)
            entropy_valid = entropy >= -1e-8 * scale
            physical = output['valid'] & (powered | passive) & (output['Qc_W'] > 0) & entropy_valid
            deficit = np.where(output['valid'], np.maximum(0, (threshold - output['Qc_W'] - 1e-10) / c.qload), 1.0)
            total_violation = violation + deficit + (~physical).astype(float)
            total_violation[~np.isfinite(total_violation)] = 1e6
            table = pd.DataFrame(dict(candidate=ids, pair_index=k, p_material=module.p.material, n_material=module.n.material,
                H_m=h, Ap_m2=ap, An_m2=an, n_pairs=c.pairs, fill_factor=ff, area_ratio=ratio,
                I_low_A=low, I_high_A=high, feasible=physical & (total_violation <= 1e-12), violation=total_violation, **output))
            table['score'] = table.Pin_W if c.objective == 'min_Pin' else -table.Qc_W
            for j in range(5):
                table[f'gene_{j}'] = genes[:, j]
            tables.append(table)
        return pd.concat(tables).sort_values('candidate').reset_index(drop=True)


def run_ga(evaluator, seed):
    c, rng = evaluator.config, np.random.default_rng(seed)
    population = evaluator.random(c.population, rng)
    records, history = [], []
    champion = None
    for generation in range(c.generations + 1):
        table = evaluator.evaluate(population)
        table['generation'], table['seed'] = generation, seed
        records.append(table)
        order = rank(table)
        best = table.iloc[order[0]]
        if best.feasible and (champion is None or best.score < champion.score):
            champion = best.copy()
        history.append(dict(seed=seed, generation=generation, feasible_fraction=float(table.feasible.mean()),
            best_Pin_W=None if champion is None else float(champion.Pin_W),
            best_Qc_W=None if champion is None else float(champion.Qc_W)))
        if generation == c.generations:
            break
        ranks = np.empty(len(order), int)
        ranks[order] = np.arange(len(order))
        elite = list(order[:4])
        for _, group in table.groupby('pair_index'):
            i = int(group.index[rank(group)[0]])
            if i not in elite:
                elite.append(i)
        immigrants = max(1, c.population // 10)
        new = [population[i].copy() for i in elite]
        while len(new) < c.population - immigrants:
            parents = []
            for _ in range(2):
                choices = rng.integers(c.population, size=3)
                parents.append(population[choices[np.argmin(ranks[choices])]])
            a, b = parents
            weights = rng.uniform(-0.2, 1.2, 5)
            child = weights * a + (1 - weights) * b
            child[0] = a[0] if rng.random() < 0.5 else b[0]
            child[1:] += (rng.random(4) < 0.25) * rng.normal(0, 0.1, 4)
            if rng.random() < 0.25:
                child[0] = rng.integers(len(evaluator.pairs))
            new.append(child)
        new.extend(evaluator.random(immigrants, rng))
        population = evaluator.repair(new)
    return pd.concat(records, ignore_index=True), pd.DataFrame(history)


def candidate_geometries(table, count=2):
    return table.iloc[rank(table)].drop_duplicates(['H_m', 'fill_factor', 'area_ratio']).head(count)


def refine_current(evaluator, row):
    c = evaluator.config
    genes = row[[f'gene_{j}' for j in range(5)]].to_numpy(float)
    grid = np.linspace(0, 1, 257 if c.objective == 'max_Qc' else 129)
    population = np.tile(genes, (len(grid), 1))
    population[:, 4] = grid
    curve = evaluator.evaluate(population)
    candidates = [curve, evaluator.evaluate(genes)]
    if c.objective == 'min_Pin':
        def residual(value):
            x = genes.copy(); x[4] = value
            return float(evaluator.evaluate(x).iloc[0].Qc_W) - c.qload
        values = curve.Qc_W.to_numpy() - c.qload
        for a, b, fa, fb in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
            if np.isfinite([fa, fb]).all() and fa * fb < 0:
                root = genes.copy(); root[4] = brentq(residual, a, b, xtol=1e-12)
                candidates.append(evaluator.evaluate(root))
    valid = curve[curve.feasible]
    if not valid.empty:
        j = int(valid.index[rank(valid)[0]])
        if 0 < j < len(grid) - 1:
            def objective(value):
                x = genes.copy(); x[4] = value
                result = evaluator.evaluate(x).iloc[0]
                return float(result.score) if result.feasible else 1e20
            result = minimize_scalar(objective, bounds=(grid[j - 1], grid[j + 1]), method='bounded')
            refined = genes.copy(); refined[4] = result.x
            candidates.append(evaluator.evaluate(refined))
    result = pd.concat(candidates, ignore_index=True)
    return result.iloc[rank(result)[0]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--p-models', nargs='+', type=Path, required=True)
    parser.add_argument('--n-models', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--objective', choices=['min_Pin', 'max_Qc'], default='min_Pin')
    parser.add_argument('--th', type=float, default=320.0)
    parser.add_argument('--tc', type=float, default=300.0)
    parser.add_argument('--qload', type=float, default=1.0)
    parser.add_argument('--height-mm', nargs=2, type=float, default=[1.0, 6.0])
    parser.add_argument('--footprint-mm', nargs=2, type=float, default=[10.0, 10.0])
    parser.add_argument('--fill-factor', nargs=2, type=float, default=[0.05, 0.70])
    parser.add_argument('--area-ratio', nargs=2, type=float, default=[0.5, 2.0])
    parser.add_argument('--pairs', type=int, default=2)
    parser.add_argument('--gap-mm', type=float, default=0.15)
    parser.add_argument('--margin-mm', type=float, default=0.20)
    parser.add_argument('--min-width-mm', type=float, default=0.20)
    parser.add_argument('--current-cap', type=float)
    parser.add_argument('--population', type=int, default=128)
    parser.add_argument('--generations', type=int, default=60)
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 23, 47])
    c = parser.parse_args()
    numeric = [c.th, c.tc, c.qload, *c.height_mm, *c.footprint_mm, *c.fill_factor, *c.area_ratio,
        c.gap_mm, c.margin_mm, c.min_width_mm]
    if not np.isfinite(numeric).all() or min(c.th, c.tc, c.qload, *c.height_mm, *c.area_ratio, c.min_width_mm) <= 0:
        raise ValueError('Finite positive task and dimension bounds are required')
    if c.height_mm[0] > c.height_mm[1] or c.area_ratio[0] > c.area_ratio[1] or not 0 < c.fill_factor[0] <= c.fill_factor[1] <= 1:
        raise ValueError('Invalid design bounds')
    if min(c.gap_mm, c.margin_mm) < 0 or min(c.footprint_mm) <= 2 * c.margin_mm or c.pairs < 1 or c.generations < 0:
        raise ValueError('Invalid layout or GA settings')
    if c.current_cap is not None and (not np.isfinite(c.current_cap) or c.current_cap <= 0):
        raise ValueError('The current cap must be positive')
    evaluator = Evaluator([LegModel(p) for p in c.p_models], [LegModel(n) for n in c.n_models], c)
    if c.population < 12 or c.population - max(1, c.population // 10) < len(evaluator.pairs) + 4:
        raise ValueError('Population is too small to preserve material pairs')
    traces, histories = zip(*(run_ga(evaluator, seed) for seed in c.seeds))
    trace = pd.concat(traces, ignore_index=True)
    finalists = []
    for _, group in trace.groupby('pair_index'):
        for _, row in candidate_geometries(group).iterrows():
            finalists.append(refine_current(evaluator, row))
    selected = pd.DataFrame(finalists).reset_index(drop=True)
    best = selected.iloc[rank(selected)[0]]
    if not best.feasible:
        raise ValueError('No feasible design found within the requested search bounds')
    genes = best[[f'gene_{j}' for j in range(5)]].to_numpy(float)
    population = np.tile(genes, (401, 1)); population[:, 4] = np.linspace(0, 1, len(population))
    curve = evaluator.evaluate(population)
    curve = pd.concat([curve, evaluator.evaluate(genes)], ignore_index=True).drop_duplicates('I_A').sort_values('I_A')
    c.output.mkdir(parents=True, exist_ok=True)
    trace.to_csv(c.output / 'population.csv', index=False)
    pd.concat(histories, ignore_index=True).to_csv(c.output / 'convergence.csv', index=False)
    curve.to_csv(c.output / 'current_curve.csv', index=False)
    record = {k: v.item() if isinstance(v, np.generic) else v for k, v in best.items() if not k.startswith('gene_')}
    record = {k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in record.items()}
    valid_curve = curve[curve.valid]
    peak = valid_curve.loc[valid_curve.Qc_W.idxmax()]
    position = int(np.flatnonzero(curve.index == peak.name)[0])
    bracketed = 0 < position < len(curve) - 1 and bool(curve.iloc[position - 1].valid) and bool(curve.iloc[position + 1].valid)
    bracketed = bracketed and curve.iloc[position - 1].Qc_W < peak.Qc_W and curve.iloc[position + 1].Qc_W < peak.Qc_W
    record.update(curve_peak_Qc_W=float(peak.Qc_W), curve_peak_I_A=float(peak.I_A),
        curve_peak_status='interior_peak_bracketed' if bracketed else 'best_point_not_bracketed_within_model_domain')
    (c.output / 'best_design.json').write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
