import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import SplineTransformer
import statsmodels.api as sm

COLORS = {'MIRACLE-C': '#A16A13', 'Original MIRACLE-DS': '#CE4D72', 'Original MIRACLE-Llama': '#FFCBE1',
        'Original MIRACLE-OpenbioLLM': '#DCCCEC', 'Beta-calibrated MIRACLE-DS': '#245C72',
        'Logistic regression': '#678A46', 'GBC': '#FFABAB'}

def prevalence_weights(y, target_prevalence=812/3094):
    y = np.asarray(y, dtype=int)
    q = y.mean()
    return np.where(y == 1, target_prevalence / q, (1 - target_prevalence) / (1 - q))

def original_five_bin_points(y, p, w, n_bins=5):
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    rows = []
    for ix in bins:
        if not len(ix):
            continue
        rows.append((np.average(p[ix], weights=w[ix]),
                     np.average(y[ix], weights=w[ix]),
                     len(ix), w[ix].sum() / w.sum()))
    return np.array(rows, dtype=float)

def spline_smoothed_curve(y, p, w, spline, x_grid):
    X = sm.add_constant(spline.transform(p.reshape(-1, 1)), has_constant='add')
    G = sm.add_constant(spline.transform(x_grid.reshape(-1, 1)), has_constant='add')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w)
        fit = model.fit(maxiter=130, disp=0)
    result = np.asarray(fit.predict(G), dtype=float)
    if np.isfinite(result).all() and np.all((result >= 0) & (result <= 1)):
        return result
    return None

def draw_figure(df, out_prefix, prevalence=812/3094, B=1000, seed=2026, bins=5, spline_knots=4):
    cols = {'MIRACLE-C': 'MIRACLE_C', 'Original MIRACLE-DS': 'MIRACLE_originial_DS',
            'Original MIRACLE-Llama': 'MIRACLE_originial_Llama', 'Original MIRACLE-OpenbioLLM': 'MIRACLE_originial_openbio',
            'Beta-calibrated MIRACLE-DS': 'MIRACLE_beta_DS', 'Logistic regression': 'LR', 'GBC': 'GBC'}
    required = ['y_true', *cols.values()]
    missing  = [c for c in required if c not in df]
    y = df['y_true'].to_numpy(dtype=int)
    for name, col in cols.items():
        p = df[col].to_numpy(dtype=float)
    w = prevalence_weights(y, prevalence)
    p = df['MIRACLE_C'].to_numpy(dtype=float)
    support_lo, support_hi = np.quantile(p, [.025, .975])
    grid = np.linspace(support_lo, support_hi, 101)
    spline = SplineTransformer(n_knots=spline_knots, degree=3, include_bias=False,
                              knots='quantile', extrapolation='constant').fit(p.reshape(-1, 1))
    smooth = spline_smoothed_curve(y, p, w, spline, grid)

    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boot = []
    for _ in range(B):
        ix = np.concatenate([rng.choice(pos, len(pos), replace=True),
                             rng.choice(neg, len(neg), replace=True)])
        ww = prevalence_weights(y[ix], prevalence)
        vals = spline_smoothed_curve(y[ix], p[ix], ww, spline, grid)
        if vals is not None:
            boot.append(vals)
    boot = np.asarray(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)

    fig = plt.figure(figsize=(13.8, 6.3))
    gs = fig.add_gridspec(nrows=2, ncols=2, width_ratios=[1.03, 1],
                          height_ratios=[4.2, 1.0], hspace=.18, wspace=.30,
                          left=.08, right=.97, bottom=.12, top=.90)
    a = fig.add_subplot(gs[:, 0])
    b = fig.add_subplot(gs[0, 1])
    h = fig.add_subplot(gs[1, 1], sharex=b)

    # Panel A: five-bin comparison, discrete points deliberately unconnected.
    a.plot([0, 1], [0, 1], linestyle='--', color='black', alpha=.55,
           linewidth=1.4, label='Ideal calibration')
    for name, col in cols.items():
        dots = original_five_bin_points(y, df[col].to_numpy(dtype=float), w, bins)
        a.scatter(dots[:, 0], dots[:, 1], color=COLORS[name], label=name,
                  s=52 if name == 'MIRACLE-C' else 37,
                  marker='o' if name == 'MIRACLE-C' else 's',
                  edgecolors='white', linewidths=.6, alpha=.95, zorder=4)
    a.set(xlim=(0, .85), ylim=(0, .85), xlabel='Mean predicted PPC probability',
          ylabel='Population-adjusted observed PPC rate',
          title='a) Calibration comparison (five risk groups)')
    a.set_aspect('equal', adjustable='box')
    a.legend(loc='upper left', frameon=False, fontsize=8.5)

    # Panel B: smooth spline fit with pointwise CI and patient risk distribution.
    upper = max(.40, support_hi + .035)
    upper = min(upper, .75)
    b.plot([0, upper], [0, upper], '--', color='black', alpha=.55,
           linewidth=1.3, label='Ideal calibration')
    b.axvspan(.10, .30, alpha=.075, color=COLORS['MIRACLE-C'], zorder=0)
    for threshold in [.10, .20, .30]:
        b.axvline(threshold, color='#7A7A7A', lw=.85, ls=':', alpha=.65)
    b.fill_between(grid, lo, hi, color=COLORS['MIRACLE-C'], alpha=.20, label='Pointwise 95% bootstrap CI')
    b.plot(grid, smooth, color=COLORS['MIRACLE-C'], linewidth=2.5, label='Weighted logistic spline')
    dots = original_five_bin_points(y, p, w, bins)
    b.scatter(dots[:, 0], dots[:, 1], color=COLORS['MIRACLE-C'], facecolors='white', s=42, linewidths=1.4, zorder=4,
              label=f'{bins} weighted bin summaries')
    b.set(xlim=(0, upper), ylim=(0, max(.68, upper)), ylabel='Population-adjusted observed PPC rate',
          title='b) MIRACLE-C: smooth calibration and precision')
    b.tick_params(axis='x', labelbottom=False)
    b.legend(loc='upper left', frameon=False, fontsize=8)

    # Weighted target-population risk distribution (reflects 22.6% target PPC rate).
    h.hist(p, weights=w, bins=np.linspace(0, upper, 22), color=COLORS['MIRACLE-C'], alpha=.65, edgecolor='white', linewidth=.5)
    h.set(xlim=(0, upper), xlabel='Predicted postoperative PPC probability', ylabel='Weighted\ncount')
    h.set_yticks([])
    for ax in (a, b, h):
        ax.grid(alpha=.13)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle(f'Population-adjusted calibration · target PPC prevalence {prevalence:.2%}', fontsize=14, fontweight='bold')
    fig.text(.5, .025, f'Fixed test predictions; class-stratified bootstrap B={B}. Smooth curve shown only from the 2.5th to 97.5th percentile of MIRACLE-C predictions.',
             ha='center', fontsize=12, color='#444444')

    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(prefix) + '.png', dpi=320, facecolor='white')
    fig.savefig(str(prefix) + '.svg', facecolor='white')
    plt.close(fig)
    pd.DataFrame({'predicted_risk': grid, 'estimated_observed_rate': smooth,
                  'ci_lower': lo, 'ci_upper': hi}).to_csv(str(prefix) + '_curve.csv', index=False)
    print(f'Saved {prefix}.png, {prefix}.svg, and {prefix}_curve.csv; {len(boot)}/{B} bootstrap fits successful.')
    print(f'MIRACLE-C curve support: {support_lo:.3f} to {support_hi:.3f} (2.5th–97.5th percentile).')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', default = "", help="ground truth and predictions for all models on test set (CSV)")
    parser.add_argument('--out', default='', help="output name")
    parser.add_argument('--boot', type=int, default=2000)
    parser.add_argument('--prevalence', type=float, default=812/3094)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--spline-knots', type=int, default=4)
    args = parser.parse_args()
    draw_figure(pd.read_csv(args.csv), args.out, prevalence=args.prevalence, B=args.boot, seed=args.seed, spline_knots=args.spline_knots)

if __name__ == '__main__':
    main()