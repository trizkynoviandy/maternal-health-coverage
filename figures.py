import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from config import SEED, MATCHED, INTERACTION, PROFILE, HYBRID, OUTER_YEARS
from models import fit_fractional_logit

def plot_exporter(FIGS):
    FIGS.mkdir(parents=True, exist_ok=True)

    def export_plot(stem):
        plt.tight_layout()
        plt.savefig(FIGS / (stem + '.png'), dpi=300, bbox_inches='tight')
        plt.savefig(FIGS / (stem + '.pdf'), bbox_inches='tight')
        plt.close()
    return export_plot

def main_figures(df, scores, boot_mae, bias_wave, slopes, wealth_order, sii, flags, ERROR_BAND_PP, FIGS):
    export_plot = plot_exporter(FIGS)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    gaps = df[df.dimension.eq('Wealth quintile')].groupby(['survey_year', 'outcome']).coverage_pct.agg(lambda x: x.max() - x.min()).rename('gap').reset_index()
    for outcome, g in sii.groupby('outcome'):
        ax[0].plot(g.survey_year, g.SII_pp, 'o-', label=outcome)
    for outcome, g in gaps.groupby('outcome'):
        ax[1].plot(g.survey_year, g.gap, 'o-', label=outcome)
    ax[0].set(title='Wealth slope index', ylabel='SII (pp)', xlabel='Survey year')
    ax[1].set(title='Wealth coverage range', ylabel='Gap (pp)', xlabel='Survey year')
    ax[0].legend()
    export_plot('Main01_wealth_inequality')
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in ['Persistence', 'Fractional logistic', MATCHED, INTERACTION, PROFILE, HYBRID, 'CatBoost']:
        g = scores[scores.model.eq(m)].sort_values('heldout_year')
        ax.plot(g.heldout_year, g.weighted_MAE_pp, 'o-', label=m)
    ax.set(xlabel='Held-out wave', ylabel='Weighted MAE (pp)', xticks=OUTER_YEARS)
    ax.legend(fontsize=8)
    export_plot('Main02_rolling_origin')
    g = boot_mae.query("grid == 'original_grid' and survey_year == 2017").sort_values('MAE_pp')
    y = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hlines(y, g.bootstrap_p025, g.bootstrap_p975, color='0.45')
    ax.scatter(g.MAE_pp, y, zorder=3)
    ax.set(yticks=y, yticklabels=g.model, xlabel='Weighted MAE (pp)', title='2017 conditional dimension-block bootstrap ranges')
    ax.invert_yaxis()
    export_plot('Main03_bootstrap_mae')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (outcome, g) in zip(axes, bias_wave.groupby('outcome')):
        for m in ['Fractional logistic', MATCHED, INTERACTION, PROFILE, HYBRID]:
            q = g[g.model.eq(m)].sort_values('survey_year')
            ax.plot(q.survey_year, q.bias_pp, 'o-', label=m)
        ax.axhline(0, color='0.5', lw=1)
        ax.set(title=outcome, xlabel='Held-out wave', xticks=OUTER_YEARS)
    axes[0].set_ylabel('Signed non-use error (pp)')
    axes[1].legend(fontsize=7)
    export_plot('Main04_outcome_bias')
    g = slopes[slopes.model.isin(['Fractional logistic', INTERACTION]) & slopes.dimension.eq('Wealth quintile')].copy()
    g['wealth'] = g.profile.str.split(' :: ').str[-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (outcome, h) in zip(axes, g.groupby('outcome')):
        for m, q in h.groupby('model'):
            q = q.set_index('wealth').reindex(wealth_order)
            ax.plot(wealth_order, q.logit_slope_per_decade, 'o-', label=m)
        ax.axhline(0, color='0.5', lw=1)
        ax.set(title=outcome, xlabel='Wealth quintile')
        ax.tick_params(axis='x', rotation=25)
    axes[0].set_ylabel('Logit slope of non-use per decade')
    axes[1].legend(fontsize=8)
    export_plot('Main05_logistic_temporal_slopes')
    g = flags.sort_values('coverage_deviation_pp').reset_index(drop=True)
    y = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axvspan(-ERROR_BAND_PP, ERROR_BAND_PP, color='0.9')
    ax.scatter(g.coverage_deviation_pp, y, c=np.where(g.flagged, '#b33a3a', '#25719b'))
    ax.axvline(0, color='0.5')
    ax.set(xlabel='Observed minus predicted coverage (pp)', ylabel='2017 subgroup records', yticks=[], title='Retrospective monitoring using historical error bands')
    for i, r in g[g.flagged].iterrows():
        ax.annotate(f'{r.outcome}: {r.subgroup}', (r.coverage_deviation_pp, i), xytext=(5, -3), textcoords='offset points', fontsize=7)
    export_plot('Main06_monitoring_flags')
