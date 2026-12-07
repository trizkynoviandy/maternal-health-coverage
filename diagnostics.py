import json
import numpy as np
import pandas as pd
from config import SEED, MODEL_OPTIONS, ORIGINAL_OPTIONS, MATCHED, INTERACTION, PROFILE, HYBRID, EXPANDED_OPTIONS, OUTER_YEARS, PRIMARY_METRIC
from models import fit_and_predict, error_metrics, tune_with_past_only
from models import interaction_xy, prepare_xy

def evaluate_robustness(df, forecast, pred_2017, fits_2017, PREFERRED_MODEL, TABLES):
    selected_dev = forecast[(forecast.model == PREFERRED_MODEL) & forecast.survey_year.isin([2007, 2012])].copy()
    calib_errors = np.abs(selected_dev.error_pp.to_numpy(float))
    ERROR_BAND_PP = float(np.quantile(calib_errors, 0.9))
    test17 = df[df.survey_year == 2017].reset_index(drop=True)
    selected_pred = pred_2017[PREFERRED_MODEL]
    interval_df = test17[['outcome', 'dimension', 'subgroup', 'nonuse']].copy()
    interval_df['predicted_nonuse'] = selected_pred
    interval_df['lower'] = np.clip(selected_pred - ERROR_BAND_PP / 100, 0, 1)
    interval_df['upper'] = np.clip(selected_pred + ERROR_BAND_PP / 100, 0, 1)
    interval_df['covered'] = (interval_df.nonuse >= interval_df.lower) & (interval_df.nonuse <= interval_df.upper)
    interval_df.to_csv(TABLES / 'holdout_historical_residual_bands.csv', index=False)
    print(f'Development residual 90th-percentile width: ±{ERROR_BAND_PP:.2f} pp; actual 2017 group coverage: {interval_df.covered.mean() * 100:.1f}% (not a guarantee).')
    ablations = []
    train17 = df[df.survey_year < 2017].reset_index(drop=True)
    test17 = df[df.survey_year == 2017].reset_index(drop=True)
    for name in ['Fractional logistic', 'CatBoost', 'Logit + CatBoost residual']:
        param = fits_2017[name]['params']
        for feature_set in ['full', 'time_outcome', 'no_time', 'no_profile']:
            pred, _, _, _ = fit_and_predict(train17, test17, name, params=param, features=feature_set)
            for outcome in ['ALL', *sorted(test17.outcome.unique())]:
                keep = np.ones(len(test17), bool) if outcome == 'ALL' else test17.outcome.eq(outcome).to_numpy()
                ablations.append({'model': name, 'features': feature_set, 'outcome': outcome, **error_metrics(test17.loc[keep], pred[keep])})
    ablation_df = pd.DataFrame(ablations)
    ablation_df.to_csv(TABLES / 'holdout_feature_ablations.csv', index=False)
    print(ablation_df[ablation_df.outcome == 'ALL'][['model', 'features', 'weighted_MAE_pp']].round(2))
    subgroup_errors = []
    for model in MODEL_OPTIONS:
        p = pred_2017[model]
        for field in ['outcome', 'dimension']:
            for value, idx in test17.groupby(field).groups.items():
                take = np.asarray(list(idx), dtype=int)
                subgroup_errors.append({'model': model, 'field': field, 'group': value, **error_metrics(test17.iloc[take], p[take])})
    subgroup_errors = pd.DataFrame(subgroup_errors)
    subgroup_errors.to_csv(TABLES / 'holdout_subgroup_model_errors.csv', index=False)
    sensitivity = []
    for model in MODEL_OPTIONS:
        params = fits_2017[model]['params']
        p_equal, *_ = fit_and_predict(train17, test17, model, params=params, use_weights=False)
        p_weighted = pred_2017[model]
        sensitivity.extend([{'model': model, 'training_weights': 'Equal', **error_metrics(test17, p_equal, use_weights=False)}, {'model': model, 'training_weights': 'Capped denominators', **error_metrics(test17, p_weighted, use_weights=False)}])
    sensitivity_df = pd.DataFrame(sensitivity)
    sensitivity_df.to_csv(TABLES / 'holdout_weighting_sensitivity.csv', index=False)
    print(sensitivity_df[['model', 'training_weights', 'weighted_MAE_pp']].round(2))
    gap_rows = []
    for (year, model, outcome, dimension), g in forecast.groupby(['survey_year', 'model', 'outcome', 'dimension']):
        if len(g) < 2:
            continue
        observed = 100 * (g.nonuse.max() - g.nonuse.min())
        predicted = 100 * (g.predicted_nonuse.max() - g.predicted_nonuse.min())
        gap_rows.append(dict(survey_year=year, model=model, outcome=outcome, dimension=dimension, observed_gap_pp=observed, predicted_gap_pp=predicted, absolute_gap_error_pp=abs(predicted - observed)))
    gap_errors = pd.DataFrame(gap_rows)
    gap_errors.to_csv(TABLES / 'inequality_gap_errors.csv', index=False)
    gap_summary = gap_errors.groupby(['survey_year', 'model']).absolute_gap_error_pp.mean().rename('mean_gap_error_pp').reset_index()
    gap_summary.to_csv(TABLES / 'inequality_gap_summary.csv', index=False)
    print(gap_summary[gap_summary.survey_year.eq(2017)].sort_values('mean_gap_error_pp').round(3))
    keys = ['survey_year', 'outcome', 'dimension', 'profile']
    a = forecast[forecast.model.eq(MATCHED)][keys + ['error_pp', 'analysis_weight']].rename(columns={'error_pp': 'base_error_pp'})
    b = forecast[forecast.model.eq(HYBRID)][keys + ['error_pp']].rename(columns={'error_pp': 'hybrid_error_pp'})
    paired_errors = a.merge(b, on=keys, validate='one_to_one')
    paired_errors['gain_pp'] = paired_errors.base_error_pp.abs() - paired_errors.hybrid_error_pp.abs()
    paired_errors.to_csv(TABLES / 'hybrid_matched_paired_errors.csv', index=False)

    def summarize_gain(g):
        return float(np.average(g.gain_pp, weights=g.analysis_weight))
    rows = []
    for year, g in paired_errors.groupby('survey_year'):
        rows.append({'survey_year': year, 'scenario': 'all groups', 'gain_pp': summarize_gain(g), 'n_groups': len(g)})
        for dim in sorted(g.dimension.unique()):
            k = g[g.dimension.ne(dim)]
            rows.append({'survey_year': year, 'scenario': 'omit ' + dim, 'gain_pp': summarize_gain(k), 'n_groups': len(k)})
        for outcome, k in g.groupby('outcome'):
            rows.append({'survey_year': year, 'scenario': 'outcome: ' + outcome, 'gain_pp': summarize_gain(k), 'n_groups': len(k)})
        rows.append({'survey_year': year, 'scenario': 'equal group weights', 'gain_pp': g.gain_pp.mean(), 'n_groups': len(g)})
    gain_sensitivity = pd.DataFrame(rows)
    gain_sensitivity.to_csv(TABLES / 'matched_hybrid_gain_sensitivity.csv', index=False)
    print(gain_sensitivity.round(3))
    print('Descriptive robustness only; overlapping subgroup rates and unavailable survey variances prevent a defensible sampling-noise test.')
    return (ERROR_BAND_PP, test17, interval_df, ablation_df, subgroup_errors, sensitivity_df)

def bootstrap(forecast, expanded_predictions, TABLES, RUN_EXPANDED_SEARCH):
    keys = ['survey_year', 'outcome', 'dimension', 'profile']
    boot_rows = []
    diff_rows = []
    B_BOOT = 10000
    rng = np.random.default_rng(SEED)
    boot_datasets = {'original_grid': forecast}
    if RUN_EXPANDED_SEARCH:
        boot_datasets['expanded_grid'] = pd.concat(expanded_predictions, ignore_index=True)
    for grid, fr in boot_datasets.items():
        for year, g in fr.groupby('survey_year'):
            ref = g[g.model.eq('Fractional logistic')][keys + ['analysis_weight']].set_index(keys).sort_index()
            wide = g.pivot(index=keys, columns='model', values='error_pp').reindex(ref.index).abs()
            assert wide.notna().all().all()
            blocks = np.array(['Education (combined)' if v.startswith('Education') else v for v in wide.index.get_level_values('dimension')])
            labels = np.unique(blocks)
            K = len(labels)
            w = ref.analysis_weight.to_numpy(float)
            sums = np.stack([(wide.to_numpy()[blocks == b] * w[blocks == b, None]).sum(axis=0) for b in labels])
            weights = np.array([w[blocks == b].sum() for b in labels])
            draw = rng.integers(0, K, size=(B_BOOT, K))
            reps = sums[draw].sum(axis=1) / weights[draw].sum(axis=1)[:, None]
            point = sums.sum(axis=0) / weights.sum()
            for j, m in enumerate(wide.columns):
                lo, hi = np.quantile(reps[:, j], [0.025, 0.975])
                boot_rows.append(dict(grid=grid, survey_year=year, model=m, MAE_pp=point[j], bootstrap_p025=lo, bootstrap_p975=hi, n_blocks=K, n_replicates=B_BOOT))
            for baseline in ['Fractional logistic', MATCHED, PROFILE, INTERACTION]:
                i = wide.columns.get_loc(baseline)
                for j, m in enumerate(wide.columns):
                    if m == baseline:
                        continue
                    gain = reps[:, i] - reps[:, j]
                    lo, hi = np.quantile(gain, [0.025, 0.975])
                    diff_rows.append(dict(grid=grid, survey_year=year, baseline=baseline, comparator=m, gain_pp=point[i] - point[j], bootstrap_p025=lo, bootstrap_p975=hi, n_blocks=K, n_replicates=B_BOOT))
    boot_mae = pd.DataFrame(boot_rows)
    boot_diff = pd.DataFrame(diff_rows)
    boot_mae.to_csv(TABLES / 'cluster_bootstrap_mae.csv', index=False)
    boot_diff.to_csv(TABLES / 'cluster_bootstrap_paired_differences.csv', index=False)
    print(boot_mae.query("grid == 'original_grid' and survey_year == 2017").sort_values('MAE_pp').round(3))
    print(boot_diff[(boot_diff.grid == 'original_grid') & (boot_diff.comparator == HYBRID) & boot_diff.baseline.isin(['Fractional logistic', MATCHED])].round(3))
    return (boot_mae, boot_diff)

def coefficients_and_slopes(fits_2017, TABLES):
    coef_rows = []
    for name in ['Fractional logistic', MATCHED, INTERACTION]:
        fit = fits_2017[name]
        model = fit['model']
        terms = ['Intercept'] + list(fit['A'].columns)
        values = np.r_[model.intercept_[0], model.coef_[0]]
        for term, val in zip(terms, values):
            coef_rows.append(dict(model=name, term=term, coefficient_logit=val, C=fit['params'].get('C', 1.0), training_end=2012, year_center=float(fit['train'].survey_year.median())))
    coefficients = pd.DataFrame(coef_rows)
    coefficients.to_csv(TABLES / 'fractional_logistic_coefficients.csv', index=False)
    contrasts = []
    for name in ['Fractional logistic', MATCHED, INTERACTION]:
        fit = fits_2017[name]
        model = fit['model']
        t = fit['test'].copy()
        t2 = t.copy()
        t2['survey_year'] += 10
        _, X1 = interaction_xy(fit['train'], t) if name == INTERACTION else prepare_xy(fit['train'], t)
        _, X2 = interaction_xy(fit['train'], t2) if name == INTERACTION else prepare_xy(fit['train'], t2)
        slope = (X2.to_numpy() - X1.to_numpy()) @ model.coef_[0]
        for r, beta in zip(t.itertuples(), slope):
            contrasts.append(dict(model=name, outcome=r.outcome, dimension=r.dimension, profile=r.profile, logit_slope_per_decade=beta, nonuse_odds_multiplier_per_decade=np.exp(beta)))
    slopes = pd.DataFrame(contrasts)
    slopes.to_csv(TABLES / 'logistic_profile_temporal_slopes.csv', index=False)
    print(coefficients[coefficients.term.isin(['Intercept', 'year_centered', 'year_x_facility'])].round(4))
    return (coefficients, slopes)

def historical_bias(df, forecast, TABLES):

    def weighted_summary(g):
        w = g.analysis_weight.to_numpy(float)
        e = g.error_pp.to_numpy(float)
        return pd.Series({'n_groups': len(g), 'weight_sum': w.sum(), 'MAE_pp': np.average(abs(e), weights=w), 'bias_pp': np.average(e, weights=w), 'weighted_absolute_error_sum': np.sum(abs(e) * w)})
    bias_wave = forecast.groupby(['survey_year', 'model', 'outcome']).apply(weighted_summary).reset_index()
    bias_wave.to_csv(TABLES / 'bias_by_wave_outcome.csv', index=False)
    f03 = forecast[forecast.survey_year.eq(2003)].copy()
    history = df[df.survey_year.lt(2003)].groupby(['outcome', 'profile']).survey_year.nunique().rename('historical_waves').reset_index()
    f03 = f03.merge(history, on=['outcome', 'profile'], how='left', validate='many_to_one')
    f03.historical_waves = f03.historical_waves.fillna(0).astype(int)
    error03 = f03.groupby(['model', 'outcome', 'dimension', 'historical_waves']).apply(weighted_summary).reset_index()
    error03['share_of_model_absolute_error'] = error03.weighted_absolute_error_sum / error03.groupby('model').weighted_absolute_error_sum.transform('sum')
    error03.to_csv(TABLES / '2003_error_diagnostic.csv', index=False)
    exclude03 = f03[f03.dimension.ne('Wealth quintile')].groupby('model').apply(weighted_summary).reset_index()
    exclude03.to_csv(TABLES / '2003_excluding_wealth.csv', index=False)
    print(error03[error03.model.eq('Fractional logistic')].round(3))
    print(exclude03.round(3))
    return bias_wave

def inequality(df, forecast, TABLES):
    wealth_order = ['Lowest', 'Second', 'Middle', 'Fourth', 'Highest']

    def sii_fit(g, value):
        h = g.set_index('subgroup').reindex(wealth_order)
        if h[value].isna().any() or h.n_weighted.isna().any() or (h.n_weighted <= 0).any():
            return np.nan
        w = h.n_weighted.to_numpy(float)
        share = w / w.sum()
        ridit = np.cumsum(share) - share / 2
        X = np.column_stack([np.ones(len(h)), ridit])
        sw = np.sqrt(share)
        return float(np.linalg.lstsq(X * sw[:, None], h[value].to_numpy(float) * sw, rcond=None)[0][1])
    sii_rows = []
    for (year, outcome), g in df[df.dimension.eq('Wealth quintile')].groupby(['survey_year', 'outcome']):
        sii_rows.append(dict(survey_year=year, outcome=outcome, SII_pp=sii_fit(g, 'coverage_pct')))
    sii = pd.DataFrame(sii_rows)
    sii.to_csv(TABLES / 'wealth_sii_observed.csv', index=False)
    wmeta = df[['survey_year', 'outcome', 'dimension', 'profile', 'n_weighted']]
    wealth_pred = forecast[forecast.dimension.eq('Wealth quintile')].merge(wmeta, on=['survey_year', 'outcome', 'dimension', 'profile'], validate='many_to_one')
    wealth_pred['predicted_coverage_pct'] = 100 * (1 - wealth_pred.predicted_nonuse)
    sii_pred = []
    for (year, model, outcome), g in wealth_pred.groupby(['survey_year', 'model', 'outcome']):
        obs = sii_fit(g, 'coverage_pct')
        pred = sii_fit(g, 'predicted_coverage_pct')
        sii_pred.append(dict(survey_year=year, model=model, outcome=outcome, observed_SII_pp=obs, predicted_SII_pp=pred, absolute_SII_error_pp=abs(obs - pred)))
    sii_errors = pd.DataFrame(sii_pred)
    sii_errors.to_csv(TABLES / 'wealth_sii_prediction_diagnostic.csv', index=False)
    print(sii.round(2))
    print(sii_errors[sii_errors.survey_year.eq(2017)].round(2))
    return (wealth_order, sii)

def monitoring(interval_df, ERROR_BAND_PP, TABLES):
    flags = interval_df.copy()
    flags['observed_coverage_pct'] = 100 * (1 - flags.nonuse)
    flags['predicted_coverage_pct'] = 100 * (1 - flags.predicted_nonuse)
    flags['coverage_deviation_pp'] = flags.observed_coverage_pct - flags.predicted_coverage_pct
    flags['flagged'] = ~flags.covered
    flags['historical_threshold_pp'] = ERROR_BAND_PP
    flags['interpretation'] = np.where(flags.flagged, 'Review definition, survey context and service changes', 'Within historical error band')
    flags.to_csv(TABLES / '2017_monitoring_flags.csv', index=False)
    print(flags[flags.flagged][['outcome', 'dimension', 'subgroup', 'observed_coverage_pct', 'predicted_coverage_pct', 'coverage_deviation_pp']].round(2))
    print('Flagged', flags.flagged.sum(), 'of', len(flags), 'published rates; not confirmed anomalies or data errors.')
    return flags
