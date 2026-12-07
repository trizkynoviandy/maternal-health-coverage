import json
import numpy as np
import pandas as pd
from config import SEED, MODEL_OPTIONS, ORIGINAL_OPTIONS, MATCHED, INTERACTION, PROFILE, HYBRID, EXPANDED_OPTIONS, OUTER_YEARS, PRIMARY_METRIC
from models import fit_and_predict, error_metrics, tune_with_past_only

def evaluate_models(df, TABLES):
    all_scores = []
    all_predictions = []
    all_tuning = []
    fits_2017 = {}
    pred_2017 = {}
    for heldout in OUTER_YEARS:
        train = df[df.survey_year < heldout].reset_index(drop=True)
        test = df[df.survey_year == heldout].reset_index(drop=True)
        for name in MODEL_OPTIONS:
            cfg, dev_mae, ninner = tune_with_past_only(df, heldout, name)
            pred, model, A, B = fit_and_predict(train, test, name, params=cfg)
            result = {'heldout_year': heldout, 'model': name, 'development_MAE_pp': dev_mae, 'n_inner_temporal_folds': ninner, 'hyperparameters': json.dumps(cfg), **error_metrics(test, pred)}
            all_scores.append(result)
            all_tuning.append({'heldout_year': heldout, 'model': name, 'chosen_config': json.dumps(cfg), 'historical_cv_MAE_pp': dev_mae, 'n_inner_folds': ninner})
            batch = test[['survey_year', 'survey_id', 'outcome', 'dimension', 'subgroup', 'profile', 'coverage_pct', 'nonuse', 'analysis_weight']].copy()
            batch['model'] = name
            batch['predicted_nonuse'] = pred
            batch['error_pp'] = 100 * (pred - batch.nonuse.to_numpy(float))
            all_predictions.append(batch)
            if heldout == 2017:
                fits_2017[name] = {'model': model, 'A': A, 'B': B, 'params': cfg, 'train': train, 'test': test}
                pred_2017[name] = pred
        print(f'Completed expanding-window prediction for {heldout} | training groups {len(train)} | test groups {len(test)}')
    scores = pd.DataFrame(all_scores)
    forecast = pd.concat(all_predictions, ignore_index=True)
    tuning = pd.DataFrame(all_tuning)
    scores.to_csv(TABLES / 'rolling_origin_metrics.csv', index=False)
    forecast.to_csv(TABLES / 'rolling_origin_predictions.csv', index=False)
    tuning.to_csv(TABLES / 'nested_hyperparameter_choices.csv', index=False)
    print('2017 out-of-time holdout performance (lower MAE is better):')
    print(scores[scores.heldout_year == 2017].sort_values(PRIMARY_METRIC).round(3))
    dev = scores[scores.heldout_year.isin([2007, 2012])]
    rank_all = dev.groupby('model')[PRIMARY_METRIC].mean().sort_values().rename('development_MAE_pp').reset_index()
    rank = rank_all[rank_all.model.isin(ORIGINAL_OPTIONS)].reset_index(drop=True)
    PREFERRED_MODEL = rank.iloc[0]['model']
    rank_all['analysis_status'] = np.where(rank_all.model.isin(ORIGINAL_OPTIONS), 'original', 'exploratory')
    print('Original pre-2017 selected model:', PREFERRED_MODEL)
    print(rank_all.round(3))
    rank.to_csv(TABLES / 'pre2017_model_selection.csv', index=False)
    rank_all.to_csv(TABLES / 'supplementary_development_ranking.csv', index=False)
    final = scores[scores.heldout_year == 2017].sort_values(PRIMARY_METRIC)
    final.to_csv(TABLES / 'final_2017_holdout_metrics.csv', index=False)
    return (scores, forecast, fits_2017, pred_2017, PREFERRED_MODEL, final)

def evaluate_expanded(df, scores, TABLES, RUN_EXPANDED_SEARCH):
    expanded_rows = []
    expanded_predictions = []
    if RUN_EXPANDED_SEARCH:
        for year in OUTER_YEARS:
            tr = df[df.survey_year < year].reset_index(drop=True)
            te = df[df.survey_year == year].reset_index(drop=True)
            for name in EXPANDED_OPTIONS:
                cfg, cv, ninner = tune_with_past_only(df, year, name, EXPANDED_OPTIONS)
                p, *_ = fit_and_predict(tr, te, name, params=cfg)
                expanded_rows.append({'heldout_year': year, 'model': name, 'hyperparameters': json.dumps(cfg), 'development_MAE_pp': cv, 'n_inner_temporal_folds': ninner, **error_metrics(te, p)})
                batch = te[['survey_year', 'outcome', 'dimension', 'profile', 'nonuse', 'analysis_weight']].copy()
                batch['model'] = name
                batch['predicted_nonuse'] = p
                batch['error_pp'] = 100 * (p - batch.nonuse)
                expanded_predictions.append(batch)
            print('Expanded grid completed:', year)
        expanded_scores = pd.DataFrame(expanded_rows)
        expanded_scores.to_csv(TABLES / 'expanded_grid_metrics.csv', index=False)
        pd.concat(expanded_predictions, ignore_index=True).to_csv(TABLES / 'expanded_grid_predictions.csv', index=False)
        comparison = scores.merge(expanded_scores, on=['heldout_year', 'model'], suffixes=('_original_grid', '_expanded_grid'))
        comparison['MAE_change_pp'] = comparison.weighted_MAE_pp_expanded_grid - comparison.weighted_MAE_pp_original_grid
        comparison.to_csv(TABLES / 'hyperparameter_sensitivity.csv', index=False)
        print(expanded_scores[expanded_scores.heldout_year.eq(2017)].sort_values(PRIMARY_METRIC).round(3))
    else:
        print('Expanded grid skipped by configuration.')
    return expanded_predictions
