import json
import numpy as np
import pandas as pd
from config import SEED, MODEL_OPTIONS, ORIGINAL_OPTIONS, MATCHED, INTERACTION, PROFILE, HYBRID, EXPANDED_OPTIONS, OUTER_YEARS, PRIMARY_METRIC
from models import fit_and_predict, error_metrics, tune_with_past_only
import shap

def explain_models(fits_2017, test17, TABLES):
    SHAP_MODEL = 'CatBoost'
    cat_run = fits_2017[SHAP_MODEL]
    cat_tree = cat_run['model']
    X_train = cat_run['A']
    X_test = cat_run['B']
    try:
        explainer = shap.TreeExplainer(cat_tree)
        sv_train = np.asarray(explainer.shap_values(X_train))
        sv_test = np.asarray(explainer.shap_values(X_test))
        if sv_train.ndim == 3:
            sv_train = sv_train[:, :, 0]
        if sv_test.ndim == 3:
            sv_test = sv_test[:, :, 0]
        shap_global = pd.DataFrame({'feature': X_train.columns, 'mean_abs_SHAP_train': np.abs(sv_train).mean(axis=0), 'mean_abs_SHAP_test': np.abs(sv_test).mean(axis=0)}).sort_values('mean_abs_SHAP_train', ascending=False)
        shap_global.to_csv(TABLES / 'catboost_SHAP_global.csv', index=False)
        print(shap_global.head(12).round(4))
    except Exception as exc:
        sv_train = sv_test = None
        shap_global = None
        print('SHAP could not run on this system:', repr(exc))
    hybrid_fit = fits_2017[HYBRID]
    hybrid_residual_model = hybrid_fit['model']
    hybrid_X = hybrid_fit['A']
    hybrid_X_test = hybrid_fit['B']
    try:
        residual_explainer = shap.TreeExplainer(hybrid_residual_model)
        residual_sv_train = np.asarray(residual_explainer.shap_values(hybrid_X))
        residual_sv_test = np.asarray(residual_explainer.shap_values(hybrid_X_test))
        if residual_sv_train.ndim == 3:
            residual_sv_train = residual_sv_train[:, :, 0]
        if residual_sv_test.ndim == 3:
            residual_sv_test = residual_sv_test[:, :, 0]
        residual_shap_global = pd.DataFrame({'feature': hybrid_X.columns, 'mean_abs_SHAP_residual_train': np.abs(residual_sv_train).mean(axis=0), 'mean_abs_SHAP_residual_test': np.abs(residual_sv_test).mean(axis=0)}).sort_values('mean_abs_SHAP_residual_train', ascending=False)
        residual_shap_global.to_csv(TABLES / 'hybrid_residual_SHAP_global.csv', index=False)
        print(residual_shap_global.head(12).round(4))
        print('SHAP scope: nonlinear residual correction only; excludes logistic trend and final clipping.')
    except Exception as exc:
        print('Hybrid residual SHAP could not run:', repr(exc))
    perm_rows = []
    feat_groups = {'Outcome': [col for col in X_test.columns if col.startswith('outcome=') or col == 'year_x_facility'], 'Socioeconomic profile': [col for col in X_test.columns if col.startswith('dimension=') or col.startswith('profile=')]}
    ref = error_metrics(test17, np.clip(cat_tree.predict(X_test.to_numpy(float)), 0, 1))['weighted_MAE_pp']
    rr = np.random.default_rng(SEED)
    for family, cols in feat_groups.items():
        vals = []
        for r in range(40):
            x_perm = X_test.copy()
            order = rr.permutation(len(x_perm))
            x_perm.loc[:, cols] = x_perm[cols].to_numpy()[order]
            p = np.clip(cat_tree.predict(np.ascontiguousarray(x_perm.to_numpy(float))), 0, 1)
            vals.append(error_metrics(test17, p)['weighted_MAE_pp'] - ref)
        perm_rows.append({'predictor_family': family, 'delta_MAE_pp': float(np.mean(vals)), 'std_delta_MAE_pp': float(np.std(vals)), 'repeats': len(vals)})
    permutation_df = pd.DataFrame(perm_rows).sort_values('delta_MAE_pp', ascending=False)
    permutation_df.to_csv(TABLES / 'catboost_grouped_permutation_importance_2017.csv', index=False)
    print('Permutation importance is ASSOCIATIONAL; correlated predictors and one-wave holdout limit interpretation.')
    print(permutation_df.round(3))
    return (X_train, sv_train, shap_global, permutation_df)
