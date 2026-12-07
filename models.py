import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from catboost import CatBoostRegressor
from config import SEED, MODEL_OPTIONS, DEV_YEARS, PRIMARY_METRIC, PROFILE, INTERACTION, MATCHED

def prepare_xy(train, test, features='full'):
    train = train.copy()
    test = test.copy()
    mu = float(train.survey_year.median())

    def encode(d):
        pieces = []
        if features in ('full', 'time_outcome', 'no_profile'):
            pieces.append(pd.get_dummies(d[['outcome']], prefix_sep='=', dtype=float))
        if features in ('full', 'no_time', 'no_profile'):
            pieces.append(pd.get_dummies(d[['dimension']], prefix_sep='=', dtype=float))
        if features in ('full', 'no_time'):
            pieces.append(pd.get_dummies(d[['profile']], prefix_sep='=', dtype=float))
        if features in ('full', 'time_outcome', 'no_profile'):
            z = (d.survey_year.to_numpy(dtype=float) - mu) / 10
            pieces.append(pd.DataFrame({'year_centered': z, 'year_x_facility': z * d.outcome.eq('Facility delivery').to_numpy(dtype=float)}, index=d.index))
        if not pieces:
            raise ValueError('Empty feature set')
        return pd.concat(pieces, axis=1).fillna(0).astype(float)
    A = encode(train)
    B = encode(test)
    B = B.reindex(columns=A.columns, fill_value=0)
    return (A.reset_index(drop=True), B.reset_index(drop=True))

def fit_fractional_logit(X, y, w, C=1.0):
    x = np.ascontiguousarray(X.to_numpy(dtype=np.float64))
    w = np.asarray(w, float)
    w = w / np.mean(w)
    z = np.concatenate([x, x], axis=0)
    label = np.concatenate([np.ones(len(y), int), np.zeros(len(y), int)])
    sample_weight = np.concatenate([w * y, w * (1 - y)])
    estimator = LogisticRegression(max_iter=2500, solver='lbfgs', C=C, random_state=SEED)
    estimator.fit(z, label, sample_weight=sample_weight)
    return estimator

def persistence_predict(train, test):
    latest = train.sort_values('survey_year').groupby(['outcome', 'profile'], as_index=False).tail(1).set_index(['outcome', 'profile'])['nonuse']
    dimension_mean = train.groupby(['outcome', 'dimension'])['nonuse'].mean().to_dict()
    overall = train.groupby('outcome')['nonuse'].mean().to_dict()
    return np.array([latest.get((r.outcome, r.profile), dimension_mean.get((r.outcome, r.dimension), overall.get(r.outcome, train.nonuse.mean()))) for r in test.itertuples()], dtype=float)

def interaction_xy(train, test):
    A, B = prepare_xy(train, test, 'full')
    center = float(train.survey_year.median())

    def encode(d):
        labels = d.outcome.astype(str) + ' | ' + d.profile.astype(str)
        z = (d.survey_year.to_numpy(float) - center) / 10
        return pd.get_dummies(labels.reset_index(drop=True), prefix='year_x_outcome_profile', dtype=float).mul(z, axis=0)
    aa = encode(train)
    bb = encode(test).reindex(columns=aa.columns, fill_value=0)
    return (pd.concat([A, aa], axis=1), pd.concat([B, bb], axis=1))

def profile_extrapolate(train, test, use_weights=True):
    from scipy.special import expit, logit
    result = persistence_predict(train, test)
    for key, idx in test.groupby(['outcome', 'profile']).indices.items():
        g = train[(train.outcome == key[0]) & (train.profile == key[1])]
        if g.survey_year.nunique() < 2:
            continue
        center = float(g.survey_year.mean())
        x = (g.survey_year.to_numpy(float) - center) / 10
        X = np.column_stack([np.ones(len(g)), x])
        y = logit(np.clip(g.nonuse.to_numpy(float), 0.0005, 0.9995))
        w = np.sqrt(g.analysis_weight.to_numpy(float)) if use_weights else np.ones(len(g))
        coef = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        result[idx] = expit(coef[0] + coef[1] * (test.iloc[idx].survey_year.to_numpy(float) - center) / 10)
    return result

def fit_and_predict(train, test, name, params=None, features='full', use_weights=True):
    params = params or {}
    y = train.nonuse.to_numpy(dtype=float)
    weight = train.analysis_weight.to_numpy(dtype=float) if use_weights else np.ones(len(train))
    norm_w = weight / weight.mean()
    if name == 'Persistence':
        return (persistence_predict(train, test), None, None, None)
    if name == PROFILE:
        return (profile_extrapolate(train, test, use_weights), None, None, None)
    A, B = interaction_xy(train, test) if name == INTERACTION else prepare_xy(train, test, features)
    X = np.ascontiguousarray(A.to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(B.to_numpy(dtype=np.float64))
    if name in ('Fractional logistic', MATCHED, INTERACTION):
        model = fit_fractional_logit(A, y, weight, C=params.get('C', 1.0))
        pred = model.predict_proba(T)[:, 1]
    elif name == 'Ridge trend':
        model = Ridge(alpha=params.get('alpha', 1.0))
        model.fit(X, y, sample_weight=norm_w)
        pred = model.predict(T)
    elif name == 'Random forest':
        model = RandomForestRegressor(n_estimators=params.get('n_estimators', 120), min_samples_leaf=params.get('min_samples_leaf', 3), max_features=0.85, n_jobs=1, random_state=SEED)
        model.fit(X, y, sample_weight=norm_w)
        pred = model.predict(T)
    elif name == 'Extra Trees':
        model = ExtraTreesRegressor(n_estimators=params.get('n_estimators', 150), min_samples_leaf=params.get('min_samples_leaf', 3), max_features=0.85, n_jobs=1, random_state=SEED)
        model.fit(X, y, sample_weight=norm_w)
        pred = model.predict(T)
    elif name == 'Histogram gradient boosting':
        model = HistGradientBoostingRegressor(max_iter=params.get('max_iter', 140), max_leaf_nodes=params.get('max_leaf_nodes', 7), min_samples_leaf=8, learning_rate=0.045, l2_regularization=2, random_state=SEED)
        model.fit(X, y, sample_weight=norm_w)
        pred = model.predict(T)
    elif name == 'CatBoost':
        model = CatBoostRegressor(iterations=params.get('iterations', 145), depth=params.get('depth', 3), learning_rate=0.055, l2_leaf_reg=6, random_seed=SEED, thread_count=2, verbose=False, allow_writing_files=False)
        model.fit(X, y, sample_weight=norm_w)
        pred = model.predict(T)
    elif name == 'Logit + CatBoost residual':
        trend_model = fit_fractional_logit(A, y, weight, C=1.0)
        base = trend_model.predict_proba(X)[:, 1]
        model = CatBoostRegressor(iterations=params.get('iterations', 135), depth=params.get('depth', 2), learning_rate=0.055, l2_leaf_reg=8, random_seed=SEED, thread_count=2, verbose=False, allow_writing_files=False)
        model.fit(X, y - base, sample_weight=norm_w)
        pred = trend_model.predict_proba(T)[:, 1] + model.predict(T)
    else:
        raise KeyError(name)
    return (np.clip(np.asarray(pred, float), 0, 1), model, A, B)

def error_metrics(test, pred, use_weights=True):
    obs = test.nonuse.to_numpy(float)
    weight = test.analysis_weight.to_numpy(float) if use_weights else np.ones(len(test))
    err = np.asarray(pred, float) - obs
    mean = float(np.average(obs, weights=weight))
    denom = float(np.average((obs - mean) ** 2, weights=weight))
    return {'n_groups': len(test), 'weighted_MAE_pp': float(100 * np.average(np.abs(err), weights=weight)), 'weighted_RMSE_pp': float(100 * np.sqrt(np.average(err ** 2, weights=weight))), 'weighted_bias_pp': float(100 * np.average(err, weights=weight)), 'weighted_R2': float(1 - np.average(err ** 2, weights=weight) / denom) if denom > 0 else np.nan}

def tune_with_past_only(df, target_year, name, options=None):
    opts = (MODEL_OPTIONS if options is None else options)[name]
    prior_folds = [y for y in DEV_YEARS if y < target_year]
    if len(opts) == 1 or not prior_folds:
        return (opts[0], float('nan'), len(prior_folds))
    results = []
    for config in opts:
        fold_scores = []
        for fold_year in prior_folds:
            tr = df[df.survey_year < fold_year].reset_index(drop=True)
            te = df[df.survey_year == fold_year].reset_index(drop=True)
            pred, _, _, _ = fit_and_predict(tr, te, name, params=config)
            fold_scores.append(error_metrics(te, pred)[PRIMARY_METRIC])
        results.append(float(np.mean(fold_scores)))
    ix = int(np.argmin(results))
    return (opts[ix], results[ix], len(prior_folds))
