from itertools import product
SEED = 2026
MODEL_OPTIONS = {'Persistence': [{}], 'Fractional logistic': [{'C': 0.3}, {'C': 3.0}], 'Ridge trend': [{'alpha': 0.5}, {'alpha': 8.0}], 'Random forest': [{'min_samples_leaf': 2}, {'min_samples_leaf': 5}], 'Extra Trees': [{'min_samples_leaf': 2}, {'min_samples_leaf': 5}], 'Histogram gradient boosting': [{'max_leaf_nodes': 4}, {'max_leaf_nodes': 8}], 'CatBoost': [{'depth': 2}, {'depth': 4}], 'Logit + CatBoost residual': [{'depth': 2}, {'depth': 3}]}
ORIGINAL_OPTIONS = {k: [dict(p) for p in v] for k, v in MODEL_OPTIONS.items()}
MATCHED = 'Matched fractional logistic (C=1)'
INTERACTION = 'Profile-specific fractional logistic'
PROFILE = 'Per-profile logit-linear'
HYBRID = 'Logit + CatBoost residual'
MODEL_OPTIONS.update({MATCHED: [{'C': 1.0}], INTERACTION: [{'C': 1.0}, {'C': 0.3}, {'C': 3.0}], PROFILE: [{}]})

def configs(**kwargs):
    return [dict(zip(kwargs, vals)) for vals in product(*kwargs.values())]
EXPANDED_OPTIONS = {'Persistence': [{}], 'Fractional logistic': configs(C=[0.3, 3.0, 0.1, 1.0, 10.0]), 'Ridge trend': configs(alpha=[0.5, 8.0, 0.1, 1.0, 5.0, 10.0]), 'Random forest': configs(n_estimators=[120, 100, 200, 300], min_samples_leaf=[2, 5, 10]), 'Extra Trees': configs(n_estimators=[150, 100, 200, 300], min_samples_leaf=[2, 5, 10]), 'Histogram gradient boosting': configs(max_iter=[140, 100, 150, 200], max_leaf_nodes=[4, 8, 16]), 'CatBoost': configs(iterations=[145, 100, 150, 200], depth=[2, 4, 3]), HYBRID: configs(iterations=[135, 100, 150, 200], depth=[2, 3, 4]), MATCHED: MODEL_OPTIONS[MATCHED], INTERACTION: configs(C=[1.0, 0.3, 3.0, 0.1, 10.0]), PROFILE: [{}]}
RUN_EXPANDED_SEARCH = True
OUTER_YEARS = [2003, 2007, 2012, 2017]
DEV_YEARS = [2003, 2007, 2012]
PRIMARY_METRIC = 'weighted_MAE_pp'
assert max(DEV_YEARS) < 2017
