import argparse
import warnings
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from threadpoolctl import threadpool_limits
from config import SEED
from environment import record_environment
from data_processing import load_data, describe_data, audit_data
from evaluation import evaluate_models, evaluate_expanded
from diagnostics import evaluate_robustness, bootstrap, coefficients_and_slopes, historical_bias, inequality, monitoring
from explainability import explain_models
from figures import main_figures
from reporting import write_summary
import optional_figures as optional

def run(output_dir, input_dir, expanded=True, supplementary=False):
    ROOT = Path(output_dir)
    DATA, TABLES, FIGS = (ROOT / 'data', ROOT / 'tables', ROOT / 'figures')
    for path in (DATA, TABLES, FIGS):
        path.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    warnings.filterwarnings('ignore', category=FutureWarning)
    sns.set_theme(style='whitegrid', context='paper', font_scale=1.0)
    with threadpool_limits(limits=2):
        record_environment(ROOT)
        df = load_data(Path(input_dir), DATA)
        describe_data(df)
        report_audit = audit_data(df, Path(input_dir), DATA, TABLES)
        scores, forecast, fits_2017, pred_2017, PREFERRED_MODEL, final = evaluate_models(df, TABLES)
        expanded_predictions = evaluate_expanded(df, scores, TABLES, expanded)
        ERROR_BAND_PP, test17, interval_df, ablation_df, subgroup_errors, sensitivity_df = evaluate_robustness(df, forecast, pred_2017, fits_2017, PREFERRED_MODEL, TABLES)
        X_train, sv_train, shap_global, permutation_df = explain_models(fits_2017, test17, TABLES)
        boot_mae, boot_diff = bootstrap(forecast, expanded_predictions, TABLES, expanded)
        coefficients, slopes = coefficients_and_slopes(fits_2017, TABLES)
        bias_wave = historical_bias(df, forecast, TABLES)
        wealth_order, sii = inequality(df, forecast, TABLES)
        flags = monitoring(interval_df, ERROR_BAND_PP, TABLES)
        main_figures(df, scores, boot_mae, bias_wave, slopes, wealth_order, sii, flags, ERROR_BAND_PP, FIGS)
        if supplementary:
            extra = ROOT / 'supplementary_figures'
            optional.wealth_coverage(df, extra)
            optional.education_coverage(df, extra)
            optional.inequality_gaps(df, extra, TABLES)
            optional.profile_heatmap(df, extra)
            optional.validation_design(df, extra)
            optional.model_ranking(scores, extra)
            optional.hybrid_shap(fits_2017, extra)
            optional.temporal_generalization(scores, extra)
            optional.outcome_errors(subgroup_errors, extra)
            optional.observed_predicted(test17, pred_2017, PREFERRED_MODEL, extra)
            optional.dimension_residuals(test17, pred_2017, PREFERRED_MODEL, extra)
            optional.model_heatmap(scores, extra)
            optional.feature_ablation(ablation_df, extra)
            optional.weight_sensitivity(sensitivity_df, extra)
            optional.catboost_shap(sv_train, shap_global, extra)
            optional.catboost_beeswarm(sv_train, X_train, extra)
            optional.permutation_importance(permutation_df, extra)
            optional.historical_bands(interval_df, extra)
            optional.binned_agreement(test17, pred_2017, PREFERRED_MODEL, extra, TABLES)
            optional.hybrid_correction(fits_2017, pred_2017, extra)
        write_summary(df, final, PREFERRED_MODEL, report_audit, ERROR_BAND_PP, interval_df, flags, FIGS, TABLES, expanded)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=Path.cwd() / 'results')
    parser.add_argument('--input-dir', type=Path, default=Path(__file__).resolve().parent / 'data')
    parser.add_argument('--skip-expanded', action='store_true')
    parser.add_argument('--supplementary-figures', action='store_true')
    args = parser.parse_args()
    run(args.output_dir, args.input_dir, expanded=not args.skip_expanded, supplementary=args.supplementary_figures)
if __name__ == '__main__':
    main()
