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

def wealth_coverage(df, FIGS):
    export_plot = plot_exporter(FIGS)
    from matplotlib.lines import Line2D
    ORDER = ['Lowest', 'Second', 'Middle', 'Fourth', 'Highest']
    COLORS = ['#c6dbef', '#9ecae1', '#6baed6', '#2171b5', '#08306b']
    PALETTE = dict(zip(ORDER, COLORS))
    TITLES = {'ANC4+': 'ANC4+ (four or more antenatal visits)', 'Health facility delivery': 'Health facility delivery'}
    YEARS = [1997, 2003, 2007, 2012, 2017]
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    q = df[df.dimension.eq('Wealth quintile')].copy()
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
        for ax, (out, g) in zip(axes, q.groupby('outcome', sort=True)):
            sns.lineplot(data=g, x='survey_year', y='coverage_pct', hue='subgroup', hue_order=ORDER, palette=PALETTE, marker='o', markersize=6.5, markeredgewidth=0, linewidth=2.0, errorbar=None, legend=False, ax=ax)
            ax.set_title(TITLES.get(out, out), fontsize=12.5, pad=8)
            ax.set(xlabel='Survey wave', ylabel='Published coverage (%)' if ax is axes[0] else '', ylim=(0, 100), xlim=(1996, 2018))
            ax.set_xticks(YEARS)
            ax.set_yticks(range(0, 101, 20))
            ax.tick_params(labelsize=11)
            ax.xaxis.label.set_size(12)
            ax.yaxis.label.set_size(12)
            ax.grid(axis='y', color='#e3e3e3', linewidth=0.8)
            ax.grid(axis='x', visible=False)
            ax.set_axisbelow(True)
            sns.despine(ax=ax)
        handles = [Line2D([], [], color=PALETTE[k], marker='o', lw=2.0, ms=6.5, mew=0, label=k) for k in ORDER]
        axes[1].legend(handles=handles, title='Wealth quintile', loc='lower right', frameon=False, fontsize=10.5, title_fontsize=10.5, handlelength=1.8, borderaxespad=0.5, labelspacing=0.5)
        fig.subplots_adjust(wspace=0.08, bottom=0.14)
        export_plot('F01_wealth_coverage')
    pass

def education_coverage(df, FIGS):
    export_plot = plot_exporter(FIGS)
    from matplotlib.lines import Line2D
    ORDER = ['No education', 'Primary', 'Secondary', 'Higher']
    COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']
    MARKERS = ['o', 's', '^', 'v']
    PALETTE = dict(zip(ORDER, COLORS))
    MARK = dict(zip(ORDER, MARKERS))
    TITLES = {'ANC4+': 'ANC4+ (four or more antenatal visits)', 'Health facility delivery': 'Health facility delivery'}
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    ed = df[df.dimension.eq('Education')].copy()
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
        for ax, (out, g) in zip(axes, ed.groupby('outcome', sort=True)):
            sns.lineplot(data=g, x='survey_year', y='coverage_pct', hue='subgroup', style='subgroup', hue_order=ORDER, style_order=ORDER, palette=PALETTE, markers=MARK, dashes=False, markersize=6.5, markeredgewidth=0, linewidth=2.0, errorbar=None, legend=False, ax=ax)
            ax.set_title(TITLES.get(out, out), fontsize=12.5, pad=8)
            ax.set(xlabel='Survey wave', ylabel='Published coverage (%)' if ax is axes[0] else '', ylim=(0, 100), xlim=(1989, 2018.5))
            ax.set_xticks(range(1990, 2016, 5))
            ax.set_yticks(range(0, 101, 20))
            ax.tick_params(labelsize=11)
            ax.xaxis.label.set_size(12)
            ax.yaxis.label.set_size(12)
            ax.grid(axis='y', color='#e3e3e3', linewidth=0.8)
            ax.grid(axis='x', visible=False)
            ax.set_axisbelow(True)
            sns.despine(ax=ax)
        handles = [Line2D([], [], color=PALETTE[k], marker=MARK[k], lw=2.0, ms=6.5, mew=0, label=k) for k in ORDER]
        fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=11, handlelength=2.2, columnspacing=2.0, bbox_to_anchor=(0.5, 0.005))
        fig.subplots_adjust(wspace=0.08, bottom=0.2)
        export_plot('F02_education_coverage')
    pass

def inequality_gaps(df, FIGS, TABLES):
    export_plot = plot_exporter(FIGS)
    gap = df.groupby(['survey_year', 'outcome', 'dimension']).coverage_pct.agg(lambda x: x.max() - x.min()).rename('gap_pp').reset_index()
    gap.to_csv(TABLES / 'observed_inequality_gaps.csv', index=False)
    from matplotlib.lines import Line2D
    DIMENSIONS = sorted(gap['dimension'].dropna().unique())
    COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#333333']
    PALETTE = dict(zip(DIMENSIONS, COLORS))
    TITLES = {'ANC4+': 'ANC4+ (four or more antenatal visits)', 'Health facility delivery': 'Health facility delivery'}
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
        for ax, (out, g) in zip(axes, gap.groupby('outcome', sort=True)):
            sns.lineplot(data=g, x='survey_year', y='gap_pp', hue='dimension', hue_order=DIMENSIONS, palette=PALETTE, marker='o', markersize=6.5, markeredgewidth=0, linewidth=2.0, errorbar=None, legend=False, ax=ax)
            ax.set_title(TITLES.get(out, out), fontsize=12.5, pad=8)
            ax.set(xlabel='Survey wave', ylabel='Maximum-minus-minimum coverage (pp)' if ax is axes[0] else '')
            ax.tick_params(labelsize=11)
            ax.xaxis.label.set_size(12)
            ax.yaxis.label.set_size(12)
            ax.grid(axis='y', color='#e3e3e3', linewidth=0.8)
            ax.grid(axis='x', visible=False)
            ax.set_axisbelow(True)
            sns.despine(ax=ax)
        handles = [Line2D([], [], color=PALETTE[k], marker='o', lw=2.0, ms=6.5, mew=0, label=k) for k in DIMENSIONS]
        fig.legend(handles=handles, title='Dimension', loc='lower center', ncol=min(len(DIMENSIONS), 5), frameon=False, fontsize=10.5, title_fontsize=10.5, handlelength=2.0, columnspacing=1.8, bbox_to_anchor=(0.5, 0.0))
        fig.subplots_adjust(wspace=0.1, bottom=0.22)
        export_plot('F03_inequality_gaps')
    pass

def profile_heatmap(df, FIGS):
    export_plot = plot_exporter(FIGS)
    latest = df[df.survey_year.eq(2017)]
    heat = latest.pivot(index='profile', columns='outcome', values='coverage_pct')
    fig, ax = plt.subplots(figsize=(9, 9))
    sns.heatmap(heat, annot=True, fmt='.1f', cmap='YlGnBu', vmin=0, vmax=100, ax=ax, cbar_kws={'label': 'Coverage (%)'})
    ax.set(title='Published maternal healthcare coverage by subgroup, 2017', xlabel='', ylabel='')
    export_plot('F04_2017_subgroup_heatmap')
    pass

def validation_design(df, FIGS):
    export_plot = plot_exporter(FIGS)
    COLORS = {'training': '#0072B2', 'heldout': '#D55E00'}
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    v = pd.DataFrame([{'year': year, 'training': sum(df.survey_year < year), 'heldout': sum(df.survey_year == year)} for year in OUTER_YEARS])
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        v.set_index('year')[['training', 'heldout']].plot.bar(stacked=True, color=[COLORS['training'], COLORS['heldout']], width=0.65, edgecolor='white', linewidth=0.5, ax=ax)
        ax.set(xlabel='Held-out survey wave', ylabel='Number of published subgroup records', title='Expanding-window evaluation design')
        ax.tick_params(labelsize=11)
        ax.xaxis.label.set_size(12)
        ax.yaxis.label.set_size(12)
        ax.title.set_size(12.5)
        ax.grid(axis='y', color='#e3e3e3', linewidth=0.8)
        ax.grid(axis='x', visible=False)
        ax.set_axisbelow(True)
        ax.legend(['Training', 'Held-out'], title='Data partition', frameon=False, fontsize=10.5, title_fontsize=10.5, loc='upper left')
        sns.despine(ax=ax)
        fig.tight_layout()
        export_plot('F05_temporal_validation_splits')
    pass

def model_ranking(scores, FIGS):
    export_plot = plot_exporter(FIGS)
    metric = 'weighted_MAE_pp'
    d = scores[scores.heldout_year.eq(2017)].sort_values(metric, ascending=False)
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.barh(d.model, d[metric], color='#0072B2', height=0.65, edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, d[metric]):
            ax.text(val + 0.02 * d[metric].max(), bar.get_y() + bar.get_height() / 2, f'{val:.2f}', va='center', fontsize=9, color='#333333')
        ax.set(title='2017 out-of-time prediction error', xlabel='Weighted MAE (percentage points)', ylabel='', xlim=(0, d[metric].max() * 1.2))
        ax.tick_params(labelsize=10.5)
        ax.xaxis.label.set_size(12)
        ax.title.set_size(12.5)
        ax.grid(axis='x', color='#e3e3e3', linewidth=0.8)
        ax.grid(axis='y', visible=False)
        ax.set_axisbelow(True)
        sns.despine(ax=ax)
        fig.tight_layout()
        export_plot('F06_2017_model_ranking')
    pass

def hybrid_shap(fits_2017, FIGS):
    export_plot = plot_exporter(FIGS)
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import shap
    hybrid = fits_2017['Logit + CatBoost residual']
    residual_model = hybrid['model']
    X_train = hybrid['A']
    explainer = shap.TreeExplainer(residual_model)
    shap_values = np.asarray(explainer.shap_values(X_train))
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]
    importance = pd.DataFrame({'feature': X_train.columns, 'mean_abs_shap': np.abs(shap_values).mean(axis=0)})
    importance = importance.sort_values('mean_abs_shap', ascending=False)
    top_features = importance.head(12).iloc[::-1].copy()
    top_features['label'] = top_features['feature'].str.replace('profile=', '', regex=False).str.replace('year_x_facility', 'Year × facility delivery', regex=False)
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(10.5, 7))
        ax.barh(top_features['label'], top_features['mean_abs_shap'], color='#0072B2', height=0.68, edgecolor='white', linewidth=0.5)
        ax.set_title('Hybrid model: explanatory structure of CatBoost residual correction', fontsize=12.5, fontweight='bold')
        ax.set_xlabel('Mean |SHAP| for residual correction (non-use fraction)', fontsize=12)
        ax.set_ylabel('')
        ax.tick_params(axis='both', labelsize=10.5)
        ax.grid(axis='x', color='#e3e3e3', linewidth=0.8)
        ax.grid(axis='y', visible=False)
        ax.set_axisbelow(True)
        sns.despine(ax=ax)
        fig.tight_layout()
        fig.savefig(FIGS / 'Figure_11_Hybrid_SHAP_Importance.png', dpi=300, bbox_inches='tight')
        fig.savefig(FIGS / 'Figure_11_Hybrid_SHAP_Importance.pdf', bbox_inches='tight')
        plt.close()
    print(importance.head(12).to_string(index=False))
    pass

def temporal_generalization(scores, FIGS):
    export_plot = plot_exporter(FIGS)
    model_names = ['Persistence', 'Fractional logistic', 'Ridge trend', 'Extra Trees', 'CatBoost', 'Logit + CatBoost residual', MATCHED, INTERACTION, PROFILE]
    MODEL_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#555555', '#AA4499', '#228833']
    MODEL_PALETTE = dict(zip(model_names, MODEL_COLORS))
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    d = scores[scores.model.isin(model_names)].copy()
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.lineplot(data=d, x='heldout_year', y='weighted_MAE_pp', hue='model', style='model', hue_order=model_names, style_order=model_names, palette=MODEL_PALETTE, markers=True, dashes=False, markersize=7, markeredgewidth=0, linewidth=2.0, errorbar=None, ax=ax)
        ax.set(title='Chronological generalization, with historical-only tuning', xlabel='Unseen survey wave', ylabel='Weighted MAE (percentage points)')
        ax.tick_params(labelsize=11)
        ax.xaxis.label.set_size(12)
        ax.yaxis.label.set_size(12)
        ax.title.set_size(12.5)
        ax.grid(axis='y', color='#e3e3e3', linewidth=0.8)
        ax.grid(axis='x', visible=False)
        ax.set_axisbelow(True)
        ax.legend(title='Model', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False, fontsize=9, title_fontsize=10, handlelength=2.0, labelspacing=0.7)
        sns.despine(ax=ax)
        fig.subplots_adjust(right=0.73, left=0.1, bottom=0.15, top=0.88)
        export_plot('F07_temporal_generalization')
    pass

def outcome_errors(subgroup_errors, FIGS):
    export_plot = plot_exporter(FIGS)
    subset = ['Persistence', 'Fractional logistic', 'CatBoost', 'Extra Trees', 'Logit + CatBoost residual', MATCHED, INTERACTION, PROFILE]
    s = subgroup_errors[(subgroup_errors.field == 'outcome') & subgroup_errors.model.isin(subset)].copy()
    GROUPS = sorted(s['group'].dropna().unique())
    MODEL_PALETTE = {'Persistence': '#0072B2', 'Fractional logistic': '#D55E00', 'CatBoost': '#009E73', 'Extra Trees': '#CC79A7', 'Logit + CatBoost residual': '#E69F00'}
    GROUP_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
    PALETTE = dict(zip(GROUPS, GROUP_COLORS))
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(13, 5))
        sns.barplot(data=s, x='model', y='weighted_MAE_pp', hue='group', order=subset, hue_order=GROUPS, palette=PALETTE, errorbar=None, width=0.75, edgecolor='white', linewidth=0.5, ax=ax)
        ax.set(title='Outcome-specific 2017 holdout errors', xlabel='', ylabel='Weighted MAE (pp)')
        ax.tick_params(axis='x', labelsize=10, rotation=20)
        ax.tick_params(axis='y', labelsize=11)
        ax.yaxis.label.set_size(12)
        ax.title.set_size(12.5)
        ax.grid(axis='y', color='#e3e3e3', linewidth=0.8)
        ax.grid(axis='x', visible=False)
        ax.set_axisbelow(True)
        ax.legend(title='Outcome', frameon=False, fontsize=10, title_fontsize=10.5, loc='upper right')
        sns.despine(ax=ax)
        fig.tight_layout()
        export_plot('F08_outcome_model_errors')
    pass

def observed_predicted(test17, pred_2017, PREFERRED_MODEL, FIGS):
    export_plot = plot_exporter(FIGS)
    OUTCOMES = sorted(test17['outcome'].dropna().unique())
    COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
    PALETTE = dict(zip(OUTCOMES, COLORS))
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    visual = test17[['outcome', 'nonuse']].copy()
    visual['predicted'] = pred_2017[PREFERRED_MODEL]
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(6, 6))
        sns.scatterplot(data=visual, x='nonuse', y='predicted', hue='outcome', hue_order=OUTCOMES, palette=PALETTE, s=58, alpha=0.85, edgecolor='white', linewidth=0.6, ax=ax)
        ax.plot([0, 1], [0, 1], color='#666666', linestyle='--', linewidth=1.2, zorder=0)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=f'2017 out-of-time holdout: {PREFERRED_MODEL}', xlabel='Observed subgroup non-use fraction', ylabel='Predicted subgroup non-use fraction')
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.tick_params(labelsize=10.5)
        ax.xaxis.label.set_size(12)
        ax.yaxis.label.set_size(12)
        ax.title.set_size(12.5)
        ax.grid(color='#e3e3e3', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(title='Outcome', frameon=False, fontsize=10, title_fontsize=10.5, loc='best')
        sns.despine(ax=ax)
        fig.tight_layout()
        export_plot('F09_selected_model_observed_predicted')
    pass

def dimension_residuals(test17, pred_2017, PREFERRED_MODEL, FIGS):
    export_plot = plot_exporter(FIGS)
    v = test17[['dimension', 'outcome']].copy()
    v['error_pp'] = 100 * (pred_2017[PREFERRED_MODEL] - test17.nonuse.to_numpy(float))
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=v, x='dimension', y='error_pp', color='lightgrey', ax=ax)
    sns.stripplot(data=v, x='dimension', y='error_pp', hue='outcome', dodge=True, ax=ax, alpha=0.8, size=4)
    ax.axhline(0, ls='--', c='grey')
    ax.tick_params(axis='x', rotation=25)
    ax.set(title='Direction and dispersion of model error by dimension', xlabel='', ylabel='Predicted − observed (pp)')
    export_plot('F10_dimension_residuals')
    pass

def model_heatmap(scores, FIGS):
    export_plot = plot_exporter(FIGS)
    matrix = scores.pivot(index='model', columns='heldout_year', values='weighted_MAE_pp')
    fig, ax = plt.subplots(figsize=(9, 5.4))
    sns.heatmap(matrix, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax, cbar_kws={'label': 'MAE (pp)'})
    ax.set(title='Chronological model comparison across survey waves', xlabel='Unseen survey wave', ylabel='')
    export_plot('F11_temporal_model_heatmap')
    pass

def feature_ablation(ablation_df, FIGS):
    export_plot = plot_exporter(FIGS)
    FEATURE_ORDER = ['full', 'time_outcome', 'no_time', 'no_profile']
    v = ablation_df[ablation_df.outcome.eq('ALL')].copy()
    v['features'] = pd.Categorical(v.features, categories=FEATURE_ORDER, ordered=True)
    MODEL_ORDER = list(v.model.dropna().unique())
    MODEL_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9']
    PALETTE = dict(zip(MODEL_ORDER, MODEL_COLORS))
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=v, x='features', y='weighted_MAE_pp', hue='model', order=FEATURE_ORDER, hue_order=MODEL_ORDER, palette=PALETTE, errorbar=None, width=0.75, edgecolor='white', linewidth=0.5, ax=ax)
        ax.set(title='2017 feature-family ablation: held-out prediction', xlabel='Predictor specification', ylabel='Weighted MAE (pp)')
        ax.set_xticklabels(['Full', 'Time + outcome', 'No time', 'No profile'])
        ax.tick_params(axis='x', labelsize=10.5)
        ax.tick_params(axis='y', labelsize=11)
        ax.xaxis.label.set_size(12)
        ax.yaxis.label.set_size(12)
        ax.title.set_size(12.5)
        ax.grid(axis='y', color='#e3e3e3', linewidth=0.8)
        ax.grid(axis='x', visible=False)
        ax.set_axisbelow(True)
        ax.legend(title='Model', frameon=False, fontsize=9.5, title_fontsize=10, loc='upper right')
        sns.despine(ax=ax)
        fig.tight_layout()
        export_plot('F12_feature_ablation')
    pass

def weight_sensitivity(sensitivity_df, FIGS):
    export_plot = plot_exporter(FIGS)
    v = sensitivity_df.copy()
    WEIGHT_ORDER = list(v.training_weights.dropna().unique())
    WEIGHT_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
    PALETTE = dict(zip(WEIGHT_ORDER, WEIGHT_COLORS))
    MODEL_ORDER = list(v.model.dropna().unique())
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(11, 5))
        sns.barplot(data=v, x='model', y='weighted_MAE_pp', hue='training_weights', order=MODEL_ORDER, hue_order=WEIGHT_ORDER, palette=PALETTE, errorbar=None, width=0.75, edgecolor='white', linewidth=0.5, ax=ax)
        ax.set(title='Weighting sensitivity, evaluated using the same unweighted 2017 test metric', xlabel='', ylabel='2017 unweighted MAE (pp)')
        ax.tick_params(axis='x', labelsize=10, rotation=27)
        ax.tick_params(axis='y', labelsize=11)
        ax.yaxis.label.set_size(12)
        ax.title.set_size(12.5)
        ax.grid(axis='y', color='#e3e3e3', linewidth=0.8)
        ax.grid(axis='x', visible=False)
        ax.set_axisbelow(True)
        ax.legend(title='Training weights', frameon=False, fontsize=9.5, title_fontsize=10, loc='upper left')
        sns.despine(ax=ax)
        fig.tight_layout()
        export_plot('F13_weighting_sensitivity')
    pass

def catboost_shap(sv_train, shap_global, FIGS):
    export_plot = plot_exporter(FIGS)
    N = 15
    if sv_train is not None:
        d = shap_global.head(N).iloc[::-1].copy()
        rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
        with plt.rc_context(rc):
            fig, ax = plt.subplots(figsize=(9, 6))
            bars = ax.barh(d.feature, d.mean_abs_SHAP_train, color='#0072B2', height=0.68, edgecolor='white', linewidth=0.5)
            for bar, val in zip(bars, d.mean_abs_SHAP_train):
                ax.text(val + 0.015 * d.mean_abs_SHAP_train.max(), bar.get_y() + bar.get_height() / 2, f'{val:.3f}', va='center', fontsize=8.5, color='#333333')
            ax.set(title='CatBoost SHAP magnitude — historical subgroup-rate predictions', xlabel='Mean absolute SHAP (non-use fraction)', ylabel='', xlim=(0, d.mean_abs_SHAP_train.max() * 1.18))
            ax.tick_params(axis='y', labelsize=10)
            ax.tick_params(axis='x', labelsize=10.5)
            ax.xaxis.label.set_size(12)
            ax.title.set_size(12.5)
            ax.grid(axis='x', color='#e3e3e3', linewidth=0.8)
            ax.grid(axis='y', visible=False)
            ax.set_axisbelow(True)
            sns.despine(ax=ax)
            fig.tight_layout()
            export_plot('F14_catboost_SHAP_importance')
    else:
        print('Figure unavailable: SHAP did not execute')
    pass

def catboost_beeswarm(sv_train, X_train, FIGS):
    export_plot = plot_exporter(FIGS)
    max_display = 17
    if sv_train is not None:
        plt.figure(figsize=(10, 7))
        shap.summary_plot(sv_train, X_train, max_display=max_display, show=False)
        plt.title('CatBoost SHAP — training-period association patterns')
        export_plot('F15_catboost_SHAP_beeswarm')
    else:
        print('Figure unavailable: SHAP did not execute')
    pass

def permutation_importance(permutation_df, FIGS):
    export_plot = plot_exporter(FIGS)
    d = permutation_df.sort_values('delta_MAE_pp').copy()
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(d.predictor_family, d.delta_MAE_pp, xerr=d.std_delta_MAE_pp, color='#0072B2', height=0.65, edgecolor='white', linewidth=0.5, error_kw={'ecolor': '#444444', 'elinewidth': 1.0, 'capsize': 3, 'capthick': 1.0})
        ax.axvline(0, linestyle='--', color='#666666', linewidth=1.1)
        ax.set(title='CatBoost grouped permutation diagnostic on 2017 holdout', xlabel='Change in MAE after permutation (pp)', ylabel='')
        ax.tick_params(axis='y', labelsize=10)
        ax.tick_params(axis='x', labelsize=10.5)
        ax.xaxis.label.set_size(12)
        ax.title.set_size(12.5)
        ax.grid(axis='x', color='#e3e3e3', linewidth=0.8)
        ax.grid(axis='y', visible=False)
        ax.set_axisbelow(True)
        sns.despine(ax=ax)
        fig.tight_layout()
        export_plot('F16_permutation_group_importance')
    pass

def historical_bands(interval_df, FIGS):
    export_plot = plot_exporter(FIGS)
    import numpy as np
    import matplotlib.pyplot as plt
    N = 40
    d = interval_df.sort_values('nonuse').reset_index(drop=True).iloc[:N]
    x = np.arange(len(d))
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 11, 'axes.labelsize': 12, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10, 'axes.edgecolor': '#666666', 'axes.linewidth': 0.9, 'grid.color': '#dddddd', 'grid.linewidth': 0.8})
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#fafafa')
    ax.vlines(x, 100 * d.lower, 100 * d.upper, colors='#B8D3F2', linewidth=3.5, alpha=0.95, zorder=1)
    ax.scatter(x, 100 * d.predicted_nonuse, marker='o', color='#2878D0', s=38, edgecolors='none', label='Predicted (selected model)', zorder=3)
    inside = ((d.nonuse >= d.lower) & (d.nonuse <= d.upper)).to_numpy()
    ax.scatter(x[inside], 100 * d.nonuse.to_numpy()[inside], marker='x', color='#333333', s=48, linewidths=2.2, label='Observed, inside band', zorder=4)
    ax.scatter(x[~inside], 100 * d.nonuse.to_numpy()[~inside], marker='X', color='#E5484D', s=75, linewidths=1.3, label='Observed, outside band', zorder=5)
    ax.set_xlabel('2017 subgroup records, ordered by observed non-use (low to high)', fontsize=12)
    ax.set_ylabel('Subgroup non-use (%)', fontsize=12)
    ax.set_xlim(-2, len(d) + 1)
    ax.set_xticks([])
    ax.grid(axis='y', linestyle='-', alpha=0.85)
    ax.grid(axis='x', visible=False)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper left', frameon=False, fontsize=10, handletextpad=0.8, labelspacing=0.4)
    fig.tight_layout()
    export_plot('F17_historical_error_bands')
    plt.close()
    pass

def binned_agreement(test17, pred_2017, PREFERRED_MODEL, FIGS, TABLES):
    export_plot = plot_exporter(FIGS)
    n_bins = 5
    cal = test17[['outcome', 'nonuse', 'analysis_weight']].copy()
    cal['prediction'] = pred_2017[PREFERRED_MODEL]
    cal['bin'] = pd.qcut(cal.prediction, q=n_bins, labels=False, duplicates='drop')
    points = []
    for b, g in cal.groupby('bin'):
        points.append({'bin': b, 'observed': np.average(g.nonuse, weights=g.analysis_weight), 'predicted': np.average(g.prediction, weights=g.analysis_weight), 'n_groups': len(g)})
    cal_points = pd.DataFrame(points)
    cal_points.to_csv(TABLES / 'holdout_binned_agreement.csv', index=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 100], [0, 100], '--', color='gray')
    ax.scatter(100 * cal_points.predicted, 100 * cal_points.observed, s=70)
    for p in cal_points.itertuples():
        ax.annotate(f'n={p.n_groups}', (100 * p.predicted, 100 * p.observed), xytext=(4, 4), textcoords='offset points', fontsize=8)
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel='Mean predicted subgroup non-use (%)', ylabel='Mean observed subgroup non-use (%)', title='Binned group-level prediction agreement (2017)')
    export_plot('F18_group_rate_bin_agreement')
    pass

def hybrid_correction(fits_2017, pred_2017, FIGS):
    export_plot = plot_exporter(FIGS)
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    name = 'Logit + CatBoost residual'
    fit = fits_2017[name]
    train = fit['train']
    test = fit['test']
    B = fit['B']
    logit_model = fit_fractional_logit(fit['A'], train['nonuse'].to_numpy(dtype=float), train['analysis_weight'].to_numpy(dtype=float), C=1.0)
    logit_pred = logit_model.predict_proba(np.ascontiguousarray(B.to_numpy(dtype=np.float64)))[:, 1]
    hybrid_pred = pred_2017[name]
    correction_pp = 100 * (hybrid_pred - logit_pred)
    OUTCOMES = sorted(test['outcome'].dropna().unique())
    COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
    PALETTE = dict(zip(OUTCOMES, COLORS))
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'], 'text.color': '#333333', 'axes.labelcolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8, 'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
        for outcome in OUTCOMES:
            color = PALETTE[outcome]
            mask = test['outcome'].eq(outcome).to_numpy()
            axes[0].scatter(100 * test.loc[mask, 'nonuse'], 100 * hybrid_pred[mask], s=58, alpha=0.85, color=color, edgecolor='white', linewidth=0.6, label=outcome)
            axes[1].scatter(100 * logit_pred[mask], correction_pp[mask], s=58, alpha=0.85, color=color, edgecolor='white', linewidth=0.6, label=outcome)
        axes[0].plot([0, 100], [0, 100], color='#666666', linestyle='--', linewidth=1.2, zorder=0)
        axes[0].set(xlim=(0, 100), ylim=(0, 100), title='Observed vs hybrid-predicted non-use', xlabel='Observed subgroup non-use (%)', ylabel='Hybrid predicted non-use (%)')
        axes[0].set_aspect('equal', adjustable='box')
        axes[0].set_xticks(np.arange(0, 101, 20))
        axes[0].set_yticks(np.arange(0, 101, 20))
        axes[1].axhline(0, color='#666666', linestyle='--', linewidth=1.2, zorder=0)
        axes[1].set(title='Incremental CatBoost residual correction', xlabel='Fractional-logit prediction of non-use (%)', ylabel='Hybrid residual correction (pp)')
        for ax in axes:
            ax.tick_params(labelsize=10.5)
            ax.xaxis.label.set_size(12)
            ax.yaxis.label.set_size(12)
            ax.title.set_size(12.5)
            ax.title.set_fontweight('bold')
            ax.grid(color='#e3e3e3', linewidth=0.8)
            ax.set_axisbelow(True)
            sns.despine(ax=ax)
        axes[0].legend(title='Outcome', frameon=False, fontsize=10, title_fontsize=10.5, loc='best')
        fig.tight_layout()
        export_plot('F12_hybrid_prediction_correction')
    pass
