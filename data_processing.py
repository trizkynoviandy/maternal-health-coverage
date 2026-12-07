import hashlib
import json
import pandas as pd
import shutil
EXPECTED_SHA256 = 'cf585fcc60b772b8a005a699e0962c1ca1aceb23a9ae5f50a6b59117b261bceb'

def load_data(input_dir, DATA):
    EXPECTED_SHA256 = 'cf585fcc60b772b8a005a699e0962c1ca1aceb23a9ae5f50a6b59117b261bceb'
    payload = (input_dir / 'dhs_published_subgroup_data.csv').read_bytes()
    assert hashlib.sha256(payload).hexdigest() == EXPECTED_SHA256, 'Snapshot integrity check failed.'
    source_file = DATA / 'dhs_published_subgroup_data.csv'
    source_file.write_bytes(payload)
    df = pd.read_csv(source_file)
    for name in ['survey_year', 'coverage_pct', 'n_unweighted', 'model_weight']:
        df[name] = pd.to_numeric(df[name], errors='raise')
    df['outcome'] = df['outcome'].astype(str).str.strip()
    df['dimension'] = df['dimension'].astype(str).str.strip()
    df['subgroup'] = df['subgroup'].astype(str).str.strip()
    df['profile'] = df['dimension'] + ' :: ' + df['subgroup']
    df['nonuse'] = 1 - df['coverage_pct'] / 100
    df['analysis_weight'] = df['n_unweighted'].clip(lower=1, upper=3000).astype(float)
    df = df.sort_values(['survey_year', 'outcome', 'dimension', 'subgroup']).reset_index(drop=True)
    assert len(df) == 260 and df['survey_year'].nunique() == 7 and (df['outcome'].nunique() == 2)
    assert df['nonuse'].between(0, 1).all()
    assert not df.duplicated(['survey_year', 'outcome', 'dimension', 'subgroup']).any()
    assert sorted(df.survey_year.unique().tolist()) == [1991, 1994, 1997, 2003, 2007, 2012, 2017]
    meta = {'source': 'DHS Program published aggregate indicator API snapshot from user research results', 'source_file': str(source_file), 'snapshot_sha256': EXPECTED_SHA256, 'unit': 'published subgroup estimate, not individual', 'years': sorted(df.survey_year.unique().tolist()), 'rows': len(df), 'indicators': sorted(df.IndicatorId.unique().tolist()), 'warning': 'Marginal subgroup estimates overlap; subgroup denominator weights are descriptive proxy weights, not independent binomial likelihood.'}
    (DATA / 'provenance.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('OFFICIAL SNAPSHOT VERIFIED | rows:', len(df), '| waves:', sorted(df.survey_year.unique()), '| outcomes:', df.outcome.unique().tolist())
    print(df[['survey_year', 'outcome', 'dimension', 'subgroup', 'coverage_pct', 'n_unweighted']].head())
    return df

def describe_data(df):
    print('Record counts by wave and outcome:')
    print(pd.crosstab(df.survey_year, df.outcome))
    print('Profile counts by inequality dimension:')
    print(df.groupby('dimension')['profile'].nunique().rename('distinct_subgroups').to_frame())
    print('Missing denominators:', df.n_unweighted.isna().sum(), '| distinct profile combinations:', df[['outcome', 'profile']].drop_duplicates().shape[0])

def audit_data(df, input_dir, DATA, TABLES):
    report_path = DATA / 'idhs_report_spot_check.csv'
    if not report_path.exists() and (input_dir / report_path.name).exists():
        shutil.copyfile(input_dir / report_path.name, report_path)
    metadata_cols = ['survey_year', 'IndicatorId', 'Indicator', 'ByVariableId', 'ByVariableLabel', 'SurveyId']
    api_audit = df.groupby(metadata_cols, dropna=False).size().rename('n_records').reset_index()
    api_audit.to_csv(TABLES / 'api_indicator_metadata_by_wave.csv', index=False)
    print(api_audit)
    report_template = df[df.dimension.eq('Residence')][['survey_year', 'IndicatorId', 'outcome', 'dimension', 'subgroup', 'coverage_pct', 'ByVariableLabel']].copy()
    report_template = report_template.rename(columns={'coverage_pct': 'api_pct', 'ByVariableLabel': 'api_reference_period'})
    for col in ['report_pct', 'report_reference_period', 'report_denominator', 'report_indicator_definition', 'report_table_page', 'report_url', 'comparability_status', 'notes']:
        report_template[col] = ''
    report_path = DATA / 'idhs_report_spot_check.csv'
    if not report_path.exists():
        report_template.to_csv(report_path, index=False)
    report_audit = pd.read_csv(report_path)
    report_audit['report_pct'] = pd.to_numeric(report_audit['report_pct'], errors='coerce')
    report_audit['api_minus_report_pp'] = report_audit.api_pct - report_audit.report_pct
    report_audit.to_csv(TABLES / 'idhs_report_spot_check_results.csv', index=False)
    print('Report estimates entered:', report_audit.report_pct.notna().sum(), 'of', len(report_audit), '| verify report definitions and citations manually.')
    return report_audit
