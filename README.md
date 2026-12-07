# Maternal Healthcare Coverage Forecasting

Temporal validation and interpretability of statistical and machine learning models for maternal healthcare coverage forecasting in Indonesia.

## Data

The dataset contains 260 published aggregate DHS subgroup estimates for antenatal care and facility delivery across seven survey waves (1991–2017). The archived CSV is checked against its SHA-256 checksum. The report-comparison dataset includes six checked 2017 estimates; earlier unchecked records remain unverified.

## Environment

The reported computational environment used Python 3.10.9. Install dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Execution

Run the complete analysis, including the expanded hyperparameter search:

```bash
python main.py
```

Run the restricted-grid analysis only:

```bash
python main.py --skip-expanded
```

Generate the optional extended figure gallery:

```bash
python main.py --supplementary-figures
```

Specify an alternative output directory using `--output-dir PATH` or an alternative input directory using `--input-dir PATH`.

