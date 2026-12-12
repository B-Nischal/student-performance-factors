# Student Performance Factors

This project looks at how attendance, study habits, sleep, and other student factors relate to exam scores. It brings together predictive models, focused regression analysis, and model-explanation tools, with a clear distinction between statistical association and cause and effect.

## What you'll find here

- `data/StudentPerformanceFactors.csv` - the input dataset (6,607 rows; 19 predictors and the `Exam_Score` target).
- `src/` - preprocessing, model fitting, evaluation, experiments, plots, and optional SHAP/LIME explanations.
- `outputs/paper_replication_outputs/` - the current set of result tables and figures.
- `scripts/make_presentation.py` - creates a PowerPoint research brief in `outputs/`.

The final Word research report is kept outside this repository. The dataset is included as supplied; its original source and redistribution license have not been independently verified.

## Set up

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the core analysis from the project root:

```bash
python src/student_performance.py --skip-explanations
```

The script writes updated tables and figures to `outputs/paper_replication_outputs/` and creates a ZIP archive beside that folder. By default, it reads `data/StudentPerformanceFactors.csv`; use `--csv` and `--output-dir` to choose different paths.

For the optional boosted models and SHAP/LIME explanations, install the additional packages and run without `--skip-explanations`:

```bash
python -m pip install -r requirements-optional.txt
python src/student_performance.py
```

To generate the presentation:

```bash
python scripts/make_presentation.py
```

It saves `outputs/Student_Academic_Performance_Presentation.pptx`. The presentation text and figures are a static snapshot in the script, so review and update them if you rerun the analysis with different results.

## How the analysis works

The target is `Exam_Score`. The analysis clips scores above 100, then makes one 80/20 train/test split using seed 42. Missing values are filled using training-set medians or modes; categorical values are one-hot encoded, and numeric features are standardized. Cross-validation repeats preprocessing within each fold to avoid using validation data to fit preprocessing steps.

The analysis compares regression models using MAE, RMSE, and R², and includes feature-selection and ensemble experiments, permutation importance, and focused regression models for sleep, study hours, and attendance. SHAP and LIME explanations are optional.

## A note on interpretation

These results describe this dataset and the models fitted to it. Feature importance measures model reliance, and regression coefficients describe adjusted associations; neither establishes that a factor causes a change in exam performance. The score clipping choice, dataset provenance, and performance on other student populations have not been independently validated.
