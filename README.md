# Individual-assignment_Machine-Learning

The project compares Random Forest and XGBoost on the supplied classification
workbook. Both implementations use the same held-out row assignments so their
scores can be compared on the same observations.

## Set up the project

The [report](25037850_Machine_Learning_Report.docx) describes the dataset,
training procedure, results, and comparison of the two AI-assisted
implementations. Use Python 3.12 and run the following commands in PowerShell.

```powershell
git clone https://github.com/Pavan0332/Individual-assignment_Machine-Learning.git
cd Individual-assignment_Machine-Learning
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download [MLNN_assignment_data_2026A.xlsx](https://herts.instructure.com/courses/132506/files/14780375/download?download_frd=1)
from the university's Canvas assignment and place it in the repository root
alongside `prepare_splits.py`. Sign in to Canvas with your university account
to access the workbook. Use the original workbook with the `Data` worksheet,
headers in Excel row 2, and 776 data rows.

```powershell
python prepare_splits.py
```

This generates `outputs/shared_splits.csv`. Both implementations use
`excel_row` to look up the same stratified train/test assignments (seed 42).
After removing eight duplicate records, each pipeline works with 768 rows.
The 80/20 split has 614 training and 154 test rows. The 70/30 split has 537
training and 231 test rows. The Excel row number is used only to match records.

## Run the ChatGPT implementation

```powershell
python "Chatgpt response/clean_data.py" MLNN_assignment_data_2026A.xlsx outputs/chatgpt/cleaned_data.csv
python "Chatgpt response/explore_data.py" outputs/chatgpt/cleaned_data.csv outputs/chatgpt/eda
python "Chatgpt response/train_models.py" outputs/chatgpt/cleaned_data.csv outputs/shared_splits.csv outputs/chatgpt/model_results.csv outputs/chatgpt/model_figures
```

## Run the Claude implementation

```powershell
New-Item -ItemType Directory -Force outputs/claude | Out-Null
python "Claude ressponse/clean_data.py" MLNN_assignment_data_2026A.xlsx outputs/claude/cleaned_data.csv
python "Claude ressponse/explore_data.py" outputs/claude/cleaned_data.csv outputs/claude/eda
python "Claude ressponse/train_models.py" --cleaned outputs/claude/cleaned_data.csv --splits outputs/shared_splits.csv --out outputs/claude/results --n-jobs 1
```

## Results

Both commands train and tune Random Forest and XGBoost on each split using
five-fold stratified cross-validation within the training data. Each fold fits
its imputation using that fold's training rows. The selected models are then
evaluated on held-out rows. Training can take several minutes.

| Output | Location |
| --- | --- |
| ChatGPT metrics and selected settings | `outputs/chatgpt/model_results.csv` |
| Claude metrics and selected settings | `outputs/claude/results/model_results.csv` |
| Figure 1, missing values | `outputs/claude/eda/02_missing_values.png` |
| Figure 2, glucose and BMI by outcome | `outputs/claude/eda/03_glucose_bmi_by_outcome.png` |
| Figure 3, predictor correlations | `outputs/chatgpt/eda/04_predictor_correlation_heatmap.png` |
| Figure 4, 70/30 confusion matrices | `outputs/chatgpt/model_figures/confusion_matrix_70_30.png` |
| Figure 5, 70/30 training and validation curves | `outputs/claude/results/validation_curves_70_30.png` |

The report uses Python 3.12, scikit-learn 1.5.1, and XGBoost 2.1.4. Average
precision (AP) is the primary metric. Precision, recall, and F1 refer to the
positive class at a threshold of 0.50. Use these rounded held-out AP values to
check the run.

| Train/test split | ChatGPT Random Forest | ChatGPT XGBoost | Claude Random Forest | Claude XGBoost |
| --- | ---: | ---: | ---: | ---: |
| 80/20 | 0.6693 | 0.6660 | 0.6744 | 0.6740 |
| 70/30 | 0.7124 | 0.7198 | 0.7133 | 0.7058 |
