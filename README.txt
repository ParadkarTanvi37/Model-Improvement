# Task 3 – Model Improvement

## Files
- `model_improvement.py` – complete Python code for feature engineering, preprocessing, model comparison, hyperparameter tuning and validation.
- `Task_3_Model_Improvement.ipynb` – notebook version of the same workflow.
- `requirements.txt` – required Python libraries.
- `student_performance_dataset.csv` – add your own dataset here (not included).

## How to run in Google Colab
1. Upload `Task_3_Model_Improvement.ipynb` and your dataset CSV to Google Colab.
2. Upload the CSV when prompted, or place it in the Colab working directory.
3. Run all notebook cells from top to bottom.

## How to run in VS Code
1. Install Python.
2. Open this folder in VS Code.
3. Open the terminal and run: `pip install -r requirements.txt`
4. Copy your dataset into this folder and name it `student_performance_dataset.csv`.
5. Run: `python model_improvement.py`

## Important
- The code expects the prediction/target column to be named `Result`.
- If your target column has another name, change `TARGET_COLUMN` near the top of the Python file (or the matching notebook variable).
- Feature engineering is conditional: `Study_Attendance` is created only if both `Study_Hours` and `Attendance_Percentage` exist. `PreviousScore_per_StudyHour` is created only if both `Previous_Score` and `Study_Hours` exist.
- The code removes `Name`, ID-like columns and `Final_Score` from model inputs when present to avoid using identifiers or a possible target-leakage column.
- It calculates the actual results from your dataset; do not use assumed accuracy values.
- For a fair comparison with Task 2, use the same dataset, target definition, and train/test split as your earlier notebook if those were different from the defaults here.
