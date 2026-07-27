# Local Setup Instructions

## 1. Project folder
Extract/copy the `fraud-detection-banking` folder anywhere on your laptop, e.g. Desktop.

## 2. Create a virtual environment
Open terminal / VS Code terminal inside the project folder and run:

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` appear before your terminal prompt — that means it's active.

## 3. Install dependencies
```bash
pip install -r requirements.txt
```

## 4. Download the dataset
1. Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Create a free Kaggle account if you don't have one, click **Download**
3. Unzip the downloaded file — you'll get `creditcard.csv`
4. Move `creditcard.csv` into the `data/` folder of this project, so the path looks like:
   ```
   fraud-detection-banking/data/creditcard.csv
   ```

## 5. Run the project

**Option A — Jupyter Notebook (recommended, step-by-step with explanations):**
```bash
jupyter notebook notebooks/fraud_detection.ipynb
```
This opens the notebook in your browser. Run cells top to bottom using `Shift + Enter`.
Every step (EDA, preprocessing, SMOTE, model training, evaluation) has markdown explanations
above the code — great for showing in your internship report/demo.

**Option B — Plain Python script (runs everything in one go):**
```bash
python src/fraud_detection.py
```

Both do the same thing. This will:
- Print EDA stats and model evaluation reports in the terminal
- Save all plots (class distribution, correlation heatmap, confusion matrices, ROC curves)
  into the `outputs/` folder
- Save a `model_comparison.csv` with final metrics

## 6. Push to GitHub
```bash
git init
git add .
git commit -m "Fraud Detection in Banking - ML project"
git branch -M main
git remote add origin https://github.com/daryappa8018/fraud-detection-banking.git
git push -u origin main
```

> Tip: Add a `.gitignore` (already included) so `venv/` and `data/creditcard.csv`
> (large file) don't get pushed to GitHub. Instead, just mention the Kaggle link
> in your README so anyone can download it — this is standard practice.

## 7. What to put in your internship report/certificate submission
- Link to the GitHub repo
- Screenshot of `outputs/model_comparison.csv` results
- 3-4 lines explaining: problem, approach (SMOTE for imbalance), best model, and why
  ROC-AUC/PR-AUC were used instead of accuracy

---
Once this works, message me and we'll move to the next project: **Customer Segmentation (Clustering)**.
