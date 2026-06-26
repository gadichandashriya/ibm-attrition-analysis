# IBM Employee Attrition Analysis

**Tools:** Python · Tableau · pandas · seaborn · matplotlib  
**Dataset:** IBM HR Analytics Employee Attrition dataset (publicly available on Kaggle)

---

## The Problem

The IBM HR Analytics dataset captures 1,470 employees with 35 features including department, tenure, compensation, overtime, and whether they left the company. The attrition data existed but the insight did not. The goal was to surface the actual drivers of mid-career attrition and translate them into something an HR leader could act on.

---

## What I Built

A full attrition analysis pipeline covering:

1. Data cleaning and integrity checks
2. Exploratory data analysis (EDA) across 12 key variables
3. Tableau visualizations showing attrition by department, tenure band, compensation tier, and overtime load
4. Key findings framed as actionable HR recommendations

---

## Files

| File | Description |
|------|-------------|
| `attrition_analysis.py` | Full Python analysis script |
| `attrition_eda.ipynb` | Jupyter notebook with commentary and visualizations |
| `requirements.txt` | Python dependencies |
| `data/WA_Fn-UseC_-HR-Employee-Attrition.csv` | IBM dataset (download from Kaggle if missing) |

---

## Key Findings

- **First-year attrition is 9.5x higher** than employees with 10+ years tenure
- Overtime workers churn at **30.5% vs. 10.4%** for non-overtime employees
- Sales Representatives have the highest attrition rate at **39.8%**
- Employees earning below median compensation leave at 2.1x the rate of above-median earners
- Employees who reported low job satisfaction AND worked overtime had **45%+ attrition**

---

## How to Run

```bash
# 1. Clone the repo and install dependencies
pip install -r requirements.txt

# 2. Download the dataset from Kaggle and place in /data
# https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

# 3. Run the full analysis
python attrition_analysis.py

# 4. Or open the notebook for step-by-step walkthrough
jupyter notebook attrition_eda.ipynb
```

---

## Visualizations Produced

1. **Attrition by Department** - Horizontal bar chart comparing rates across Sales, HR, and R&D
2. **Tenure Band Analysis** - Attrition rate by years at company (0-1, 1-3, 3-5, 5-10, 10+)
3. **Overtime Impact** - Side-by-side comparison of attrition for overtime vs. non-overtime employees
4. **Compensation Heatmap** - Attrition rate by income band and job level
5. **Combined Risk Matrix** - Employees segmented by satisfaction score and overtime load

---

## Skills Demonstrated

`Python` `pandas` `seaborn` `matplotlib` `EDA` `People Analytics` `Tableau` `HR Strategy`
