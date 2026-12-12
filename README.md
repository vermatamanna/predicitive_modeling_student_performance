Predicts student Pass/Fail outcomes on the UCI Student Performance dataset using a Decision Tree Classifier without grade leakage.

# Predictive Modeling for Student Performance

## Project Overview
Educational institutions often struggle to identify academically at-risk students early enough to provide meaningful support. This project builds an end-to-end, interpretable machine learning pipeline to predict whether a secondary school student will **Pass** (`G3 >= 10`) or **Fail** (`G3 < 10`) in mathematics using the [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance).

A core design principle of this project is **strict prevention of data leakage**. In the raw dataset, `G1` (first-period grade) and `G2` (second-period grade) are heavily correlated with the final grade `G3`. Including them would inflate model accuracy artificially while making the model useless for early intervention. By removing `G1` and `G2` prior to training, the model learns to identify underlying behavioral, demographic, and academic risk factors—such as past class failures, absences, study time, and family support—before exam scores are even recorded.

The repository is completely self-contained: the Jupyter Notebook automatically downloads, extracts, preprocesses, trains, and evaluates the model directly from the UCI archive with zero manual setup.

---

## Repository Structure
```text
student-performance-prediction/
├── student_performance_prediction.ipynb   # Self-contained notebook (data fetch, training & plots)
└── README.md                              # Comprehensive project documentation
```

---

## Dataset Summary
* **Source:** UCI Machine Learning Repository (`student-mat.csv` — Mathematics course cohort)
* **Size:** 395 student records across 33 raw attributes
* **Feature Categories:**
  * **Academic & Behavioral:** Weekly study time (`studytime`), number of past class failures (`failures`), school absences (`absences`), extra educational support (`schoolsup`, `famsup`), paid classes (`paid`), higher education aspirations (`higher`).
  * **Demographic & Family Background:** Age, sex, urban/rural address (`address`), family size (`famsize`), parental cohabitation status (`Pstatus`), mother's and father's education (`Medu`, `Fedu`) and jobs (`Mjob`, `Fjob`), primary guardian (`guardian`).
  * **Social & Lifestyle:** Travel time to school (`traveltime`), free time after school (`freetime`), going out with friends (`goout`), workday/weekend alcohol consumption (`Dalc`, `Walc`), current health status (`health`), internet access at home (`internet`), romantic relationship status (`romantic`).
* **Target Variable (`Performance`):** Derived from final grade `G3` (scale `0–20`), where `G3 >= 10` is labeled **`Pass`** and `G3 < 10` is labeled **`Fail`**.

---

## End-to-End Methodology

1. **Automated Data Ingestion with Fallback Handling**
   * Fetches the compressed dataset directly from UCI's primary and mirror archive URLs via `urllib` and `zipfile` in memory, locating and parsing `student-mat.csv` without requiring local CSV storage.
2. **Target Engineering & Data Leakage Removal**
   * Converts `G3` into the binary classification target `Performance` (`Pass` / `Fail`).
   * Drops `G1`, `G2`, `G3`, and `Performance` from the feature matrix `X` so predictions rely strictly on non-grade student indicators.
3. **Automated Feature Preprocessing (`ColumnTransformer`)**
   * Dynamically separates categorical (`object`) and numerical (`int64`, `float64`) columns.
   * Applies `OneHotEncoder(handle_unknown="ignore")` to categorical variables and passes numerical features through unchanged inside a unified Scikit-Learn `Pipeline`.
4. **Stratified Train-Test Split**
   * Partitions the dataset into **80% training (316 samples)** and **20% testing (79 samples)** using `stratify=y` and `random_state=42` to ensure both subsets preserve the exact Pass/Fail class ratio.
5. **Interpretable, Class-Balanced Modeling**
   * Trains a `DecisionTreeClassifier` configured with:
     * `max_depth=5`: Constrains tree depth to prevent overfitting on the 395-row dataset while keeping decision rules human-readable for educators.
     * `class_weight="balanced"`: Adjusts class weights inversely proportional to class frequencies so the minority `Fail` class is not overlooked.
     * `random_state=42`: Ensures full reproducibility across runs.
6. **Evaluation & Feature Importance Analysis**
   * Evaluates test-set generalization using **Accuracy**, **Precision**, **Recall**, **F1-Score**, a full **Classification Report**, and a **Confusion Matrix heatmap** (`Fail` vs. `Pass`).
   * Extracts Gini-based `feature_importances_` from the trained tree to rank and visualize the **Top 10 Student Factors** driving model predictions.

---

## How to Run

### Option 1: Google Colab (Zero Installation)
1. Download `student_performance_prediction.ipynb` from this repository.
2. Open [Google Colab](https://colab.research.google.com/) and upload the notebook.
3. Click **Runtime → Run all** to execute all 11 steps and view the rendered charts.

### Option 2: Local Jupyter Environment
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/student-performance-prediction.git
   cd student-performance-prediction
   ```
2. **Install required Python libraries:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
3. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook student_performance_prediction.ipynb
   ```

---

## Key Takeaways & Applications
* **Early Warning System:** Because the model excludes intermediate exam grades, schools can flag students who may need tutoring, counseling, or attendance interventions at the start of a term.
* **Actionable Interpretability:** Unlike black-box models, a shallow Decision Tree (`max_depth=5`) highlights clear thresholds (such as prior failures, absences, or support indicators) that educators can directly act upon.
