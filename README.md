<div align="center">

<img src="https://img.shields.io/badge/CODEALPHA-DATA%20SCIENCE%20INTERNSHIP%20·%20TASK%203-0A66C2?style=for-the-badge" alt="CodeAlpha Task 3">

<br><br>

# 🚗 Car Price Prediction

### *From a raw CarDekho listing to a fair resale price, in one reproducible ML pipeline.*

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge)

<br>

<a href="#-project-overview">Overview</a> ·
<a href="#️-dataset-information">Dataset</a> ·
<a href="#-exploratory-data-analysis">EDA</a> ·
<a href="#-machine-learning-models">Models</a> ·
<a href="#-results">Results</a> ·
<a href="#️-how-to-run">Run It</a> ·
<a href="#-future-improvements">Roadmap</a>

</div>

---

## 🧭 TL;DR

> **The question:** *Given a used car's age, mileage, fuel, seller type, transmission, owner count and original showroom price, what should it sell for?*
>
> **The approach:** Clean → Explore → Engineer `Car_Age` → Encode → Train **3 regressors** → Evaluate with **4 metrics + 5-fold CV** → Predict → Save.
>
> **The answer:** 🌳 A **Decision Tree** wins on both the test split (**R² 0.8382**) and cross-validation (**mean R² 0.9188**), and the data says that **showroom price (≈ 91% importance)** and **car age (≈ 7%)** drive almost everything.

<div align="center">

| 📦 Records | 🧩 Final Features | 🤖 Models | 🏆 Best Test R² | 🔁 Best CV Mean R² | 🔮 Sample Prediction |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **301** → 299 clean | **7** | **3** | **0.8382** | **0.9188** | **7.90 lakhs** |

</div>

---

## 📑 Table of Contents

| | | |
|---|---|---|
| [📖 Project Overview](#-project-overview) | [📊 Exploratory Data Analysis](#-exploratory-data-analysis) | [📁 Folder Structure](#-folder-structure) |
| [🎯 Project Objectives](#-project-objectives) | [🛠️ Feature Engineering](#️-feature-engineering) | [⚙️ Installation](#️-installation) |
| [✨ Features](#-features) | [🤖 Machine Learning Models](#-machine-learning-models) | [▶️ How to Run](#️-how-to-run) |
| [🧰 Technologies Used](#-technologies-used) | [📏 Evaluation Metrics](#-evaluation-metrics) | [🏁 Results](#-results) |
| [🗂️ Dataset Information](#️-dataset-information) | [🔄 Project Workflow](#-project-workflow) | [🚀 Future Improvements](#-future-improvements) |
| [🖼️ Screenshots](#️-screenshots) | [📦 Requirements](#-requirements) | [📜 License](#-license) |
| [👩‍💻 Author](#-author) | [🙏 Acknowledgements](#-acknowledgements) | [❓ Design Decisions FAQ](#-design-decisions-faq) |

---

## 📖 Project Overview

### 🧩 The Problem

A used car's *fair price* depends on many things at once: how old it is, how far it has been driven, which fuel it uses, who is selling it and how much it cost when new. Sellers often under-price or over-price their cars, and buyers cannot easily tell whether a deal is good.

### 💡 The Solution

This project builds a **machine learning regression pipeline that predicts the selling price of a used car** from its characteristics. It uses the **Vehicle Dataset from CarDekho**, compares **Linear Regression, Decision Tree and Random Forest**, and ships a saved model together with its encoders for reuse.

### 🌍 Real-World Applications

| | Who | How this project helps |
|:---:|---|---|
| 🏪 | **Used-car marketplaces** (CarDekho, OLX, Cars24) | Suggest a fair listing price automatically |
| 🏦 | **Banks & insurance companies** | Estimate the current value of a vehicle for loans or claims |
| 🚘 | **Car dealerships** | Decide how much to pay for a trade-in car |
| 🧑‍💼 | **Individual buyers & sellers** | Check whether an asking price is reasonable |
| 📈 | **Market analysts** | Understand which factors drive used-car prices |

> [!NOTE]
> All prices in this dataset (`Selling_Price`, `Present_Price`) are in **lakhs of Indian Rupees** (1 lakh = 100,000 INR).

---

## 🎯 Project Objectives

- 📥 Load and understand the **CarDekho Vehicle Dataset**
- 🧹 Clean the data: check missing values, remove duplicates, verify data types
- 📊 Explore the data with professional visualizations
- 🛠️ Engineer a meaningful feature (`Car_Age`)
- 🔤 Convert categorical columns into numbers with Label Encoding
- 🤖 Train **three regression models**: Linear Regression, Decision Tree and Random Forest
- 📏 Compare the models using **MAE, MSE, RMSE and R² Score**
- 🔁 Validate the comparison with **5-fold cross-validation**
- 🌟 Identify which features influence the price the most
- 🔮 Predict the price of a brand-new, unseen car
- 💾 Save the trained model so it can be reused without retraining

---

## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

**🧼 Data Preparation**

✔ Smart dataset loading (`car data.csv` / `car_data.csv`, Colab upload fallback)
✔ Data exploration (`head`, `tail`, `sample`, `info`, `describe`)
✔ Data cleaning (missing values, 2 duplicates removed, dtype check)
✔ Feature engineering (`Car_Age`)
✔ Label encoding (3 columns)
✔ Feature selection (`Car_Name` dropped)

</td>
<td width="50%" valign="top">

**🧠 Modelling & Delivery**

✔ Rich visualization (9 EDA chart groups)
✔ Multiple regression models (3)
✔ Model evaluation (MAE, MSE, RMSE, R²)
✔ 5-fold cross-validation
✔ Feature importance analysis
✔ Actual vs Predicted diagnostics
✔ New-car price prediction
✔ Model saving with `joblib` (reload verified)

</td>
</tr>
</table>

---

## 🧰 Technologies Used

| Category | Stack |
|---|---|
| 🐍 **Language** | Python |
| 🧮 **Data Handling** | `pandas`, `numpy` |
| 🎨 **Visualization** | `matplotlib`, `seaborn` |
| 🤖 **Machine Learning** | `scikit-learn`: `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, `LabelEncoder`, `train_test_split`, `KFold`, `cross_val_score`, metrics |
| 💾 **Model Persistence** | `joblib` |
| 📓 **Notebook Platform** | Jupyter Notebook · Google Colab |
| 🧱 **Standard Library** | `os`, `warnings`, `datetime` |

---

## 🗂️ Dataset Information

| Property | Details |
|---|---|
| 📛 **Dataset Name** | Vehicle Dataset from CarDekho (`car data.csv`) |
| 🔗 **Source** | [Kaggle: Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) |
| 🧾 **Number of Records** | 301 originally → **299** after removing 2 duplicate rows |
| 🧱 **Number of Columns** | 9 originally → **8** after feature engineering (`Year` replaced by `Car_Age`) |
| 🎯 **Target Variable** | `Selling_Price` (in lakhs) |
| 🕳️ **Missing Values** | None |

### 📋 Dataset Features

| Column | Type | Description |
|---|:---:|---|
| `Car_Name` | Text | Name / model of the car |
| `Year` | Integer | Year the car was manufactured |
| `Selling_Price` | Float | 🎯 **Target:** price the car is sold at (lakhs) |
| `Present_Price` | Float | Current ex-showroom price of the same model when new (lakhs) |
| `Kms_Driven` | Integer | Total kilometres driven |
| `Fuel_Type` | Text | Petrol / Diesel / CNG |
| `Seller_Type` | Text | Dealer / Individual |
| `Transmission` | Text | Manual / Automatic |
| `Owner` | Integer | Number of previous owners |

<details>
<summary><b>📈 Statistical summary of the raw dataset (click to expand)</b></summary>

<br>

| Statistic | Year | Selling_Price | Present_Price | Kms_Driven | Owner |
|---|---:|---:|---:|---:|---:|
| count | 301 | 301 | 301 | 301 | 301 |
| mean | 2013.63 | 4.66 | 7.63 | 36,947.21 | 0.04 |
| std | 2.89 | 5.08 | 8.64 | 38,886.88 | 0.25 |
| min | 2003 | 0.10 | 0.32 | 500 | 0 |
| 25% | 2012 | 0.90 | 1.20 | 15,000 | 0 |
| 50% | 2014 | 3.60 | 6.40 | 32,000 | 0 |
| 75% | 2016 | 6.00 | 9.90 | 48,767 | 0 |
| max | 2018 | 35.00 | 92.60 | 500,000 | 3 |

</details>

---

## 📊 Exploratory Data Analysis

Every chart in the notebook is paired with an interpretation. Here is the complete gallery:

| # | Visualization | What it reveals | Key takeaway |
|:---:|---|---|---|
| 1 | 💰 **Selling Price Distribution** (histogram + KDE, mean & median lines) | How resale prices are spread | **Right-skewed:** most cars sell for roughly 1–8 lakhs, and the mean sits above the median because a few expensive cars pull it up |
| 2 | ⛽ **Categorical Count Plots** (2×2 grid: Fuel Type, Transmission, Seller Type, Owner) | Size of each category | Petrol dominates, followed by Diesel (CNG has only 2 cars); Manual dominates; Dealers outnumber Individuals; almost all cars are first-owner |
| 3 | 📅 **Year Distribution** | Manufacturing years in the data | Mostly cars from roughly 2010–2017, peaking in 2015; very old cars are rare |
| 4 | 🏷️ **Present Price Distribution** | Showroom price when new | Strongly right-skewed; a few luxury models stretch the tail |
| 5 | 🛣️ **Kilometres Driven Distribution** + top-5 values | Mileage spread and outliers | Most cars are under ~60,000 km; one extreme outlier at **500,000 km** was kept (tree models are robust to outliers and the dataset is small) |
| 6 | 📦 **Box Plots** (price by Fuel Type, Transmission, Seller Type) | Median, spread and outliers per category | Diesel > Petrol > CNG; Automatic > Manual; Dealer > Individual |
| 7 | 🔵 **Scatter Plots** (Present Price, Kms Driven, Year vs Selling Price) | Each numeric feature against the target | Strong positive linear trend for Present Price; no clear pattern for Kms Driven; newer cars sell for more |
| 8 | 🔗 **Pair Plot** (coloured by Fuel Type) | All pairwise relationships at once | Selling Price and Present Price form a tight upward line; Kms Driven shows almost no relationship |
| 9 | 🔥 **Correlation Heatmap** | Linear correlation between numeric columns | `Present_Price` is by far the strongest signal (see below) |

### 🔥 Correlation with `Selling_Price`

```text
Present_Price  ██████████████████████████████████████████▌  0.876
Year           ███████████▌                                 0.234
Kms_Driven     █▌                                           0.029
Owner          ▏                                           -0.088
```

> [!TIP]
> A low linear correlation does not make a feature useless. Tree-based models can still exploit non-linear patterns.

---

## 🛠️ Feature Engineering

| Step | What was done | Why |
|---|---|---|
| 🕰️ **Created `Car_Age`** | `Car_Age = Current Year − Manufacturing Year` (current year read automatically with `datetime`; 2026 in the notebook run) | The age of a car matters more for price than a raw year number, and is easier to interpret |
| 🗑️ **Removed `Year`** | Dropped after `Car_Age` was created | Carries identical information; keeping both creates redundant, perfectly correlated features (multicollinearity) |
| 🔤 **Label Encoding** | `Fuel_Type`: CNG=0, Diesel=1, Petrol=2<br>`Seller_Type`: Dealer=0, Individual=1<br>`Transmission`: Automatic=0, Manual=1 | Models need numeric input; the encoders are stored so new cars are encoded identically |
| 🚫 **Dropped `Car_Name`** | Excluded from the feature set | Nearly 100 unique values, mostly appearing once or twice; encoding it would make the model memorize names (overfitting) |

**✅ Final feature set (7):** `Present_Price` · `Kms_Driven` · `Fuel_Type` · `Seller_Type` · `Transmission` · `Owner` · `Car_Age`

> [!NOTE]
> Label Encoding implies an order (0 < 1 < 2) that does not truly exist for nominal categories. This is acceptable for tree-based models and for columns with very few categories. One-Hot Encoding is listed under [Future Improvements](#-future-improvements).

---

## 🤖 Machine Learning Models

**Data split:** 🏋️ 80% training (239 rows) · 🧪 20% testing (60 rows) · `random_state=42`

| Model | How it works | Configuration | Strength | Weakness |
|---|---|---|---|---|
| 📈 **Linear Regression** | Fits a weighted-sum straight-line relationship | Default | Simple, fast, interpretable | Cannot capture complex non-linear patterns |
| 🌳 **Decision Tree Regressor** | Splits the data with a series of yes/no questions | `random_state=42` | Captures non-linear patterns | Easily overfits |
| 🌲 **Random Forest Regressor** | Averages many decision trees trained on random subsets | `n_estimators=200`, `random_state=42`, `n_jobs=-1` | Robust, reduces overfitting | Slower, less interpretable |

### 🏆 Model Leaderboard: Test Set (80/20 split)

| Rank | Model | MAE ⬇️ | MSE ⬇️ | RMSE ⬇️ | R² Score ⬆️ |
|:---:|---|:---:|:---:|:---:|:---:|
| 🥇 | **Decision Tree** | **1.0783** | **4.1696** | **2.0419** | **0.8382** |
| 🥈 | Linear Regression | 1.5411 | 6.6731 | 2.5832 | 0.7411 |
| 🥉 | Random Forest | 1.4670 | 12.1094 | 3.4799 | 0.5302 |

```text
R² on the test set   (longer bar = better)
Decision Tree      █████████████████░░░  0.8382
Linear Regression  ███████████████░░░░░  0.7411
Random Forest      ███████████░░░░░░░░░  0.5302
```

### 🔁 Model Leaderboard: 5-Fold Cross-Validation

| Rank | Model | Mean R² ⬆️ | Std R² ⬇️ | Mean MAE ⬇️ |
|:---:|---|:---:|:---:|:---:|
| 🥇 | **Decision Tree** | **0.9188** | 0.0423 | **0.7608** |
| 🥈 | Linear Regression | 0.8475 | 0.0578 | 1.2373 |
| 🥉 | Random Forest | 0.8393 | 0.1914 | 0.8130 |

```text
Mean R² across 5 folds   (longer bar = better)
Decision Tree      ██████████████████░░  0.9188
Linear Regression  █████████████████░░░  0.8475
Random Forest      █████████████████░░░  0.8393
```

> [!IMPORTANT]
> 🏆 **Best-performing model in the notebook: Decision Tree.** It ranks first on the test split *and* in 5-fold cross-validation.
> The **Random Forest** was used for the feature-importance analysis, the Actual-vs-Predicted plot, the new-car prediction and as the saved model artifact. The notebook's own conclusion notes that a Decision Tree or a tuned / boosted model would be a better final choice for this dataset.

---

## 📏 Evaluation Metrics

| Metric | Meaning | Better is | Best test result |
|---|---|:---:|:---:|
| **MAE** · Mean Absolute Error | Average size of the prediction error, in lakhs | Lower ⬇️ | 1.0783 · Decision Tree |
| **MSE** · Mean Squared Error | Average of squared errors; punishes big mistakes heavily | Lower ⬇️ | 4.1696 · Decision Tree |
| **RMSE** · Root Mean Squared Error | Square root of MSE, in the same unit as the price | Lower ⬇️ | 2.0419 · Decision Tree |
| **R² Score** | Share of the price variation the model explains (1.0 = perfect) | Higher ⬆️ | 0.8382 · Decision Tree |

📌 **Reading the numbers:** Random Forest's MAE (1.467) is actually lower than Linear Regression's (1.541), so it is more accurate for typical cars. Its MSE, RMSE and R² are worse because squared-error metrics punish a few large mistakes on unusual cars very heavily (see [Results](#-results)).

---

## 🔄 Project Workflow

```mermaid
flowchart LR
    subgraph PREP["🧼 Prepare"]
        A["📥 Load CSV"] --> B["🧹 Clean"]
        B --> C["📊 EDA"]
    end
    subgraph ENGINEER["🛠️ Engineer"]
        D["🕰️ Car_Age"] --> E["🔤 Label Encode"]
        E --> F["✂️ 80/20 Split"]
    end
    subgraph MODEL["🤖 Model"]
        G["Linear Regression"]
        H["Decision Tree"]
        I["Random Forest"]
    end
    subgraph DELIVER["🚀 Deliver"]
        J["📏 Evaluate + 5-Fold CV"] --> K["🌟 Feature Importance"]
        K --> L["🔮 Predict New Car"]
        L --> M["💾 Save Model"]
    end
    PREP --> ENGINEER
    F --> G & H & I
    G & H & I --> J
```

1. **Import libraries** and set global plotting options
2. **Load the dataset** (`car data.csv`), then inspect it with `head`, `tail`, `sample`, `info` and `describe`
3. **Clean the data:** check missing values, remove duplicates, validate data types
4. **Explore the data** with histograms, count plots, box plots, scatter plots, a pair plot and a correlation heatmap
5. **Engineer features:** create `Car_Age`, remove `Year`
6. **Encode categorical columns** with `LabelEncoder`
7. **Select features:** drop `Car_Name`, then separate `X` and `y`
8. **Split the data:** 80% train / 20% test (`random_state=42`)
9. **Train three models:** Linear Regression, Decision Tree, Random Forest
10. **Evaluate** with MAE, MSE, RMSE and R², then validate with **5-fold cross-validation**
11. **Analyze feature importance** (Random Forest)
12. **Plot Actual vs Predicted** prices (Random Forest)
13. **Predict the price** of a new sample car
14. **Save the model and encoders** with `joblib` and verify that they reload correctly

---

## 📁 Folder Structure

```text
car-price-prediction/
│
├── 📓 Car_Price_Prediction.ipynb     # Full pipeline: cleaning → EDA → modelling → saving
├── 📄 car data.csv                   # CarDekho vehicle dataset (Kaggle)
│
├── 🤖 random_forest_model.pkl        # Saved Random Forest model (generated by the notebook)
├── 🔤 label_encoders.pkl             # Saved label encoders (generated by the notebook)
│
├── 🖼️ assets/                        # Screenshots used in this README
│   ├── dataset_preview.png
│   ├── correlation_heatmap.png
│   ├── distribution_plot.png
│   ├── feature_importance.png
│   └── actual_vs_predicted.png
│
├── 📦 requirements.txt               # Python dependencies
├── 📜 LICENSE                        # MIT License
└── 📘 README.md                      # Project documentation
```

---

## ⚙️ Installation

```bash
# 1️⃣ Clone the repository
git clone https://github.com/YOUR_GITHUB_USERNAME/car-price-prediction.git
cd car-price-prediction

# 2️⃣ (Optional) create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3️⃣ Install the dependencies
pip install -r requirements.txt
```

---

## ▶️ How to Run

<table>
<tr>
<td width="50%" valign="top">

### ☁️ Option 1: Google Colab *(recommended)*

1. Open `Car_Price_Prediction.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Click **Runtime → Run all**.
3. When prompted in the *Load Dataset* section, upload `car data.csv`.
4. The saved model files are downloaded automatically at the end.

</td>
<td width="50%" valign="top">

### 💻 Option 2: Run locally

1. Put `car data.csv` (or `car_data.csv`) in the **same folder** as the notebook.
2. Launch Jupyter:
   ```bash
   jupyter notebook Car_Price_Prediction.ipynb
   ```
3. Choose **Kernel → Restart & Run All**.
4. `random_forest_model.pkl`, `label_encoders.pkl` and `requirements.txt` appear in the project folder.

</td>
</tr>
</table>

---

## 🏁 Results

### 📌 Key Findings

| # | Finding |
|:---:|---|
| 1️⃣ | 🏆 The **Decision Tree** scored highest on the 80/20 test split (R² **0.8382**, MAE **1.0783**) and in 5-fold cross-validation (mean R² **0.9188**). |
| 2️⃣ | 📈 **Linear Regression** is a solid baseline (test R² 0.7411) because `Present_Price` and `Selling_Price` are almost linearly related. |
| 3️⃣ | 🌲 **Random Forest** has the lowest test R² (0.5302) but a lower MAE than Linear Regression. A few anomalous test cars with a very high showroom price (≈ 23 lakhs) but a very low selling price (≈ 2.5–5 lakhs) were over-predicted at ≈ 17 lakhs, which drags the squared-error metrics down. |
| 4️⃣ | ⚠️ Random Forest is **unstable across folds** (R² std ≈ 0.19 vs 0.04 for the Decision Tree), so with only ~300 rows the results should be read cautiously. |
| 5️⃣ | 🌟 **`Present_Price` and `Car_Age` are the most influential features**, so the engineered `Car_Age` feature added real predictive value. |
| 6️⃣ | ⚠️ The model is least reliable for **rare, high-priced cars**, because the dataset contains few of them. |

### 🌟 Feature Importance (Random Forest)

```text
Present_Price  ███████████████████████████░  0.9058
Car_Age        ██░░░░░░░░░░░░░░░░░░░░░░░░░░  0.0705
Kms_Driven     ▏                             0.0142
Transmission   ▏                             0.0059
Seller_Type    ▏                             0.0022
Fuel_Type      ▏                             0.0015
Owner          ▏                             0.0000
```

> 💡 **Business insight:** to estimate a used car's price, you mainly need to know *how expensive it was when new* and *how old it is*.

### 🔮 Sample Prediction

| Input | Value |
|---|---|
| Manufacturing year | 2017 (`Car_Age` = 9) |
| Present (showroom) price | 9.85 lakhs |
| Kms driven | 25,000 |
| Fuel / Seller / Transmission | Petrol / Dealer / Manual |
| Previous owners | 0 |

```text
💰 Predicted Selling Price : 7.90 lakhs (≈ ₹790,500)
📉 Original showroom price : 9.85 lakhs
📊 The model expects the car to keep about 80% of its showroom price.
```

✅ The saved model was reloaded with `joblib` and reproduced the same prediction (model file size ≈ 3,939 KB).

> [!WARNING]
> Predictions are estimates. Real prices also depend on condition, location, accident history and market demand, none of which are in this dataset.

### 🧪 Using the Saved Model

```python
import joblib
import pandas as pd
from datetime import datetime

model    = joblib.load("random_forest_model.pkl")
encoders = joblib.load("label_encoders.pkl")

car = pd.DataFrame([{
    "Present_Price": 9.85,
    "Kms_Driven":    25000,
    "Fuel_Type":     encoders["Fuel_Type"].transform(["Petrol"])[0],
    "Seller_Type":   encoders["Seller_Type"].transform(["Dealer"])[0],
    "Transmission":  encoders["Transmission"].transform(["Manual"])[0],
    "Owner":         0,
    "Car_Age":       datetime.now().year - 2017   # current year − manufacturing year
}])

print(f"Predicted price: {model.predict(car)[0]:.2f} lakhs")
```

---

## ❓ Design Decisions FAQ

<details>
<summary><b>Why was <code>Year</code> replaced by <code>Car_Age</code>?</b></summary>

<br>

`Car_Age` carries exactly the same information as `Year`, but a "9-year-old car" is far more meaningful to a model (and to a human) than "a 2017 car". Keeping both would create perfectly correlated, redundant features.

</details>

<details>
<summary><b>Why was <code>Car_Name</code> dropped?</b></summary>

<br>

It has close to 100 distinct values, most appearing only once or twice. Encoding it would make the model memorize names instead of learning general patterns. Its useful signal is already captured by `Present_Price`, `Fuel_Type` and the other features.

</details>

<details>
<summary><b>Why was the 500,000 km outlier kept?</b></summary>

<br>

Decision Tree and Random Forest models are naturally robust to outliers, and removing rows from a dataset of only ~300 cars would waste information.

</details>

<details>
<summary><b>Why add cross-validation on top of the train/test split?</b></summary>

<br>

With ~300 rows, one split can be lucky or unlucky. 5-fold cross-validation tests every model on five different splits and averages the scores, giving a fairer comparison.

</details>

<details>
<summary><b>Why is the saved model a Random Forest if the Decision Tree scored higher?</b></summary>

<br>

The Random Forest was used for the feature-importance analysis, the Actual-vs-Predicted diagnostics and the new-car prediction, and it is the model written to disk. The notebook's conclusion states that a Decision Tree or a tuned / boosted model would be a better final choice for this dataset.

</details>

---

## 🚀 Future Improvements

| Priority | Idea | Why it would help |
|:---:|---|---|
| 🔥 | ⚡ **XGBoost** | A powerful gradient-boosting algorithm that often beats Random Forest on tabular data |
| 🔥 | 🎛️ **Hyperparameter Tuning** | `GridSearchCV` / `RandomizedSearchCV` to tune tree depth, number of trees and more, and to stabilize the Random Forest |
| 🔥 | 🔎 **Anomaly review** | Investigate the cars with a very high showroom price but a very low selling price that inflate the errors |
| ⭐ | 💡 **LightGBM** | A very fast boosting library that handles larger datasets efficiently |
| ⭐ | 🧮 **One-Hot Encoding** | A better way to encode nominal categories, especially for linear models |
| ⭐ | 📈 **Log-transform the target** | Reduces the effect of the skewed price distribution |
| 🚀 | 🌐 **Streamlit App** | An interactive web app where users type car details and see the predicted price |
| 🚀 | 🔌 **Flask API** | Serve the saved model as a REST API for other applications |
| 🚀 | 📊 **More data & features** | Add car condition, city, brand and accident history for better accuracy |

---

## 🖼️ Screenshots

<div align="center">

| 🗃️ Dataset Preview | 🔥 Correlation Heatmap |
|:---:|:---:|
| ![Dataset Preview](assets/dataset_preview.png) | ![Correlation Heatmap](assets/correlation_heatmap.png) |

| 📉 Distribution Plot | 🌟 Feature Importance |
|:---:|:---:|
| ![Distribution Plot](assets/distribution_plot.png) | ![Feature Importance](assets/feature_importance.png) |

| 🎯 Actual vs Predicted |
|:---:|
| ![Actual vs Predicted](assets/actual_vs_predicted.png) |

</div>

---

## 📦 Requirements

**`requirements.txt`**

```text
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
joblib>=1.2.0
jupyter>=1.0.0
```

---

## 📜 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

## 👩‍💻 Author

<div align="center">

### **Prarthona Biswas Puja**

🎓 Software Engineering Student · 📊 CodeAlpha Data Science Intern

[![GitHub](https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/YOUR_GITHUB_USERNAME)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Profile-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/YOUR_LINKEDIN_USERNAME)

</div>

---

## 🙏 Acknowledgements

- 🏢 **CodeAlpha**: Data Science Internship (Task 3)
- 🤖 **[Scikit-learn](https://scikit-learn.org/)**: machine learning models, preprocessing and metrics
- 🐼 **[Pandas](https://pandas.pydata.org/)**: data loading and manipulation
- 🔢 **[NumPy](https://numpy.org/)**: numerical computation
- 📈 **[Matplotlib](https://matplotlib.org/)**: data visualization
- 🎨 **[Seaborn](https://seaborn.pydata.org/)**: statistical visualization
- 🚗 **CarDekho / Kaggle**: for the Vehicle Dataset

---

<div align="center">

### ⭐ If this project helped you, please give it a star! ⭐

*Built with 💙 by Prarthona Biswas Puja*

</div>
