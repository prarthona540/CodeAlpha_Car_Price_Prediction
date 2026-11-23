<div align="center">

# 🚗 Car Price Prediction using Machine Learning

### Predict the resale value of used cars with Linear Regression, Decision Tree and Random Forest models, built on the CarDekho Vehicle Dataset.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange.svg?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical-013243.svg?logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg?logo=jupyter&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

🎓 **CodeAlpha Data Science Internship — Task 3**

</div>

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Project Objectives](#-project-objectives)
- [Features](#-features)
- [Technologies Used](#-technologies-used)
- [Dataset Information](#-dataset-information)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Machine Learning Models](#-machine-learning-models)
- [Evaluation Metrics](#-evaluation-metrics)
- [Feature Engineering](#-feature-engineering)
- [Project Workflow](#-project-workflow)
- [Folder Structure](#-folder-structure)
- [Installation](#-installation)
- [How to Run](#-how-to-run)
- [Results](#-results)
- [Future Improvements](#-future-improvements)
- [Screenshots](#-screenshots)
- [Requirements](#-requirements)
- [License](#-license)
- [Author](#-author)
- [Acknowledgements](#-acknowledgements)

---

## 📖 Project Overview

### ❓ What problem does this project solve?
Buying or selling a used car is difficult because the *fair price* depends on many factors at once: how old the car is, how far it has been driven, what fuel it uses, who is selling it, and more. Sellers often under-price or over-price their cars, and buyers cannot easily tell whether a deal is good.

This project builds a **machine learning pipeline that predicts the selling price of a used car** from its characteristics, using the CarDekho Vehicle Dataset.

### 💡 Why is it useful?
- Gives a data-driven estimate of a car's resale value instead of a guess.
- Shows which factors drive used-car prices (the notebook finds `Present_Price` and `Car_Age` matter most).
- Demonstrates a complete, reproducible workflow, from raw data to a saved, reusable model.

### 🌍 Real-World Applications

| Application | How this project helps |
|---|---|
| 🏪 Used-car marketplaces (CarDekho, OLX, Cars24) | Suggest a fair listing price automatically |
| 🏦 Banks & insurance companies | Estimate the current value of a vehicle for loans or claims |
| 🚘 Car dealerships | Decide how much to pay when buying a trade-in car |
| 🧑‍💼 Individual buyers & sellers | Check whether an asking price is reasonable |
| 📈 Market analysts | Understand which factors drive used-car prices |

> 💰 **Note:** In this dataset, prices (`Selling_Price`, `Present_Price`) are in **lakhs of Indian Rupees** (1 lakh = 100,000 INR).

---

## 🎯 Project Objectives

- 📥 Load and understand the **CarDekho Vehicle Dataset**.
- 🧹 Clean the data (missing values, duplicates, data types).
- 📊 Explore the data with professional visualizations.
- 🛠️ Engineer a useful feature (`Car_Age`).
- 🔤 Convert categorical columns into numbers using Label Encoding.
- 🤖 Train **three regression models**: Linear Regression, Decision Tree and Random Forest.
- 📏 Compare the models using **MAE, MSE, RMSE and R² Score**.
- 🌟 Find out which features influence the price the most.
- 🔮 Predict the price of a brand-new, unseen car.
- 💾 Save the trained model so it can be re-used.

---

## ✨ Features

✔ Data Loading (with automatic upload prompt in Google Colab)

✔ Data Cleaning (missing values check, duplicate removal, data type check)

✔ Data Exploration (head, tail, sample, shape, info, statistical summary)

✔ Exploratory Data Analysis (histograms, count plots, box plots, scatter plots, pair plot, correlation heatmap)

✔ Feature Engineering (`Car_Age`)

✔ Label Encoding (`Fuel_Type`, `Seller_Type`, `Transmission`)

✔ Feature Selection

✔ Train-Test Split (80/20)

✔ Multiple Regression Models (Linear Regression, Decision Tree, Random Forest)

✔ Model Evaluation (MAE, MSE, RMSE, R²)

✔ 5-Fold Cross-Validation

✔ Feature Importance Analysis

✔ Actual vs Predicted Visualization

✔ Price Prediction for a new car

✔ Model Saving and Reload Verification (`joblib`)

---

## 🛠️ Technologies Used

| Category | Details |
|---|---|
| 🐍 **Language** | Python |
| 📚 **Data Libraries** | Pandas, NumPy |
| 📊 **Visualization Libraries** | Matplotlib, Seaborn |
| 🤖 **Machine Learning Library** | Scikit-learn (`LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, `LabelEncoder`, `train_test_split`, `KFold`, `cross_val_score`, metrics) |
| 💾 **Model Persistence** | Joblib |
| 🧰 **Standard Library** | `os`, `warnings`, `datetime` |
| 📓 **Notebook Platform** | Jupyter Notebook / Google Colab |

---

## 📂 Dataset Information

| Property | Details |
|---|---|
| **Dataset Name** | Vehicle Dataset from CarDekho (`car data.csv`) |
| **Dataset Source** | Kaggle |
| **Number of Records** | 301 rows originally → **299 rows** after removing 2 duplicate rows |
| **Number of Columns** | 9 original columns |
| **Target Variable** | `Selling_Price` (in lakhs) |
| **Missing Values** | None |

### 📋 Dataset Features

| Column | Description |
|---|---|
| `Car_Name` | Name / model of the car |
| `Year` | Year the car was manufactured |
| `Selling_Price` | 🎯 **Target**: price the car is sold at (in lakhs) |
| `Present_Price` | Current ex-showroom price of the same model when new (in lakhs) |
| `Kms_Driven` | Total kilometres driven |
| `Fuel_Type` | Petrol / Diesel / CNG |
| `Seller_Type` | Dealer or Individual |
| `Transmission` | Manual or Automatic |
| `Owner` | Number of previous owners |

### 📈 Statistical Summary (original 301 rows)

| Statistic | Year | Selling_Price | Present_Price | Kms_Driven | Owner |
|---|---|---|---|---|---|
| Mean | 2013.63 | 4.66 | 7.63 | 36,947.21 | 0.04 |
| Std | 2.89 | 5.08 | 8.64 | 38,886.88 | 0.25 |
| Min | 2003 | 0.10 | 0.32 | 500 | 0 |
| Median | 2014 | 3.60 | 6.40 | 32,000 | 0 |
| Max | 2018 | 35.00 | 92.60 | 500,000 | 3 |

---

## 📊 Exploratory Data Analysis

Every visualization in the notebook is followed by a short interpretation. Summary:

| # | Visualization | What it shows |
|---|---|---|
| 1 | 💰 **Selling Price Distribution** (histogram + KDE, with mean and median lines) | The distribution is right-skewed. Most cars sell for roughly 1–8 lakhs, and a few expensive cars create a long tail. The mean is higher than the median. |
| 2 | ⛽ **Fuel Type Count Plot** | Petrol cars are the large majority (~240), followed by Diesel (~58). CNG has only 2 cars. |
| 3 | ⚙️ **Transmission Count Plot** | Manual cars dominate. Automatic cars are a small minority. |
| 4 | 🧑‍💼 **Seller Type Count Plot** | There are more Dealer listings than Individual ones, but both are well represented. |
| 5 | 👤 **Owner Count Plot** | Almost all cars (~288) are first-owner. Only about 10 have 1 previous owner and 1 car has 3, so `Owner` carries little signal. |
| 6 | 📅 **Year Distribution** | Most cars are from roughly 2010–2017, peaking in 2015, with only one 2018 car. Cars before 2007 are rare. |
| 7 | 🏷️ **Present Price Distribution** | Strongly right-skewed: most models cost under ~15 lakhs when new, and a few luxury models cost much more. |
| 8 | 🛣️ **Kilometres Driven Distribution** | Most cars have been driven under about 60,000 km. One extreme outlier (500,000 km) is kept, since tree-based models are robust to outliers and the dataset is small. |
| 9 | 📦 **Box Plots** (price by Fuel Type, Transmission, Seller Type) | Diesel cars have a higher median price than Petrol, and CNG sits at the low end. Automatic cars sell for much more than Manual. Dealers usually fetch higher prices than Individuals. |
| 10 | 🔵 **Scatter Plots** (Present Price, Kms Driven, Year vs Selling Price) | Present Price shows a strong positive linear trend with Selling Price. Kms Driven shows no clear linear pattern. Newer cars tend to sell for more. |
| 11 | 🔗 **Pair Plot** (coloured by Fuel Type) | `Selling_Price` and `Present_Price` form a tight upward line, `Year` shows a mild positive relationship, and `Kms_Driven` shows almost none. |
| 12 | 🔥 **Correlation Heatmap** | `Present_Price` is strongly correlated with the target (0.876), `Year` weakly (0.234), `Kms_Driven` almost not at all (0.029), and `Owner` is weakly negative (-0.088). |

---

## 🤖 Machine Learning Models

Three regression models were trained on the same 80/20 split (`random_state=42`):

| Model | How it works | Strength | Weakness | Configuration |
|---|---|---|---|---|
| 📈 **Linear Regression** | Fits a weighted-sum straight-line relationship | Simple, fast, interpretable | Cannot capture complex non-linear patterns | Default |
| 🌳 **Decision Tree Regressor** | Splits the data with a series of yes/no questions | Captures non-linear patterns | Easily overfits | `random_state=42` |
| 🌲 **Random Forest Regressor** | Averages many decision trees trained on random subsets | Robust, reduces overfitting | Slower, less interpretable | `n_estimators=200`, `random_state=42`, `n_jobs=-1` |

### 📊 Model Comparison (Test Set, 60 rows)

| Model | MAE | MSE | RMSE | R² Score |
|---|---|---|---|---|
| 🥇 **Decision Tree** | **1.0783** | **4.1696** | **2.0419** | **0.8382** |
| 🥈 Linear Regression | 1.5411 | 6.6731 | 2.5832 | 0.7411 |
| 🥉 Random Forest | 1.4619 | 11.9916 | 3.4629 | 0.5347 |

> 🏆 **Best model on the test split (by R²): Decision Tree.**

### 🔁 5-Fold Cross-Validation (`KFold`, `shuffle=True`, `random_state=42`)

| Model | Mean R² | Std R² | Mean MAE |
|---|---|---|---|
| 🥇 **Decision Tree** | **0.9188** | 0.0423 | **0.7608** |
| 🥈 Linear Regression | 0.8475 | 0.0578 | 1.2373 |
| 🥉 Random Forest | 0.8400 | 0.1920 | 0.8112 |

**Interpretation from the notebook:**
- The Decision Tree ranks first on both the single test split and cross-validation.
- Random Forest has the lowest R² on the test split. A few unusual cars (very high `Present_Price` but very low `Selling_Price`) receive large errors, and MSE, RMSE and R² penalize large errors heavily. Its MAE (1.4619) is lower than Linear Regression's (1.5411), so it does better on typical cars.
- Random Forest is unstable across folds (R² standard deviation ≈ 0.19). With only ~300 rows, the results should be treated cautiously.
- The Random Forest was still used for feature importance, the Actual vs Predicted plot, the new-car prediction, and the saved model.

---

## 📏 Evaluation Metrics

| Metric | Meaning | Better is... |
|---|---|---|
| **MAE** (Mean Absolute Error) | Average size of the prediction error, in lakhs | Lower ⬇️ |
| **MSE** (Mean Squared Error) | Average of squared errors. It punishes large mistakes more. | Lower ⬇️ |
| **RMSE** (Root Mean Squared Error) | Square root of MSE, in the same unit as the price | Lower ⬇️ |
| **R² Score** | Share of the price variation the model explains (1.0 = perfect) | Higher ⬆️ |

### 📋 Actual Results (Test Set)

| Model | MAE | MSE | RMSE | R² Score |
|---|---|---|---|---|
| Decision Tree | 1.0783 | 4.1696 | 2.0419 | 0.8382 |
| Linear Regression | 1.5411 | 6.6731 | 2.5832 | 0.7411 |
| Random Forest | 1.4619 | 11.9916 | 3.4629 | 0.5347 |

Errors (MAE, RMSE) are in **lakhs of rupees**.

---

## 🛠️ Feature Engineering

| Step | Description |
|---|---|
| 🕰️ **Created `Car_Age`** | `Car_Age = Current Year − Manufacturing Year`. The current year is obtained automatically with `datetime.now().year` (2026 when the notebook was run). A "5-year-old car" is more meaningful to a model than "a 2017 car". |
| 🗑️ **Dropped `Year`** | `Car_Age` carries the same information, so keeping both would create perfectly correlated, redundant features (multicollinearity). |
| 👯 **Removed duplicates** | 2 duplicate rows were dropped (301 → 299 rows). |
| 🔤 **Label Encoding** | `Fuel_Type`, `Seller_Type` and `Transmission` were converted to integers with `LabelEncoder`. Categories are numbered alphabetically (mappings below). |
| 🚫 **Dropped `Car_Name`** | It has close to 100 unique values, most appearing once or twice, which would cause the model to memorize names (overfitting). Its useful information is already captured by `Present_Price` and other features. |

**Label encoding mappings:**

| Column | Mapping |
|---|---|
| `Fuel_Type` | CNG → 0, Diesel → 1, Petrol → 2 |
| `Seller_Type` | Dealer → 0, Individual → 1 |
| `Transmission` | Automatic → 0, Manual → 1 |

**Final feature set (7 features):** `Present_Price`, `Kms_Driven`, `Fuel_Type`, `Seller_Type`, `Transmission`, `Owner`, `Car_Age`

> 📝 The notebook notes that Label Encoding implies an order that does not truly exist for nominal categories, which can mislead linear models. It works well with tree-based models, and One-Hot Encoding is suggested as a future alternative.

### 🌟 Random Forest Feature Importance

| Rank | Feature | Importance |
|---|---|---|
| 1 | `Present_Price` | 0.9058 |
| 2 | `Car_Age` | 0.0706 |
| 3 | `Kms_Driven` | 0.0138 |
| 4 | `Transmission` | 0.0060 |
| 5 | `Seller_Type` | 0.0023 |
| 6 | `Fuel_Type` | 0.0015 |
| 7 | `Owner` | 0.0000 |

💡 To estimate a used car's price, the two most important inputs are how expensive it was when new and how old it is.

---

## 🔄 Project Workflow

1. **Define the problem** and objectives (predict used-car selling price).
2. **Import libraries** (Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib).
3. **Load the dataset** (`car data.csv`, 301 rows × 9 columns).
4. **Inspect the data** (head, tail, random sample, shape, info, statistical summary).
5. **Clean the data** (check missing values, remove 2 duplicates, verify data types).
6. **Perform EDA** (histograms, count plots, box plots, scatter plots, pair plot, correlation heatmap).
7. **Engineer features** (create `Car_Age`, drop `Year`).
8. **Encode categorical variables** (Label Encoding on 3 columns).
9. **Select features** (drop `Car_Name` and the target from `X`).
10. **Split the data** (80% train / 20% test, `random_state=42`).
11. **Train models** (Linear Regression, Decision Tree, Random Forest).
12. **Evaluate models** (MAE, MSE, RMSE, R²) and visualize the comparison.
13. **Cross-validate** with 5-fold CV for a fairer comparison.
14. **Analyze feature importance** (Random Forest).
15. **Plot Actual vs Predicted** prices (Random Forest).
16. **Predict the price of a new sample car.**
17. **Save the model and encoders** with `joblib` and verify the reloaded model.

---

## 📁 Folder Structure

```
Car-Price-Prediction/
│
├── 📓 Car_Price_Prediction.ipynb     # Main notebook (full workflow)
├── 📄 car data.csv                   # CarDekho dataset (from Kaggle)
├── 📄 requirements.txt               # Python dependencies
├── 📄 README.md                      # Project documentation
├── 📄 LICENSE                        # MIT License
│
├── 🤖 random_forest_model.pkl        # Saved Random Forest model (generated by the notebook)
├── 🔤 label_encoders.pkl             # Saved Label Encoders (generated by the notebook)
│
└── 🖼️ images/                        # Screenshots used in this README
    ├── dataset_preview.png
    ├── correlation_heatmap.png
    ├── distribution_plot.png
    ├── feature_importance.png
    └── actual_vs_predicted.png
```

---

## ⚙️ Installation

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/Car-Price-Prediction.git
cd Car-Price-Prediction
```

**2. (Optional) Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

**3. Install the dependencies**
```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

### 💻 Option A: Run locally with Jupyter

1. Make sure `car data.csv` is in the **same folder** as the notebook.
2. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
3. Open `Car_Price_Prediction.ipynb`.
4. Click **Kernel → Restart & Run All**.
5. After the run, `random_forest_model.pkl` and `label_encoders.pkl` are created in the same folder.

### ☁️ Option B: Run in Google Colab

1. Upload `Car_Price_Prediction.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Click **Runtime → Run all**.
3. When the notebook asks, upload `car data.csv` using the upload button (or place it in the Files panel).
4. The notebook downloads the saved model files to your computer at the end.

### 🔮 Using the saved model

```python
import joblib
import pandas as pd
from datetime import datetime

model = joblib.load("random_forest_model.pkl")
encoders = joblib.load("label_encoders.pkl")

new_car = pd.DataFrame([{
    "Present_Price": 9.85,
    "Kms_Driven": 25000,
    "Fuel_Type": encoders["Fuel_Type"].transform(["Petrol"])[0],
    "Seller_Type": encoders["Seller_Type"].transform(["Dealer"])[0],
    "Transmission": encoders["Transmission"].transform(["Manual"])[0],
    "Owner": 0,
    "Car_Age": datetime.now().year - 2017,
}])

print(f"Predicted Selling Price: {model.predict(new_car)[0]:.2f} lakhs")
```

---

## 🏁 Results

| Highlight | Result |
|---|---|
| 🏆 Best model on the test split | **Decision Tree**: R² = 0.8382, MAE = 1.0783, RMSE = 2.0419 |
| 🔁 Best model in 5-fold cross-validation | **Decision Tree**: Mean R² = 0.9188, Mean MAE = 0.7608 |
| 📈 Linear Regression | Solid baseline: R² = 0.7411 on the test split |
| 🌲 Random Forest | R² = 0.5347 on the test split, pulled down by a few anomalous cars. Unstable across CV folds (Std R² ≈ 0.19). |
| 🌟 Most important features | `Present_Price` (≈ 90.6%) and `Car_Age` (≈ 7.1%) |
| ⚠️ Weakness | Least reliable for rare, high-priced cars because the dataset contains few of them |

### 🔮 Sample Prediction (Random Forest)

| Input | Value |
|---|---|
| Manufacturing year | 2017 (Car_Age = 9) |
| Present (showroom) price | 9.85 lakhs |
| Kms driven | 25,000 |
| Fuel / Seller / Transmission | Petrol / Dealer / Manual |
| Previous owners | 0 |

**➡️ Predicted Selling Price: 7.91 lakhs (≈ ₹790,975), about 80% of the showroom price.**

The saved model was reloaded and gave the same prediction (7.91 lakhs).

---

## 🚀 Future Improvements

| Idea | Why it would help |
|---|---|
| ⚡ **XGBoost** | A gradient-boosting algorithm that often beats Random Forest on tabular data |
| 💡 **LightGBM** | A fast boosting library that handles larger datasets efficiently |
| 🎛️ **Hyperparameter Tuning** | Use `GridSearchCV` / `RandomizedSearchCV` to tune tree depth, number of trees, etc. |
| 🔁 **More Cross-Validation** | Cross-validation showed results vary by split, so rely on it for final model selection |
| 🧮 **One-Hot Encoding** | A better way to encode nominal categories, especially for linear models |
| 📈 **Log-transform the target** | Reduces the effect of the skewed price distribution |
| 🧹 **Investigate anomalies** | A few cars with very high `Present_Price` but very low `Selling_Price` hurt the Random Forest's test score |
| 🌐 **Streamlit Deployment** | Build an interactive web app where users enter car details and see the predicted price |
| 🔌 **Flask API** | Serve the saved model as a REST API for other applications |
| 📊 **More data & features** | Add car condition, city, brand and accident history for better accuracy |

---

## 🖼️ Screenshots

### 📋 Dataset Preview
![Dataset Preview](images/dataset_preview.png)

### 🔥 Correlation Heatmap
![Correlation Heatmap](images/correlation_heatmap.png)

### 📈 Distribution Plot
![Distribution Plot](images/distribution_plot.png)

### 🌟 Feature Importance
![Feature Importance](images/feature_importance.png)

### 🎯 Actual vs Predicted
![Actual vs Predicted](images/actual_vs_predicted.png)

---

## 📦 Requirements

Contents of `requirements.txt`:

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

This project is licensed under the **MIT License**.

```
MIT License

Copyright (c) 2026 Prarthona Biswas Puja

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 👩‍💻 Author

**Prarthona Biswas Puja**

🎓 Software Engineering Student

📊 CodeAlpha Data Science Intern

- 🐙 **GitHub:**https://github.com/prarthona540
- 💼 **LinkedIn:**www.linkedin.com/in/prarthona-biswas-a601a3359

---

## 🙏 Acknowledgements

- 🎓 **CodeAlpha Data Science Internship** for the project opportunity and guidance
- 🤖 **[Scikit-learn](https://scikit-learn.org/)** for the machine learning algorithms and metrics
- 🐼 **[Pandas](https://pandas.pydata.org/)** for data manipulation and analysis
- 🔢 **[NumPy](https://numpy.org/)** for numerical computing
- 📊 **[Matplotlib](https://matplotlib.org/)** for data visualization
- 🎨 **[Seaborn](https://seaborn.pydata.org/)** for statistical visualization
- 🚗 **CarDekho Vehicle Dataset** on Kaggle

---

<div align="center">

⭐ If you found this project helpful, please consider giving it a star! ⭐

</div>
