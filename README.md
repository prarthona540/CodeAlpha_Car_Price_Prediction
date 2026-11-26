<div align="center">

# 🚗 Car Price Prediction using Machine Learning

### *What is a used car really worth? An end-to-end regression pipeline, from raw CarDekho listings to a saved, reusable model.*

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**CodeAlpha Data Science Internship · Task 3**

</div>

---

## ⚡ At a Glance

| 📦 Records | 🧩 Final Features | 🤖 Models Compared | 🏆 Best Test R² | 🔁 Best 5-Fold Mean R² |
|:---:|:---:|:---:|:---:|:---:|
| **301** (299 after cleaning) | **7** | **3** | **0.8382** (Decision Tree) | **0.9188** (Decision Tree) |

---

## 📑 Table of Contents

- [📖 Project Overview](#-project-overview)
- [🎯 Project Objectives](#-project-objectives)
- [✨ Features](#-features)
- [🧰 Technologies Used](#-technologies-used)
- [🗂️ Dataset Information](#️-dataset-information)
- [📊 Exploratory Data Analysis](#-exploratory-data-analysis)
- [🛠️ Feature Engineering](#️-feature-engineering)
- [🤖 Machine Learning Models](#-machine-learning-models)
- [📏 Evaluation Metrics](#-evaluation-metrics)
- [🔄 Project Workflow](#-project-workflow)
- [📁 Folder Structure](#-folder-structure)
- [⚙️ Installation](#️-installation)
- [▶️ How to Run](#️-how-to-run)
- [🏁 Results](#-results)
- [🔮 Using the Saved Model](#-using-the-saved-model)
- [🚀 Future Improvements](#-future-improvements)
- [🖼️ Screenshots](#️-screenshots)
- [📦 Requirements](#-requirements)
- [📜 License](#-license)
- [👩‍💻 Author](#-author)
- [🙏 Acknowledgements](#-acknowledgements)

---

## 📖 Project Overview

Buying or selling a used car is hard because its *fair price* depends on many factors at once: how old it is, how far it has been driven, which fuel it uses, who is selling it, and how expensive it was when new. Sellers often under-price or over-price their cars, and buyers cannot easily tell whether a deal is good.

This project builds a **machine learning regression pipeline that predicts the selling price of a used car** from its characteristics. It uses the **Vehicle Dataset from CarDekho** and compares three models (Linear Regression, Decision Tree and Random Forest) using four error metrics and 5-fold cross-validation.

### 💡 Why it matters

A transparent, data-driven price estimate reduces guesswork for both sides of a used-car transaction and shows which factors actually drive resale value.

### 🌍 Real-World Applications

| Application | How this project helps |
|---|---|
| 🏪 Used-car marketplaces (CarDekho, OLX, Cars24) | Suggest a fair listing price automatically |
| 🏦 Banks & insurance companies | Estimate the current value of a vehicle for loans or claims |
| 🚘 Car dealerships | Decide how much to pay when buying a trade-in car |
| 🧑‍💼 Individual buyers & sellers | Check whether an asking price is reasonable |
| 📈 Market analysts | Understand which factors drive used-car prices |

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

| | Feature | Details |
|:---:|---|---|
| ✅ | **Data Loading** | Auto-detects `car data.csv` / `car_data.csv`; Colab upload fallback |
| ✅ | **Data Cleaning** | Missing-value check, duplicate removal (2 rows), data-type validation |
| ✅ | **Data Exploration** | `head`, `tail`, random sample, `info`, statistical summary |
| ✅ | **Rich Visualization** | Histograms, count plots, box plots, scatter plots, pair plot, correlation heatmap |
| ✅ | **Feature Engineering** | `Car_Age` created; redundant `Year` removed |
| ✅ | **Label Encoding** | `Fuel_Type`, `Seller_Type`, `Transmission` |
| ✅ | **Feature Selection** | `Car_Name` dropped to avoid memorization |
| ✅ |
