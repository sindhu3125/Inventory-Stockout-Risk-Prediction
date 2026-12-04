# 📦 Stockout Inventory Risk Prediction

### 🤖 Machine Learning | XGBoost | Python | Streamlit

## 📌 Project Overview

Inventory stockouts occur when products are unavailable to meet customer demand, leading to lost sales, customer dissatisfaction, and operational challenges.

This project uses Machine Learning classification algorithms to predict whether a product is likely to go out of stock based on historical inventory, sales, and supplier-related data. The goal is to help businesses identify stockout risks in advance and make better inventory planning decisions.

## 🎯 Objectives

- 📊 Analyze historical inventory and sales data to identify stockout patterns.
- 🔍 Select the most relevant features influencing stockout risk.
- 🤖 Experiment with multiple classification algorithms and identify the best-performing model.
- 📦 Predict whether a product is likely to experience a stockout.
- 📈 Support proactive inventory planning and reduce stock shortages.

## 📂 Dataset

- 📥 **Source:** Kaggle
- 📋 Original Features: 23
- 🎯 Selected Features: 10
- 🏷️ Target Variable: `went_on_backorder`

The selected features include inventory levels, lead time, sales history, supplier performance, and purchasing-related indicators.

## 🛠️ Technologies Used

- 🐍 Python
- 🧮 Pandas & NumPy
- 📊 Matplotlib & Seaborn
- 🧠 Scikit-learn
- 🚀 XGBoost
- 🎨 Streamlit
- 💾 Joblib

## ⚙️ Project Workflow

1. 📥 Data Collection – Collected inventory data from Kaggle.
2. 🧹 Data Cleaning – Handled missing values, duplicates, and preprocessing.
3. 🔍 Feature Selection – Reduced the original 23 features to 10 relevant features.
4. ✂️ Data Splitting – Split the dataset into training and testing sets.
5. 🤖 Model Training – Trained and evaluated multiple classification algorithms.
6. 🏆 Model Selection – Selected XGBoost based on its performance.
7. 📊 Model Evaluation – Evaluated using Accuracy, Precision, Recall, and Log Loss.
8. 🌐 Deployment – Integrated the trained model into a Streamlit web application.

## 🏆 Best Performing Model

**XGBoost Classifier**

📈 Evaluation Metrics:

- Accuracy: Add your score
- Precision: Add your score
- Recall: Add your score
- Log Loss: Add your score

## 🌐 Web Application Features

- 🔮 Predict stockout risk using product-related inputs.
- 📊 Interactive dashboard displaying prediction statistics.
- 📈 Visualizations of stockout and non-stockout predictions.
- 🗂️ Prediction history tracking.
- 📥 Download prediction history as a CSV file.
- 💡 User-friendly interface built with Streamlit.

## 🚀 Run the Project Locally

### 1️⃣ Clone the Repository

```bash
git clone <your-github-repository-link>
cd <your-project-folder>
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run the Streamlit Application

```bash
streamlit run app.py
```

## 💡 Project Outcome

This project demonstrates how Machine Learning can be used to identify potential inventory stockout risks in advance. By predicting product availability risks, businesses can improve inventory planning, reduce stock shortages, and make data-driven decisions.

## 👩‍💻 Developed By

**Sindhu**  
B.Tech – Computer Science and Engineering (AI & ML)

⭐ If you find this project useful, feel free to star the repository!
