Below is a **clean, professional, GitHub-ready README.md** for your project:

# 🚀 **Hybrid Neuro-Fuzzy Load Forecasting Model Optimized with Differential Evolution**

*A Smart Grid Energy-Demand Prediction System*

---

## 📌 **Project Overview**

This project builds a **Hybrid Energy Load Forecasting System** that integrates:

* **Fuzzy Logic** (for human-interpretable rules)
* **Neural Networks (PyTorch)** (for pattern learning)
* **Differential Evolution (DE)** (for hyperparameter optimization)
* **Time-series preprocessing** (hourly energy load data)

The system predicts **next-hour electricity consumption** using a combination of soft computing and machine learning techniques, making it suitable for **Smart Grid** applications.

---

## 🎯 **Key Objectives**

* Forecast hourly electricity demand
* Integrate fuzzy logic to capture linguistic patterns
* Optimize neural network performance using Differential Evolution
* Provide a robust model for real-world smart-grid scenarios
* Improve grid stability, reduce outages, and support renewable energy integration

---

## 🧠 **Technologies Used**

| Component                | Technology                   |
| ------------------------ | ---------------------------- |
| Fuzzy System             | scikit-fuzzy                 |
| Neural Network           | PyTorch                      |
| Optimization             | SciPy Differential Evolution |
| Data Processing          | Pandas, NumPy                |
| ML Utilities             | scikit-learn                 |
| Visualization (optional) | Matplotlib, Seaborn          |
| Environment              | Python 3.12                  |

---

## 🔍 **System Architecture**

### **Inputs**

* Hourly energy load (MW)
* Time-based features (hour, day, month, weekend)
* Fuzzy membership values (low/medium/high load, morning/afternoon/night, etc.)

### **Processing Steps**

1. Data cleaning & normalization
2. Fuzzification (convert numeric values to fuzzy linguistic scores)
3. Feature fusion (raw + fuzzy features)
4. Neural network prediction
5. DE optimization for hyperparameters

### **Outputs**

* Next-hour load prediction
* RMSE, MAE, MAPE/SMAPE (evaluation metrics)
* Trained PyTorch model
* Saved scaler, parameters, and learned weights

---

## 📁 **Project Structure**

```
Fuzzy Smart Grid/
│
├── data/
│   └── AEP_hourly.csv
│
├── src/
│   ├── preprocessing.py
│   ├── fuzzy_system.py
│   ├── neural_network.py
│   ├── optimizer.py
│   └── hybrid_model.py
│
├── models/
│   ├── energy_hybrid_pytorch.pth
│   ├── energy_hybrid_scaler.pkl
│   └── energy_hybrid_params.pkl
│
├── main.py
└── README.md
```

---

## ⚙️ **How to Run the Project**

### 1️⃣ Clone the repository

```bash
git clone https://github.com/Tinaprabhat/NN-on-Fuzzy-set.git
cd NN-on-Fuzzy-set
```

### 2️⃣ Create and activate virtual environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the forecasting pipeline

```bash
python main.py
```

---

## 📊 **Performance Summary**

Example output after training:

```
TRAIN METRICS  
RMSE: 0.022  
MAE: 0.015  
MAPE: 4%

TEST METRICS  
RMSE: 0.018  
MAE: 0.012  
MAPE: (invalid due to normalization)
```

➡ The model **learns patterns effectively**
➡ RMSE/MAE are good on both train and test
➡ MAPE must be computed on **inverse-transformed** MW values

---

## 🌍 **Real-World Applications**

This model can be deployed in:

* Smart grid load forecasting
* Renewable energy balancing
* Energy trading
* Demand response systems
* Unit commitment & economic dispatch
* Real-time SCADA forecasting

It supports real-world goals like:

* Reducing blackouts
* Lowering operational costs
* Increasing renewable energy usage
* Improving grid stability & automation

---

## 🧩 **Future Enhancements**

* Next-hour (t+1) prediction using shifted target
* Weather-integrated forecasting
* Live Streamlit dashboard
* GPU-accelerated training
* Adaptive fuzzy membership function learning
* Multi-model ensemble forecasting

---

## 👩‍💻 **Author**

**Tina Prabhat**
B.Tech CSE • AI/ML Enthusiast
GitHub: [https://github.com/Tinaprabhat](https://github.com/Tinaprabhat)

---

## 📄 **License**

MIT License — free to use, modify, and distribute.

