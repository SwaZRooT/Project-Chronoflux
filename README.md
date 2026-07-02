# ⏱️ Project Chronoflux

**Author:** Swasthik Vinay Pamadi  
**Track:** Machine Learning - Behaviour-Driven Segmentation  

## Overview
Traditional RFM (Recency, Frequency, Monetary) segmentation is fundamentally flawed for modern loyalty programs. It relies on arbitrary, static thresholds that act only as a rear-view mirror, alerting teams to churn *after* it has happened. 

**Project Chronoflux** tackles this challenge by replacing static RFM with a dynamic, behavior-driven machine learning pipeline. The core challenge of this project is mastering **Point-in-Time (PIT) correctness**—building a dynamic system architecture that can "time travel" to any historical observation date while rigorously masking future events from the calculation pipeline to prevent data leakage.

## System Architecture & Python Stack
This project relies on a highly modular Python stack to deliver a functional MVP:
*   **Data Processing:** `pandas`, `numpy`
*   **Machine Learning:** `scikit-learn` (K-Means), `xgboost` (Classifier)
*   **Front-End UI:** `streamlit`

### Core Components
1.  **Unsupervised Behavioral Clustering:** Engineers 14-day time-windowed behavioral features (handling extreme outliers like Black Friday via anomaly-smoothing) and feeds them into a K-Means clustering algorithm to discover organic, loyalty-native states (e.g., "High-Value Sleepers", "Steady Scrollers").
2.  **Transition Prediction Modeling:** Treats daily user states as sequential data. It uses Markov Chains to calculate baseline transition probabilities and layers an XGBoost classifier to generate localized churn-risk scores.
3.  **Edge Case Routing:** Implements introductory routing logic to place new users (zero behavioral history) into a temporary "Discovery" segment for 14 days, preventing null errors in the clustering pipeline.
4.  **The "Time Machine" UI:** A Streamlit dashboard that implements strict PIT logic, allowing users to select an observation date and view historical states and churn risks without data leakage.

## How to Run Locally
Ensure you have Python installed, then clone the repository and run the following commands:

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
2. **Launch the Time Machine Dashboard:**
   ```bash
   streamlit run app.py
