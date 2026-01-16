# Ride-Cancellation-Risk-Prediction-using-Machine-Learning
End-to-end machine learning system to predict ride cancellation risk at booking time and deploy it as an interactive Streamlit application.
- Predicts ride cancellation risk at booking time using machine learning.

##  Problem Overview
- Ride cancellations negatively impact customer experience, driver utilization, and platform revenue.

##  Modeling Approach
- Evaluated **Logistic Regression**, **Decision Tree**, and **XGBoost** models.
- **Logistic Regression selected** for realistic, stable, and interpretable performance over complex models.

##  Feature Engineering
- Applied categorical encoding, cyclic encoding for time features, and robust scaling.
- Used **Pipeline** and **ColumnTransformer** to ensure consistency and prevent data leakage.

##  Model Performance
- Achieved **ROC-AUC ≈ 0.81**.
- Reached **92% recall on cancelled rides**, prioritizing business-critical risk detection.

##  Deployment
- Deployed as an interactive **Streamlit application** for real-time probability-based prediction.

##  Key Takeaways
- Simpler models can be more trustworthy than complex models in real-world scenarios.
- Extremely high performance may indicate deterministic patterns rather than true generalization.

