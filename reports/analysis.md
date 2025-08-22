# Fraud Detection Analysis Report

### Key Design Decisions
- **Imbalanced Data (0.2%)**  
  - Algorithmic handling: `class_weight="balanced"` for LR/RF, `scale_pos_weight` for XGBoost  
  - Resampling: **SMOTE** applied after preprocessing in an imbalanced-learn pipeline  

- **Metrics**  
  - Used **PR-AUC** as main metric (suited for imbalanced datasets)  
  - Selected thresholds by minimizing **business cost = 5×FP + FN**, since false positives are costlier  

- **Model Comparison**  
  - Logistic Regression (L1/L2) → baseline, interpretable  
  - Random Forest → handles nonlinearities, feature interactions  
  - XGBoost → efficient boosting with imbalance scaling  

- **Final Model**  
  - Chosen based on **lowest business cost** on validation set  
  - Exported as a complete pipeline (`preprocessing + SMOTE + classifier`)  

- **Explainability**  
  - Used **SHAP** values  
  - Top 3 features identified as most influential for fraud detection  
  - Business priority: interpretability > marginal accuracy gain  

### Why Not Deep Learning?
- Tabular data with low fraud ratio → tree-based models outperform neural nets  
- Deep learning adds complexity, training cost, and hurts explainability  
- Business requirement: **explainability + cost-aware metrics > raw accuracy**
