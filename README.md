# Monitoring a Financial Fraud Detection Model

![Fraud detection image](workspace/cover_image.jpg)

## Project Overview

Banks are constantly battling fraudulent activities using machine learning models. However, the accuracy of these models can degrade over time as data patterns shift—a phenomenon known as **data drift** or **concept drift**. 

This project focuses on monitoring a fraud detection model for **Poundbank**, a fictional bank in London. Using the `nannyml` library, we analyze a reference dataset (historical test data) and an analysis dataset (production data) to identify performance degradation and the underlying causes of model failure.

## Key Tasks & Analysis

1.  **Performance Monitoring**: 
    - Estimated the model's performance using the **CBPE (Confidence-Based Performance Estimation)** algorithm.
    - Calculated the **realized performance** (actual accuracy) on production data.
    - Identified months where both estimated and realized performance showed significant alerts (April, May, and June 2019).

2.  **Drift Detection**:
    - Performed **Univariate Drift Analysis** on key features: `time_since_login_min`, `transaction_amount`, `transaction_type`, `is_first_transaction`, and `user_tenure_months`.
    - Used a **Correlation Ranker** to determine which drifting features most strongly correlated with the model's performance drop. 
    - Found that `time_since_login_min` had the strongest correlation with performance degradation.

3.  **Statistical Deep Dive**:
    - Analyzed monthly average transaction amounts using the `SummaryStatsAvgCalculator`.
    - Detected a significant alert in the average transaction amount (reaching ~£3069.82).

## Insights & Observations

The analysis revealed specific behavioral changes in fraudulent activities during the second quarter of 2019:
- **Change in Timing**: Transactions occurring within one minute of logging in completely vanished, suggesting fraudsters are waiting longer to avoid immediate "fast-action" triggers.
- **Change in Volume/Value**: Fraudsters moved from multiple small transactions to fewer, larger transfers, causing an increase in the average transaction value.

## Dataset Description

The project uses two primary CSV files:
- `reference.csv`: Historical data used to train/test the model and establish a baseline.
- `analysis.csv`: Production data from the "live" environment used for monitoring.

### Data Columns
| Column | Description |
| :--- | :--- |
| `timestamp` | Date of the transaction. |
| `time_since_login_min` | Time since the user logged in to the app. |
| `transaction_amount` | The amount of Pounds (£) sent. |
| `transaction_type` | Type: `CASH-OUT`, `PAYMENT`, `CASH-IN`, `TRANSFER`. |
| `is_first_transaction` | Binary indicator (1 = first transaction). |
| `user_tenure_months` | Months since the account was created. |
| `is_fraud` | Ground truth label (1 = fraud). |
| `predicted_fraud_proba` | Model's estimated probability of fraud. |
| `predicted_fraud` | Model's final classification (0 or 1). |

## Requirements

- Python 3.x
- `pandas`
- `nannyml`
- `plotly` (for visualizations)

## Usage

1.  Ensure `nannyml` is installed:
    ```bash
    pip install nannyml
    ```
2.  Open and run the `workspace/notebook.ipynb` to view the full analysis, performance plots, and drift results.
