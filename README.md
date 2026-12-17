# Customer Churn and Retention System

Predicting churn is only half the job. A retention team needs to know **who** to call, **why** that customer is likely to leave, **what** to offer them, and whether the campaign will **pay for itself**. This project covers all four.

Using the IBM Telco customer data (7,043 customers, 26.5% churn), it compares four models, explains every prediction with SHAP, segments customers by risk and value, recommends a next best action for each customer and estimates the money a targeted campaign would save.

## Results at a glance

| | |
|---|---|
| Test ROC AUC | **0.842** |
| Test PR AUC | **0.655** (a random model would score 0.265) |
| Top 20% riskiest customers | contain **49%** of all churners, **2.5x** the base rate |
| Calibration | predicted churn within **6 points** of the real rate in every risk decile |
| Targeted campaign | **$54.7k** net benefit on the test set, about **2x** better than contacting everyone |

All numbers come from a test set of 1,409 customers the model never saw during training or model selection.

## 1. Model comparison

Four models were compared with 5 fold cross validation on the training set only:

| Model | CV ROC AUC | CV PR AUC |
|---|---|---|
| Logistic Regression | 0.847 ± 0.012 | 0.661 |
| XGBoost | 0.845 ± 0.008 | 0.659 |
| Random Forest | 0.844 ± 0.009 | 0.656 |
| LightGBM | 0.842 ± 0.009 | 0.655 |

**An honest finding:** all four models are within 0.006 AUC of each other, which is inside the fold to fold noise. On this dataset a well regularised logistic regression is just as good as gradient boosting. I kept XGBoost as the production model because it matches the accuracy and allows exact TreeSHAP explanations for every customer, which the retention team needs. Logistic regression stays in the pipeline as the baseline (test ROC AUC 0.846).

No class reweighting is used, so predicted probabilities stay close to real churn rates. That matters because the business case multiplies them by money:

```mermaid
xychart-beta
    title "Calibration on the test set: predicted vs actual churn by risk decile"
    x-axis [D1, D2, D3, D4, D5, D6, D7, D8, D9, D10]
    y-axis "Churn rate" 0 --> 0.9
    line [0.008, 0.018, 0.037, 0.076, 0.133, 0.215, 0.333, 0.448, 0.586, 0.791]
    line [0.007, 0.035, 0.064, 0.057, 0.149, 0.243, 0.362, 0.426, 0.525, 0.787]
```

*The two lines are predicted and actual churn. They almost overlap.*

## 2. Why customers leave (SHAP)

Mean absolute SHAP value per feature. One hot columns are added back together, so each bar is a real business feature:

```mermaid
xychart-beta horizontal
    title "Top churn drivers (mean absolute SHAP)"
    x-axis [Contract, tenure, InternetService, OnlineSecurity, avg_monthly_spend, TechSupport, PaymentMethod, TotalCharges]
    y-axis "Mean absolute SHAP" 0 --> 0.8
    bar [0.779, 0.408, 0.246, 0.227, 0.187, 0.172, 0.164, 0.148]
```

Month to month contracts are by far the biggest driver, followed by short tenure, fibre internet, and having no online security or tech support. Every customer also gets their own top three reasons in `reports/customer_scores.csv`.

## 3. Segments

Customers are split by churn risk (high 60%+, medium 30% to 60%, low below 30%) and by value (above or below the median annual revenue):

| Segment | Customers | Predicted churn | Actual churn | Avg monthly charge |
|---|---|---|---|---|
| High risk, high value | 166 | 75% | 71% | $86 |
| High risk, standard value | 39 | 72% | 74% | $50 |
| Medium risk, high value | 212 | 44% | 43% | $88 |
| Medium risk, standard value | 119 | 42% | 40% | $42 |
| Low risk, high value | 327 | 11% | 13% | $92 |
| Low risk, standard value | 546 | 8% | 9% | $37 |

## 4. Next best action

Each customer's strongest churn reason that the business can act on is mapped to an offer:

| Churn driver | Action |
|---|---|
| Month to month contract | Offer a discounted 12 month contract |
| No tech support or online security | Free 3 month tech support and security add-on |
| Electronic check, no autopay | Small bill credit for switching to automatic payment |
| New customer (12 months or less) | Welcome call from the customer success team |
| Fibre plan or high monthly bill | Plan review: move to a better value fibre bundle |
| None of the above | Personal check-in call |

Example output for the riskiest customers in the test set:

| Customer | Contract | Tenure | Monthly | Churn probability | Top reasons | Action |
|---|---|---|---|---|---|---|
| 5178-LMXOP | Month to month | 1 | $95.10 | 94% | tenure, Contract, TotalCharges | Welcome call |
| 9248-OJYKK | Month to month | 1 | $76.45 | 91% | Contract, tenure, TotalCharges | Discounted 12 month contract |
| 9057-SIHCH | Month to month | 3 | $96.60 | 90% | Contract, tenure, avg_monthly_spend | Discounted 12 month contract |

## 5. Business impact

**Assumptions** (illustrative, set in [`config.yaml`](config.yaml)): a retention offer costs **$50**, it convinces **30%** of contacted churners to stay, and a saved customer is worth **12 months** of their bill. With these numbers, revenue at risk in the test set is $326.6k.

The model contacts a customer only when the expected gain is positive: churn probability × 30% × annual value > $50.

| Strategy | Customers contacted | Churners reached | Net benefit |
|---|---|---|---|
| Contact everyone | 1,409 | 374 (100%) | $27.5k |
| Random 20% | 281 | 78 (21%) | $6.7k |
| Top 20% by churn score | 281 | 185 (49%) | $37.2k |
| **Model: positive expected value** | **621** | **301 (80%)** | **$54.7k** |

```mermaid
xychart-beta
    title "Net benefit by contact strategy (thousand dollars)"
    x-axis ["Everyone", "Random 20%", "Top 20%", "Expected value"]
    y-axis "Net benefit ($k)" 0 --> 60
    bar [27.5, 6.7, 37.2, 54.7]
```

The expected value rule reaches 80% of churners while contacting fewer than half of the customers, and earns about twice as much as contacting everyone. If offers became more expensive or less effective, the rule automatically contacts fewer people.

## Project structure

```
customer-churn-retention/
├── pipeline.py            # runs everything end to end
├── config.yaml            # data settings and business assumptions
├── src/churn/
│   ├── data.py            # loading, cleaning, feature engineering
│   ├── model.py           # four candidate models, CV, ranking metrics
│   ├── explain.py         # SHAP grouped back to business features
│   └── retention.py       # segments, next best action, business impact
├── tests/test_churn.py    # unit tests
└── reports/               # metrics, model comparison, segments, impact, sample scores
```

## Run it yourself

```bash
pip install -r requirements.txt
python pipeline.py     # downloads the data on first run, about 15 seconds
pytest -q              # 7 unit tests
```

The full scored test set, with a reason and an action for every customer, is written to `reports/customer_scores.csv`.

## Limitations

* The business figures are assumptions for illustration. In a real company the offer cost and success rate would come from past campaigns or an A/B test.
* The data is a single snapshot, so there is no time based validation. With real data I would train on earlier months and test on later ones.
* Next best actions are rule based on top of SHAP. With campaign history, an uplift model could learn which offer actually changes each customer's decision.

## Data

IBM Telco Customer Churn sample data, from the [IBM telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) repository. The pipeline downloads it automatically.

## Author

**Syed Abdullah Quadri** · [LinkedIn](https://www.linkedin.com/in/syed-abdullah-080a1430b/)
