# 🚗 Car Price Prediction

**Which features drive a car's price? A regression model built from scratch in NumPy that predicts the price of unseen cars within 12% on average (R² = 0.89).**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)

![Actual vs predicted](charts/4_actual_vs_predicted.png)

## 🎯 Business problem
A carmaker entering a new market wants to know **which factors drive car prices** so it can design and price its models competitively. The data covers 205 cars, each described by 25 features: size, engine, fuel, body type and brand.

## 📊 Results (20% hold-out test set: 41 cars the model never saw)

| Model | R² | RMSE | Avg error (MAE) | Avg % error |
|---|---|---|---|---|
| Baseline (always predict the average) | 0.00 | $5,721 | $4,623 | 44.4% |
| Simple linear (engine size only) | 0.59 | $3,654 | $2,773 | 23.6% |
| Multiple linear (top 5 features) | 0.84 | $2,297 | $1,735 | 14.5% |
| **Ridge regression, all features** | **0.89** | **$1,882** | **$1,373** | **11.9%** |

The ridge penalty (α = 3) was chosen by **5-fold cross-validation on the training data only** (CV R² = 0.93), so the test set stayed untouched.

![Model comparison](charts/5_model_comparison.png)

## 💡 Key insights
1. **Size and power set the price.** Engine size (r = 0.87), curb weight (0.84), horsepower (0.81) and car width (0.76) are the strongest drivers.
2. **Fuel efficiency moves the other way.** Highway mpg (r = −0.70) falls as price rises, because expensive cars have bigger engines.
3. **Brand adds a premium on top of the specs.** Median prices range from $6.3K (Chevrolet) to $35.6K (Jaguar). BMW carries a premium even after controlling for size and power.
4. **Body style matters:** hatchbacks and sedans are priced below convertibles with similar specs.

**Recommendation for the carmaker:** compete on engine size, weight and horsepower, the features buyers pay for. In the economy segment, price against Chevrolet, Honda and Dodge.

![Correlation](charts/2_correlation.png)
![Brand prices](charts/3_brand_price.png)

## 🛠️ Approach
1. **Cleaning:** extracted the brand from `CarName` and fixed misspellings in the raw data (`maxda`, `porcshce`, `toyouta`, `vokswagen`, `vw`), reducing 27 brands to 22. Converted text counts (`"four"`) to numbers.
2. **EDA:** price distribution, correlations and brand comparison. Price is right-skewed, so the model predicts **log(price)** and converts back to dollars for scoring.
3. **Features:** 15 numeric features plus one-hot encoded fuel type, aspiration, body type, drive wheel, engine location and brand.
4. **Models written from scratch:** standardisation, closed-form least squares and ridge regression `w = (XᵀX + αI)⁻¹Xᵀy`, k-fold cross-validation, and the R², RMSE, MAE and MAPE metrics, all in NumPy.
5. **Evaluation:** a fixed random 80/20 split (seed 42), compared against a naive baseline.

![Price distribution](charts/1_price_distribution.png)

## ▶️ Run it
```bash
pip install pandas numpy matplotlib
python car_price_model.py
```

## 📂 Structure
```
├── data/CarPrice_Assignment.csv   205 cars × 26 columns
├── car_price_model.py             Cleaning, EDA, models, evaluation, charts
└── charts/                        Generated charts
```

---
👤 **Arunoday**: MCA + MBA (IIT) · [GitHub](https://github.com/arunodaysingh281-commits)
