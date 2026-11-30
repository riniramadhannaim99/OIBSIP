# Task 3: Car Price Prediction with Machine Learning

**Oasis Infobyte Internship Program, Data Science track**
Author: Rini Ramadhan Naim

## Objective
Build a regression model that predicts the price of a used car from its features (age, engine volume, mileage, brand, fuel type and more), compare two or more models with MAE, RMSE and R², and find out which features matter most for the price.

## Dataset
`car_price_prediction.csv` (Kaggle *Car Price Prediction Challenge*): 19,237 raw rows and 17 columns, 14,621 cars after cleaning.

| Column | Meaning |
|---|---|
| Price | **Target:** price of the car |
| Levy | A fee/tax amount attached to the car |
| Manufacturer, Model | Brand and model name |
| Prod. year | Year of production |
| Category | Body type (Jeep, Sedan, Hatchback ...) |
| Leather interior | Yes / No |
| Fuel type | Petrol, Diesel, Hybrid, CNG, LPG, Plug-in Hybrid, Hydrogen |
| Engine volume | Engine size in litres (some values include "Turbo") |
| Mileage | Distance driven, stored as text such as `186005 km` |
| Cylinders, Airbags | Number of cylinders and airbags |
| Gear box type, Drive wheels, Doors, Wheel, Color | Other car details |

## Approach
1. **Data cleaning**
    - Removed 3,512 duplicated rows (15,725 left)
    - `Levy` uses `-` for empty values, which hid **5,684 missing values**: added a `Levy missing` flag and filled with the median
    - `Mileage` (text with "km") and `Engine volume` (text with "Turbo") converted to numbers, with a new `Turbo` column
    - Grouped 2 rows with a Georgian manufacturer name as `OTHER`, and restored `Doors` values that Excel had turned into dates (`04-May`, `02-Mar`)
    - Removed 73 rows with fake mileage values (`2147483647`, `1111111111`, ...) above 1,000,000 km
    - Removed 1,031 rows with prices below 500 or above 100,000 (the maximum was 26 million)
2. **Feature engineering:** `Car age` = newest production year (2020) minus `Prod. year`
3. **Exploratory data analysis:** price distribution, price by fuel type, price against car age
4. **Encoding:** dropped `Model` (1,531 values) and `Prod. year`, one-hot encoded the other text columns (109 features)
5. **Correlation analysis:** heatmap and the 10 features most correlated with price
6. **Train/test split:** 80/20 (11,696 and 2,925 cars)
7. **Models:** Linear Regression (baseline), Random Forest and Gradient Boosting with early stopping
8. **Evaluation:** MAE, RMSE and R² on the test set, plus train R² to detect overfitting
9. **Feature importance** from the Random Forest

## Results

| Model | MAE | RMSE | Test R² | Train R² |
|---|---|---|---|---|
| Linear Regression (baseline) | 7,829 | 11,104 | 0.468 | 0.457 |
| Random Forest | 4,434 | 7,349 | 0.767 | 0.965 |
| Gradient Boosting (early stopping) | 4,564 | 7,246 | 0.773 | 0.864 |

![Predicted vs actual price](predicted_vs_actual.png)

![Top 15 feature importances](feature_importance.png)

## Key findings
- **Car age is by far the most important feature** (about 0.27), more than twice the next ones: engine volume, airbags and mileage.
- The Random Forest explains about 77% of the variation in price, with an average error of about 4,430 (roughly 24% of the average price of 18,836).
- Linear Regression is too simple for this data: price does not fall in a straight line with age and mileage. It under-predicts expensive cars and even predicts **negative prices** for 72 of the 2,925 test cars.
- Typical prices differ by fuel type: Diesel and Plug-in Hybrid are the most expensive, CNG the cheapest. Only 1 Hydrogen car exists, so nothing can be said about it.
- The Random Forest **overfits**: train R² 0.965 against test R² 0.767. Simpler trees and a log-price target did not help. Gradient Boosting with early stopping cut the gap to about 0.09 (train 0.864, test 0.773) with similar accuracy.

![Price by fuel type and price against car age](price_boxplot_scatter.png)

![Correlation heatmap](correlation_heatmap.png)

## What I learned
- The data looked clean at first: no null values, only duplicated rows. But `Levy` was stored as text with `-` for empty values, so 5,684 missing values were hidden. `isnull()` alone is not enough: always check data types and unique values.
- `Mileage` and `Engine volume` were text columns, and Excel had turned the `Doors` ranges into dates.
- Fake mileage values (`2147483647`, `1111111111`, `1234567899`) made my first Linear Regression learn nothing (R² near 0.00). After cleaning and standardising the features it reached about 0.47.
- A simple baseline first shows how much a stronger model really improves, and comparing train and test scores reveals overfitting.

## Limitations
- The test score comes from one 80/20 split. Cross-validation would give a steadier estimate.
- The `Model` column was dropped, so information about specific car models is lost.
- The median used for `Levy` was calculated on the whole dataset before the split, a small leak of test information into training.
- Several placeholder values may remain (for example many very low prices), because they cannot be proven wrong.
- The results show associations, not proven causes.

## Files
- `CarPricePrediction.ipynb`: the full notebook
- `car_price_prediction.csv`: the dataset
- `*.png`: figures used in this README

## How to run
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook CarPricePrediction.ipynb
```
Keep the CSV file in the same folder as the notebook.

## Source
Kaggle, *Car Price Prediction Challenge*. Built with Python, pandas, scikit-learn, matplotlib and seaborn.
