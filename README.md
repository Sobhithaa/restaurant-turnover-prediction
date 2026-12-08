# Restaurant Annual Turnover Prediction

Machine Learning Hackathon project: predict the **annual turnover (INR)** of a restaurant
from its location, cuisine, social-media popularity, facilities and customer ratings.

**Metric:** RMSE (root mean squared error, lower is better)

## Data

| | Rows | Columns |
|---|---|---|
| Training set | 3,493 restaurants | 32 features + target |
| Test set | 500 restaurants | 32 features |

The column meanings are in [`Data_Dictionary.csv`](Data_Dictionary.csv).
The hackathon's train and test files are not included in this repository. To run the notebook, put
`Train_dataset.csv` and `Test_dataset.csv` in a `datasets/` folder next to it.

## Approach

**1. Data cleaning and feature engineering**
- **City:** about 300 raw values, many of them the same city spelled differently (`Bangalore`, `bangalore `).
  They are lower-cased and trimmed, and `-1` becomes `unknown`.
- **Opening date:** converted into a number (the opening year plus a fraction for the day).
- **Cuisine:** values like `indian,irish` are split into two columns.
- **Entertainment ratings** (live music, comedy, value deals, live sports): the data dictionary says
  `NA` means the restaurant *does not offer* that activity. So `NA` becomes 0, and a new
  *Entertainment Count* feature counts how many activities the restaurant offers.
- The test file misspells one column name (`Endoresed By`), which is fixed so it matches the training file.

**2. Preprocessing inside a Scikit-learn pipeline**
- Text columns are one-hot encoded. Rare values (seen fewer than 20 times) share one "infrequent" column.
- Number columns: missing values are filled with the median, then scaled.
- Because the preprocessing is part of the pipeline, cross-validation learns it from the training folds only,
  so no information leaks from the validation fold.

**3. Model comparison with 5-fold cross-validation**

| Model | CV RMSE (INR) | Fold-to-fold std |
|---|---|---|
| **Ridge regression** | **19,984,147** | 2,652,489 |
| Random forest | 19,988,089 | 2,694,230 |
| Gradient boosting (HistGradientBoosting) | 20,118,007 | 2,647,282 |
| Baseline: predict the mean | 21,648,147 | – |

The best model lowers RMSE by about **8%** compared with the baseline.
The three models are effectively tied: the difference between them is much smaller than the
fold-to-fold spread. Most of the error comes from a few very large restaurants (turnover up to 400M INR,
against a median of 30M).

**4. Submission**
The best model (Ridge regression) is trained on the full training set and predicts the 500 test
restaurants: [`submission.csv`](submission.csv).

## Files

| File | Contents |
|---|---|
| `restaurant_turnover.ipynb` | The full notebook: load, explore, clean, compare models, predict |
| `submission.csv` | Predicted annual turnover for the 500 test restaurants |
| `Data_Dictionary.csv` | Description of every column |

## Run it

```bash
pip install pandas scikit-learn jupyter
jupyter notebook restaurant_turnover.ipynb
```

**Tools:** Python, Pandas, Scikit-learn, Jupyter
