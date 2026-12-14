# Machine learning experiments on Kaggle and course datasets

I built scikit-learn pipelines for classification, regression and clustering. The two regression projects compare **81 random forest configurations each** on datasets with missing values and a mix of numeric, ordinal and categorical features.

![Median validation R² rose from 0.794 to 0.836 to 0.837 in challenge 1 and from 0.641 to 0.765 to 0.777 in challenge 2 as maximum tree depth increased from 10 to 20 to unlimited.](validation-by-depth.svg)

Increasing the depth limit from 10 to 20 made the biggest difference on both datasets. In challenge 2, median validation R² rose from **0.641 to 0.765**. Removing the limit brought it to **0.777**.

## Held-out results

| Experiment | Labeled rows | Configurations | Test score | Training script |
|---|---:|---:|---:|---|
| [Regression 1](Regression/Regression_pipeline_challenge_1/explore.ipynb) | 5,712 | 81 | R² **0.833** | [200 trees](Regression/Regression_pipeline_challenge_1/main.py) |
| [Regression 2](Regression/Regression_pipeline_challenge_2/code.ipynb) | 6,000 | 81 | R² **0.809** | [300 trees](Regression/Regression_pipeline_challenge_2/main.py) |
| [Titanic survival](Classification/titanic/code.ipynb) | 891 | 108 | F1 **0.739** | [100 trees](Classification/titanic/main.py) |

The three notebooks above reserve 20% of the labeled rows for testing. I fit preprocessing and the model on 60%, selected hyperparameters on 20%, then refit the chosen pipeline on the combined 80%. The table reports local test scores from one split with `random_state=42`. The scripts use all labeled rows to generate predictions.

## More experiments

| Project | What to look for |
|---|---|
| [Credit card segmentation](Clustring/Mall%20Customer%20Segmentation/Credit_card.ipynb) | Compared 2–10 clusters for 8,950 customers. Three gave the highest silhouette score (0.251). A two-component PCA plot shows where the groups overlap. |
| [Wine clustering](Clustring/wine/code.ipynb) | Compared inertia and silhouette scores, then projected 178 samples onto two principal components. |
| [Mall customers](Clustring/Mall%20Customer%20Segmentation/Mall_customer.ipynb) | Grouped 200 shoppers using four features and plotted age against income for each segment. |
| [Italian company records](Classification/Italian_Companies/README.md) | Used address parsing and province mappings to reduce missing city, province and region values from 145 to 71 across 500 records. Flagged 25 records for review. |
| [Iris](Classification/iris-classification-challenge/main.py) · [MNIST](Classification/MNIST/main.py) | Compared 27 forest configurations on Iris and trained a 200-tree classifier for handwritten digits. MNIST requires a separate `mnist_train.csv`. |

## Run the Titanic example

From the repository root in a fresh Python environment, run the following commands. The script reads the included train and test files and overwrites `Classification/titanic/submission.csv`.

```bash
python -m pip install numpy "pandas>=2,<3" scikit-learn
cd Classification/titanic
python main.py
```

For the model search and test score, open the [Titanic notebook](Classification/titanic/code.ipynb). Run each notebook from its own directory so its relative data paths resolve.

[MIT license](LICENSE)
