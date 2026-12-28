# Titanic Survival Prediction – Data Cleaning Project

**Week 1: ML Fundamentals + Data Preprocessing**

This beginner-friendly project uses the Titanic passenger dataset to practise loading, exploring, cleaning, encoding, visualizing, and exporting data with Python.

## Assignment tasks covered

1. Load a dataset with Pandas.
2. Explore it using `info()`, `describe()`, and missing-value counts.
3. Handle missing numeric values using median imputation.
4. Handle missing categorical values using mode imputation.
5. Encode `Sex` with `LabelEncoder`.
6. Encode `Embarked` with `OneHotEncoder`.
7. Visualize the age distribution using Seaborn/Matplotlib.
8. Export the cleaned dataset as a new CSV file.

## Project structure

```text
titanic_data_cleaning_project/
├── data/
│   └── train.csv                 # Add the Kaggle dataset here
├── outputs/
│   └── cleaned_titanic.csv       # Created after running the script
├── visualizations/
│   └── age_distribution.png      # Created after running the script
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 1. Dataset download

1. Open the [Kaggle Titanic competition dataset](https://www.kaggle.com/competitions/titanic/data).
2. Sign in to Kaggle if required and download the competition data.
3. Extract the downloaded ZIP file.
4. Copy **train.csv** into this project's `data/` folder.

The script uses `train.csv` because it contains passenger information and the `Survived` target column. Do not rename it unless you also provide a different path when running the script.

## 2. Install Python dependencies

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## 3. Run the project

From the project root folder:

```bash
python main.py
```

If your CSV is stored somewhere else:

```bash
python main.py --input path/to/train.csv
```

## 4. Expected outputs

After a successful run:

- `outputs/cleaned_titanic.csv` – cleaned and encoded dataset.
- `visualizations/age_distribution.png` – age distribution histogram.
- Terminal output – dataset preview, `info()`, descriptive statistics, missing-value counts, and cleaning summary.

## 5. Data-cleaning decisions

| Column | Treatment | Reason |
|---|---|---|
| `Age` | Fill missing values with median | Median is less affected by extreme values |
| `Fare` | Fill missing values with median | Numeric missing-value treatment |
| `Embarked` | Fill missing values with mode | Mode is the most frequent category |
| `Cabin` | Drop column | It contains many missing values in the original training data |
| `Sex` | Label encode | Convert categories into numeric labels |
| `Embarked` | One-hot encode | Create separate binary columns for categories |

The script keeps the `Survived` column as the target label. This is a data-cleaning project; it does **not** train or evaluate a prediction model yet.

## 6. Important note

The Kaggle dataset is not included in this repository. Download it from Kaggle and add `data/train.csv` yourself. Check Kaggle's competition rules and dataset terms before redistributing the data.

## 7. GitHub submission

1. Create a new public GitHub repository, for example `titanic-data-cleaning`.
2. Upload `main.py`, `README.md`, `requirements.txt`, `.gitignore`, and the project folders.
3. Do not upload your virtual environment (`.venv`).
4. Run the project locally and confirm that the CSV and chart are generated.
5. Copy the repository URL and submit that shared URL.

Example repository URL format:

`https://github.com/YOUR-USERNAME/titanic-data-cleaning`
