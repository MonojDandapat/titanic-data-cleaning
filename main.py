"""
Titanic Survival Prediction – Data Cleaning Project
Week 1: ML Fundamentals + Data Preprocessing

Run:
    python main.py --input data/train.csv

The Kaggle Titanic training file should be saved as data/train.csv.
"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
PLOT_DIR = ROOT / "visualizations"


def load_and_explore(input_path: Path) -> pd.DataFrame:
    """Load the CSV and print basic dataset information and statistics."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}\n"
            "Download the Kaggle Titanic train.csv file and place it in the data folder."
        )

    df = pd.read_csv(input_path)

    print("\n========== DATASET PREVIEW ==========")
    print(df.head())
    print("\n========== DATASET INFO ==========")
    df.info()
    print("\n========== DESCRIPTIVE STATISTICS ==========")
    print(df.describe(include="all").transpose())
    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    return df


def create_age_visualization(df: pd.DataFrame) -> None:
    """Save a histogram showing the age distribution."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    if "Age" not in df.columns:
        print("Age column not found; skipping age visualization.")
        return

    plt.figure(figsize=(9, 5))
    sns.histplot(data=df, x="Age", bins=30, kde=True, color="steelblue")
    plt.title("Titanic Passenger Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Number of passengers")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "age_distribution.png", dpi=300)
    plt.close()
    print(f"Saved: {PLOT_DIR / 'age_distribution.png'}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values and encode selected categorical columns."""
    cleaned = df.copy()

    # Numeric columns: use median for Age and Fare.
    for column in ["Age", "Fare"]:
        if column in cleaned.columns:
            median_value = cleaned[column].median()
            cleaned[column] = cleaned[column].fillna(median_value)

    # Embarked is categorical: use its most frequent value (mode).
    if "Embarked" in cleaned.columns:
        mode_values = cleaned["Embarked"].mode(dropna=True)
        if not mode_values.empty:
            cleaned["Embarked"] = cleaned["Embarked"].fillna(mode_values.iloc[0])

    # Cabin has many missing values in the original training dataset.
    # Drop it for this introductory cleaning exercise.
    if "Cabin" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Cabin"])

    # Label encoding: convert Sex values into numeric labels.
    if "Sex" in cleaned.columns:
        encoder = LabelEncoder()
        cleaned["Sex_Encoded"] = encoder.fit_transform(
            cleaned["Sex"].astype(str)
        )
        cleaned = cleaned.drop(columns=["Sex"])

    # One-hot encoding: create a separate 0/1 column for each Embarked category.
    if "Embarked" in cleaned.columns:
        try:
            one_hot = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        except TypeError:  # Compatibility with older scikit-learn versions
            one_hot = OneHotEncoder(
                handle_unknown="ignore",
                sparse=False
            )

        encoded_array = one_hot.fit_transform(cleaned[["Embarked"]])
        encoded_columns = [
            f"Embarked_{category}"
            for category in one_hot.categories_[0]
        ]
        encoded_df = pd.DataFrame(
            encoded_array,
            columns=encoded_columns,
            index=cleaned.index
        )
        cleaned = pd.concat(
            [cleaned.drop(columns=["Embarked"]), encoded_df],
            axis=1
        )

    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean the Kaggle Titanic dataset."
    )
    parser.add_argument(
        "--input",
        default=str(ROOT / "data" / "train.csv"),
        help="Path to Kaggle Titanic train.csv"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_explore(input_path)
    create_age_visualization(df)

    cleaned_df = clean_data(df)

    output_path = OUTPUT_DIR / "cleaned_titanic.csv"
    cleaned_df.to_csv(output_path, index=False)

    print("\n========== CLEANING SUMMARY ==========")
    print("Rows and columns before cleaning:", df.shape)
    print("Rows and columns after cleaning:", cleaned_df.shape)
    print("\nMissing values after cleaning:")
    print(cleaned_df.isnull().sum())
    print(f"\nCleaned dataset saved to: {output_path}")
    print("Project completed successfully!")


if __name__ == "__main__":
    main()
