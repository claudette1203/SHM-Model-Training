import pandas as pd
import numpy as np

def extract_screen_size(value):
        if pd.isna(value):
            return np.nan
        if isinstance(value, str):
            # Extract numeric part
            num_str = ''.join(filter(lambda x: x.isdigit() or x == '.', value))
            try:
                return float(num_str)
            except ValueError:
                return np.nan
        return value

def extra_usefull_info(df):
    # Derive lightweight features that can help models: sale year, age, and
    # an estimate of usage intensity (hours per year). These are intentionally
    # simple so they don't require heavy assumptions or external data.
    df["Sale Year"] = pd.to_datetime(df["Sales date"]).dt.year
    df["Machine Age"] = df["Sale Year"] - df["Year Made"]
    df["HoursPerYear"] = df["MachineHours CurrentMeter"] / df["Machine Age"].replace(0, np.nan)

    return df

def filter_extreme_outliers(df):
    # There are items made before 1900 which are likely data errors
    df = df[df["Year Made"] >= 1900]

    # Filter negative Machine age
    df = df[df["Machine Age"] >= 0]

    return df

def clean_data(file_path):
    # Read CSV 
    df = pd.read_csv(file_path, low_memory=False)

    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # Drop sales ID as it's just an identifier
    if "Sales ID" in df.columns:
        df = df.drop(columns=["Sales ID"])

    # Convert all values "None or Unspecified" to NaN
    df.replace("None or Unspecified", np.nan, inplace=True)

    # Remove columns with more than 80% NaN values
    nan_proportions = df.isna().mean()
    cols_to_drop = nan_proportions[nan_proportions > 0.9].index
    df_cleaned = df.drop(columns=cols_to_drop)
    # print(f"Dropped columns: {list(cols_to_drop)}\n")

    # Screen Size cleaning - apply extraction function
    if "Screen Size" in df_cleaned.columns:
        df_cleaned["Screen Size"] = df_cleaned["Screen Size"].apply(extract_screen_size)

    # Impute remaining NaN values with column mean for numeric columns
    numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
    # print(f"Imputing NaN values in numeric columns: {list(numeric_cols)}")
    for col in numeric_cols:
        # Use median to reduce sensitivity to outliers when imputing.
        median_value = df_cleaned[col].median()
        df_cleaned[col] = df_cleaned[col].fillna(median_value)

    # The rest on NaN values would be replaced by "Unknown" for categorical columns
    categorical_cols = df_cleaned.select_dtypes(include=['object']).columns
    # print(f"Filling NaN values in categorical columns: {list(categorical_cols)}")
    for col in categorical_cols:
        # Assign a clear missing-category token so that encoders can treat
        # missing values as their own category instead of leaking NaNs later.
        df_cleaned[col] = df_cleaned[col].fillna("Unknown")

    # Extract additional useful information
    df_cleaned = extra_usefull_info(df_cleaned)

    # Filter extreme outliers
    df_cleaned = filter_extreme_outliers(df_cleaned)

    return df_cleaned


# Run the cleaning function if this file is executed as a script
if __name__ == "__main__":
    clean_data('BIT_AI_assignment_data.csv')
    