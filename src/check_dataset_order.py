import pandas as pd

file_path = "data/processed/ids_cleaned.csv"

df = pd.read_csv(file_path)

print("Dataset shape:", df.shape)

print("\nFirst 10 labels:")
print(df["Label"].head(10).tolist())

print("\nLast 10 labels:")
print(df["Label"].tail(10).tolist())

print("\nLabel distribution:")
print(df["Label"].value_counts())

print("\nLabel transitions:")
print((df["Label"] != df["Label"].shift()).sum())

print("\nFirst 5 rows:")
print(df[["Label"]].head())


# Show label counts in consecutive blocks
block_id = df["Label"].ne(df["Label"].shift()).cumsum()

blocks = (
    df.groupby(block_id)
    .agg(
        Label=("Label", "first"),
        Records=("Label", "size")
    )
    .reset_index(drop=True)
)

print("\nLabel blocks:")
print(blocks.to_string(index=False))



print("\nTimestamp-related columns:")
print([
    col for col in df.columns
    if "time" in col.lower() or "date" in col.lower()
])

print("\nFirst 5 column names:")
print(df.columns[:10].tolist())



# Check duplicate rows
print("\nExact duplicate rows:", df.duplicated().sum())

# Check whether any columns are completely constant
constant_cols = [
    col for col in df.columns
    if df[col].nunique(dropna=False) <= 1
]
print("\nConstant columns:", constant_cols)

# Check target label counts
print("\nLabel counts:")
print(df["Label"].value_counts())



# Remove constant columns for analysis
df_reduced = df.drop(columns=constant_cols)

print("\nOriginal number of columns:", df.shape[1])
print("Columns after removing constants:", df_reduced.shape[1])
print("Constant columns removed:", len(constant_cols))

print("\nRemaining columns:")
print(df_reduced.columns.tolist())