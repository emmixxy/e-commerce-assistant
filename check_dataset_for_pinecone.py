"""
Validate data/cleaned_products.csv for Pinecone upload (pinecone_integration.py).
Checks: required columns, missing values, duplicate IDs, metadata size, types.
"""
import pandas as pd
import sys

def main():
    path = "data/cleaned_products.csv"
    print("Loading dataset...")
    df = pd.read_csv(path)
    print(f"Total rows: {len(df):,}\n")

    required = ["StockCode", "Description", "UnitPrice", "Country"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        print(f"ERROR: Missing required columns: {missing_cols}")
        sys.exit(1)
    print("OK: All required columns present (StockCode, Description, UnitPrice, Country)")

    # After script's dropna(UnitPrice)
    df_valid_price = df.dropna(subset=["UnitPrice"])
    dropped = len(df) - len(df_valid_price)
    if dropped:
        print(f"WARNING: {dropped:,} rows will be dropped (NaN UnitPrice). Remaining: {len(df_valid_price):,}")
    else:
        print("OK: No NaN in UnitPrice")

    # NaN in key fields (script uses fillna('') for Description; Country goes to metadata as-is)
    for col in ["StockCode", "Description", "Country"]:
        n = df_valid_price[col].isna().sum()
        if n:
            print(f"WARNING: {n:,} rows have NaN in '{col}' (may produce duplicate id 'nan' or empty metadata)")
        else:
            print(f"OK: No NaN in '{col}'")

    # Duplicate StockCode (Pinecone id) — CRITICAL
    unique_ids = df_valid_price["StockCode"].nunique()
    n_rows = len(df_valid_price)
    if unique_ids < n_rows:
        print(f"\nISSUE — Duplicate StockCode (Pinecone vector id):")
        print(f"  Rows after dropna(UnitPrice): {n_rows:,}")
        print(f"  Unique StockCode:            {unique_ids:,}")
        print(f"  Duplicates:                  {n_rows - unique_ids:,}")
        print("  Pinecone upsert overwrites by id, so only the LAST occurrence per StockCode is kept.")
        print("  Consider aggregating to one row per StockCode (e.g. keep first description, mean price) if you want one vector per product.")
    else:
        print("\nOK: Every row has a unique StockCode (no duplicate vector ids)")

    # UnitPrice type and invalid values
    try:
        prices = pd.to_numeric(df_valid_price["UnitPrice"], errors="coerce")
        invalid = prices.isna().sum()
        neg = (prices < 0).sum()
        if invalid:
            print(f"WARNING: {invalid:,} UnitPrice values could not be converted to number")
        if neg:
            print(f"WARNING: {neg:,} rows have negative UnitPrice (upload will succeed; check if intended)")
        if not invalid and not neg:
            print("OK: UnitPrice is numeric and non-negative")
    except Exception as e:
        print(f"WARNING: UnitPrice check failed: {e}")

    # Metadata size (Pinecone limit ~40KB per vector; we store name, description, price, category)
    desc_len = df_valid_price["Description"].fillna("").astype(str).str.len()
    # Approx metadata size: 2 * desc (name + description) + price + category
    meta_approx = desc_len * 2 + 20  # bytes rough
    too_big = (meta_approx > 40_000).sum()
    if too_big:
        print(f"\nWARNING: {too_big:,} rows have very long Description (metadata may exceed ~40KB limit)")
    else:
        max_desc = desc_len.max()
        print(f"\nOK: Max description length {max_desc} chars (metadata well under typical limit)")

    # Sample of problematic rows (duplicate StockCode)
    if unique_ids < n_rows:
        dup_ids = df_valid_price[df_valid_price.duplicated(subset=["StockCode"], keep=False)]["StockCode"].unique()[:3]
        print(f"\nExample StockCodes that appear more than once: {list(dup_ids)}")

    print("\nDone.")

if __name__ == "__main__":
    main()
