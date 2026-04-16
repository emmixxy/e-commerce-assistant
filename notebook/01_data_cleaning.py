import pandas as pd
import re
import numpy as np

# Load the raw dataset with encoding handling
input_path = 'data/dataset.csv'
output_path = 'data/cleaned_products.csv'

def clean_string(s):
    if pd.isnull(s):
        return s
    # Remove non-printable and non-ASCII characters
    s = re.sub(r'[^\x20-\x7E]', '', str(s))
    # Remove leading/trailing whitespace
    s = s.strip()
    return s

def clean_country(country):
    if pd.isnull(country):
        return country
    # Remove 'XxY' and any non-letter prefix
    country = re.sub(r'^XxY', '', str(country))
    country = re.sub(r'^[^A-Za-z]+', '', country)
    country = country.strip()
    return country

def clean_quantity(qty):
    if pd.isnull(qty):
        return qty
    return str(qty).replace('@', '')

def clean_description(desc):
    if pd.isnull(desc):
        return desc
    return str(desc).replace('$', '')

def clean_customer_id(cid):
    if pd.isnull(cid):
        return cid
    return str(cid).replace('&', '').replace('#', '')

def clean_stock_code(code):
    if pd.isnull(code):
        return code
    return str(code).replace('^', '')

df = pd.read_csv(input_path, encoding='ISO-8859-1', engine='python')

# 1. Remove duplicates
initial_len = len(df)
df = df.drop_duplicates()
print(f"Removed {initial_len - len(df)} duplicate rows.")

# 2. Handle missing values
# Drop rows with missing essential fields (e.g., Description, UnitPrice, StockCode)
essential_fields = ['Description', 'UnitPrice', 'StockCode']
df = df.dropna(subset=essential_fields)

# Remove rows with obvious junk in essential fields (e.g., ########)
def is_junk(val):
    if pd.isnull(val):
        return True
    if isinstance(val, str) and (val.strip() == '' or '###' in val or not re.search(r'[A-Za-z0-9]', val)):
        return True
    return False
for col in essential_fields:
    df = df[~df[col].apply(is_junk)]

# Optionally, fill missing non-essential fields (e.g., Country) with 'Unknown'
if 'Country' in df.columns:
    df['Country'] = df['Country'].fillna('Unknown')
    df['Country'] = df['Country'].apply(clean_country)

# Clean specific columns
if 'Quantity' in df.columns:
    df['Quantity'] = df['Quantity'].apply(clean_quantity)
if 'Description' in df.columns:
    df['Description'] = df['Description'].apply(clean_description)
if 'CustomerID' in df.columns:
    df['CustomerID'] = df['CustomerID'].apply(clean_customer_id)
if 'StockCode' in df.columns:
    df['StockCode'] = df['StockCode'].apply(clean_stock_code)

# 3. Standardize formats
# Clean all string columns
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].apply(clean_string)

# Ensure UnitPrice is a float and non-negative
df['UnitPrice'] = pd.to_numeric(df['UnitPrice'], errors='coerce')
df = df[df['UnitPrice'] >= 0]

# Ensure Quantity is an integer (after cleaning)
df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')

# Ensure InvoiceDate is a valid date, drop rows where not
if 'InvoiceDate' in df.columns:
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    df = df.dropna(subset=['InvoiceDate'])

# Save cleaned data
print(f"Saving cleaned data to {output_path} ({len(df)} rows)")
df.to_csv(output_path, index=False)
print("Cleaning complete.") 