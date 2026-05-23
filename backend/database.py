import os, re, glob, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

BASE_DIR = "../datasets"
OUTPUT_DIR = "../cleaned"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NHPI_CSV = os.path.join(BASE_DIR, "nhpi.csv")
IMMIGRATION_XLSX = os.path.join(BASE_DIR, "immigration.xlsx")
HOUSING_CSV = os.path.join(BASE_DIR, "canada mortgage and housing corporation, housing starts, under construction and completions in centres.csv")
LABOUR_DIR = os.path.join(BASE_DIR, "Labour")

START_DATE = pd.Timestamp("2015-01-01")
END_DATE   = pd.Timestamp("2025-12-01")
HOUSING_START_DATE = pd.Timestamp("2014-01-01")

MONTH_MAP = {
    'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4,
    'MAY': 5, 'JUN': 6, 'JUL': 7, 'AUG': 8,
    'SEP': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12,
}

# NPHI loading variables
PROVINCES = {
    'Alberta', 'British Columbia', 'Manitoba', 'New Brunswick',
    'Newfoundland and Labrador', 'Nova Scotia', 'Ontario',
    'Prince Edward Island', 'Quebec', 'Saskatchewan'
}

# Immigration loading variables
PROVINCES_MAP = {
    'Alberta - Total':                   'Alberta',
    'British Columbia - Total':          'British Columbia',
    'Manitoba - Total':                  'Manitoba',
    'New Brunswick - Total':             'New Brunswick',
    'Newfoundland and Labrador - Total': 'Newfoundland and Labrador',
    'Nova Scotia - Total':               'Nova Scotia',
    'Ontario - Total':                   'Ontario',
    'Prince Edward Island - Total':      'Prince Edward Island',
    'Quebec - Total':                    'Quebec',
    'Saskatchewan - Total':              'Saskatchewan',
}

MONTH_MAP_Imm = {
    'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4,
    'May': 5, 'Jun': 6, 'Jul': 7, 'Aug': 8,
    'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12,
}

def clean_numeric(val):
    if pd.isna(val): return np.nan
    s = re.sub(r'[abcdABCD\u2191\u2193\-\u2212\u2013\*\s]', '', str(val).replace(',', ''))
    try: return float(s)
    except: return np.nan

def flag_outliers(df, cols, threshold=3.0):
    for col in cols:
        if col not in df.columns or df[col].dropna().empty: continue
        z = np.abs(stats.zscore(df[col].dropna()))
        outlier_idx = df[col].dropna().index[z > threshold]
        df[f"{col}_outlier"] = False
        df.loc[outlier_idx, f"{col}_outlier"] = True
    return df

def load_nhpi():
    print("Loading NHPI...")

    df = pd.read_csv(NHPI_CSV)
    df = df[
        (df['New housing price indexes'] == 'Total (house and land)') &
        (df['GEO'].isin(PROVINCES))
    ].copy()
    df = df[['REF_DATE', 'GEO', 'VALUE', 'STATUS']].rename(columns={
        'REF_DATE' : 'date', 'GEO' : 'province', 'VALUE' : 'nhpi_value',
        'STATUS' : 'nhpi_status'
    })

    df['date'] = pd.to_datetime(df['date'], format='%Y-%m')
    df['nhpi_value'] = pd.to_numeric(df['nhpi_value'], errors = 'coerce')
    df['nhpi_is_estimate'] = df['nhpi_status'].str.strip().eq('E')
    df.drop(columns=['nhpi_status'], inplace=True)
    df = df[(df['date'] >= START_DATE) & (df['date'] <= END_DATE)]
    df.sort_values(['province', 'date'], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"  Rows: {len(df)} | Provinces: {df['province'].nunique()} | Estimates flagged: {df['nhpi_is_estimate'].sum()}")
    for province, group in df.groupby('province'):
        print(f"  {province}: {len(group)} rows | {group.date.min().date()} to {group.date.max().date()} | mean={group['nhpi_value'].mean():.2f}")
   
    return df

def load_immigration():
    print("\nLoading Immigration...")

    df = pd.read_excel(IMMIGRATION_XLSX, sheet_name='PR - ImmCat', header=None)

    year_row = df.iloc[2]
    month_row = df.iloc[4]

    col_to_date= {}
    current_year = None

    for col in range(df.shape[1]):
        yr = year_row[col]
        mn = month_row[col]

        if pd.notna(yr) and str(yr).strip().isdigit() and len(str(yr).strip()) == 4:
            current_year = int(str(yr).strip())
        if pd.notna(mn) and mn in MONTH_MAP_Imm and current_year is not None:
            col_to_date[col] = (current_year, MONTH_MAP_Imm[mn])
 
    records = []
    for row_idx in range(df.shape[0]):
        cell = df.iloc[row_idx, 0]
        if pd.notna(cell) and cell in PROVINCES_MAP:
            province = PROVINCES_MAP[str(cell).strip()]
            for col, (year, month) in col_to_date.items():
                raw = df.iloc[row_idx, col]
                val = pd.to_numeric(str(raw).replace(',', ''), errors='coerce')
                records.append({'date': pd.Timestamp(year=year, month=month, day=1),
                                'province' : province, 'immigration_count': val})
    
    result = pd.DataFrame(records)
    result = result[(result['date'] >= START_DATE) & (result['date'] <= END_DATE)]
    result.sort_values(['province', 'date'], inplace=True)
    result.reset_index(drop=True, inplace=True)

    print(f"  Rows: {len(result)} | Provinces: {result['province'].nunique()}")
    for prov, grp in result.groupby('province'):
        print(f"  {prov}: {len(grp)} rows | {grp.date.min().date()} to {grp.date.max().date()} | mean={grp['immigration_count'].mean():.0f}")

    return result

def load_housing():
    print("\nLoading Housing Data...")

    df = pd.read_csv(HOUSING_CSV, low_memory=False)
    df = df[
        (df['GEO'].isin(PROVINCES)) &
        (df['Type of unit'] == 'Total units') &
        (df['Housing estimates'].isin(['Housing completions', 'Housing starts']))
    ].copy()

    df = df[['REF_DATE', 'GEO', 'Housing estimates', 'VALUE', 'STATUS']].rename(columns={
        'REF_DATE': 'date', 'GEO': 'province', 'VALUE': 'value'
    })

    df['date'] = pd.to_datetime(df['date'], format='%Y-%m')
    df['value'] = pd.to_numeric(df['value'], errors='coerce')

    suppressed = (df['STATUS'].str.strip().str.upper() == 'X').sum()
    if suppressed > 0:
        print(f"  Suppressed values (x): {suppressed} → set to NaN")
        df.loc[df['STATUS'].str.strip().str.upper() == 'X', 'value'] = np.nan

    df.drop(columns=['STATUS'], inplace=True)
    df = df[(df['date'] >= HOUSING_START_DATE) & (df['date'] <= END_DATE)]

    starts = df[df['Housing estimates'] == 'Housing starts'][['date', 'province', 'value']].rename(columns={'value': 'housing_starts'})
    completions = df[df['Housing estimates'] == 'Housing completions'][['date', 'province', 'value']].rename(columns={'value': 'newly_completed'})

    result = starts.merge(completions, on=['date', 'province'], how='left')
    result.sort_values(['province', 'date'], inplace=True)
    result.reset_index(drop=True, inplace=True)

    frames = []
    for prov, grp in result.groupby('province'):
        grp = grp.sort_values('date').copy()
        grp['housing_starts_lag'] = grp['housing_starts'].shift(6)
        grp['newly_completed_lag'] = grp['newly_completed'].shift(3)
        frames.append(grp)
    result = pd.concat(frames).reset_index(drop=True)

    result = result[result['date'] >= START_DATE]
    result.sort_values(['province', 'date'], inplace=True)
    result.reset_index(drop=True, inplace=True)

    print(f"  Rows: {len(result)} | Provinces: {result['province'].nunique()}")
    for prov, grp in result.groupby('province'):
        print(f"  {prov}: {len(grp)} rows | {grp.date.min().date()} to {grp.date.max().date()} | starts mean={grp['housing_starts'].mean():.0f} | completions mean={grp['newly_completed'].mean():.0f}")

    return result

def load_labour():
    print("\nLoading Labour...")

    all_files = glob.glob(os.path.join(LABOUR_DIR, "labour-*.csv"))
    if not all_files:
        raise FileNotFoundError(f"No labour CSV files found in {LABOUR_DIR}")

    frames = []
    for filepath in sorted(all_files):    
        df = pd.read_csv(filepath, low_memory=False)
        df = df[
            (df['GEO'].isin(PROVINCES)) &
            (df['Labour force characteristics'] == 'Employment rate') &
            (df['Gender'] == 'Total - Gender') &
            (df['Age group'] == '25 years and over')
        ].copy()
        df = df[['REF_DATE', 'GEO', 'VALUE', 'STATUS']].rename(columns={
            'REF_DATE': 'date', 'GEO': 'province',
            'VALUE': 'employment_rate', 'STATUS': 'status'
        })
        frames.append(df)

    result = pd.concat(frames, ignore_index=True)
    result['date'] = pd.to_datetime(result['date'], format='%Y-%m')
    result['employment_rate'] = pd.to_numeric(result['employment_rate'], errors='coerce')


    result.drop(columns=['status'], inplace=True)
    result = result[(result['date'] >= START_DATE) & (result['date'] <= END_DATE)]
    result.sort_values(['province', 'date'], inplace=True)
    result.reset_index(drop=True, inplace=True)

    print(f"  Rows: {len(result)} | Provinces: {result['province'].nunique()}")
    for prov, grp in result.groupby('province'):
        print(f"  {prov}: {len(grp)} rows | {grp.date.min().date()} to {grp.date.max().date()} | mean={grp['employment_rate'].mean():.1f}%")

    return result

def merge_all(nhpi, immigration, housing, labour):
    print("\nMerging...")
    df = nhpi.merge(immigration, on=['date', 'province'], how='left')
    df = df.merge(housing, on=['date', 'province'], how='left')
    df = df.merge(labour, on=['date', 'province'], how='left')
    print(f" Merged: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f" Provinces: {df['province'].nunique()}")
    for prov, grp in df.groupby('province'):
        print(f" {prov}: {grp.shape[0]} rows x {grp.shape[1]} columns")
    return df

def post_merge_cleaning(df):
    print("\nPost-merge cleaning...")
    print("  Missing values:")
    for col in df.columns:
        n = df[col].isna().sum()
        if n > 0: print(f"    {col}: {n} ({n/len(df)*100:.1f}%)")

    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns.tolist()
        if not c.endswith('_outlier') and c != 'nhpi_is_estimate'
    ]

    for prov in df['province'].unique():
        mask = df['province'] == prov
        df.loc[mask, numeric_cols] = df.loc[mask, numeric_cols].interpolate('linear').ffill().bfill()

    key_cols = ['nhpi_value', 'immigration_count', 'housing_starts', 'newly_completed']
    df = flag_outliers(df, [c for c in key_cols if c in df.columns])


    before = len(df)
    df.drop_duplicates(subset=['date', 'province'], inplace=True)
    if before - len(df): print(f"  Removed {before - len(df)} duplicates")

    df.sort_values(['province', 'date'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"  Final: {df.shape[0]} rows x {df.shape[1]} columns | NaN remaining: {df.isna().sum().sum()}")
    return df

def run_pipeline():
    nhpi = load_nhpi()
    immigration = load_immigration()
    housing = load_housing()
    labour = load_labour()

    merged = merge_all(nhpi, immigration, housing, labour)
    cleaned = post_merge_cleaning(merged)
    cleaned.to_csv(os.path.join(OUTPUT_DIR, "cleaned_housing_data.csv"), index=False)
    cleaned.to_csv(os.path.join(OUTPUT_DIR, "cleaned_housing_data.xlsx"), index=False)
    print(f"\n  Saved: {OUTPUT_DIR}/cleaned_housing_data.csv")
    print(f"\n  Saved: {OUTPUT_DIR}/cleaned_housing_data.xlsx")

    return cleaned