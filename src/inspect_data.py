import pandas as pd

# 1. Check sheets first - Excel files can have multiple sheets
xls_load = pd.ExcelFile("../data/hourlyLoadDataIndia.xlsx")
xls_temp = pd.ExcelFile("../data/monthly_temp.xlsx")
print("Load sheets:", xls_load.sheet_names)
print("Temp sheets:", xls_temp.sheet_names)

# 2. Load first sheet of each
load = pd.read_excel("../data/hourlyLoadDataIndia.xlsx", sheet_name=0)
temp = pd.read_excel("../data/monthly_temp.xlsx", sheet_name=0)

print("\n--- LOAD ---")
print("Shape:", load.shape)
print("Columns:", load.columns.tolist())
print(load.head(3).to_string())
print(load.dtypes)

print("\n--- TEMP ---")
print("Shape:", temp.shape)
print("Columns:", temp.columns.tolist())
print(temp.head(3).to_string())
print(temp.dtypes)

print("\n--- MISSING ---")
print("Load missing:\n", load.isna().sum())
print("Temp missing:\n", temp.isna().sum())