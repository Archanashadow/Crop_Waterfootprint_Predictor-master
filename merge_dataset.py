import pandas as pd

# -------------------------------
# Load datasets
# -------------------------------

crop_df = pd.read_csv("crop_dataset.csv")          # WF dataset
soil_df = pd.read_csv("india_soil_data.csv")       # soil dataset
irr_df = pd.read_excel("irrigation_data.xls")      # irrigation XLS dataset

# -------------------------------
# PREPROCESS: Clean column names
# -------------------------------

crop_df.columns = crop_df.columns.str.strip().str.lower()
soil_df.columns = soil_df.columns.str.strip().str.lower()
irr_df.columns = irr_df.columns.str.strip().str.lower()

# -------------------------------
# PREPROCESS: Round coordinates
# -------------------------------

crop_df['lat_r'] = crop_df['latitude'].round(1)
crop_df['lon_r'] = crop_df['longitude'].round(1)

soil_df['lat_r'] = soil_df['latitude'].round(1)
soil_df['lon_r'] = soil_df['longitude'].round(1)

# -------------------------------
# MERGE 1: Pivot soil data (lat/long)
# -------------------------------

soil_pivot = soil_df.pivot_table(
    index=['lat_r', 'lon_r'],
    columns=['property', 'depth'],   # creates multi-level columns
    values='value',
    aggfunc='first'
).reset_index()

# -------------------------------
# FIX: Flatten multi-index columns
# -------------------------------

soil_pivot.columns = [
    '_'.join([str(c) for c in col if c != '']).strip('_')
    if isinstance(col, tuple) else str(col)
    for col in soil_pivot.columns
]

# -------------------------------
# MERGE CROP + SOIL
# -------------------------------

merged_1 = pd.merge(
    crop_df,
    soil_pivot,
    on=['lat_r', 'lon_r'],
    how='left'
)

# -------------------------------
# MERGE 2: Irrigation data
# -------------------------------

# Rename if needed
if 'state (union territory)' in irr_df.columns:
    irr_df.rename(columns={'state (union territory)': 'state'}, inplace=True)

irr_df['state'] = irr_df['state'].str.strip()

merged_final = pd.merge(
    merged_1,
    irr_df,
    on='state',
    how='left'
)

# -------------------------------
# SAVE FILE
# -------------------------------

merged_final.to_csv("merged_water_footprint_dataset.csv", index=False)

print("🔥 Merge successful!")
print("Final dataset shape:", merged_final.shape)
print("Saved as merged_water_footprint_dataset.csv")
