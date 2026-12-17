import glob
import os
import pandas as pd

columns_to_keep = [
    "game_date",
    "player_name",
    "events",
    "hit_distance_sc",
    "launch_speed",
    "launch_angle",
    "estimated_ba_using_speedangle",
    "estimated_woba_using_speedangle",
]

file_pattern = "2026_batted_balls_*.csv"
csv_files = glob.glob(file_pattern)
print(f"Found {len(csv_files)} files to process...")

dataframes = []

for file in csv_files:
  df = pd.read_csv(file, usecols=columns_to_keep)
  dataframes.append(df)
  print(f"Loaded {os.path.basename(file)} ({len(df):,} rows)")

master_df = pd.concat(dataframes, ignore_index=True)
master_df = master_df[
    (master_df["launch_angle"] >= 0) & (master_df["launch_angle"] <= 90)
]
master_df = master_df.drop_duplicates()
master_df = master_df.sort_values(
    by=["launch_angle", "launch_speed"], ascending=[False, False]
)
output_filename = "2026_mlb_batted_balls_0_to_90_master.csv"
master_df.to_csv(output_filename, index=False)

print("\n--- Merge Complete ---")
print(f"Total Batted Balls Saved: {len(master_df):,}")
print(f"Saved locally as: {output_filename}")
