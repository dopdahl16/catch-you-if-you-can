import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("2026_mlb_batted_balls_0_to_90_master.csv").dropna(
    subset=["launch_angle", "launch_speed"]
)
x = df["launch_angle"].to_numpy()
y = df["launch_speed"].to_numpy()
lin_coeffs = np.polyfit(x, y, deg=1)
lin_poly = np.poly1d(lin_coeffs)
y_pred_lin = lin_poly(x)
ss_res_lin = np.sum((y - y_pred_lin) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2_lin = 1 - (ss_res_lin / ss_tot)

print("--- Linear Regression Fit ---")
print(f"y = {lin_coeffs[0]:.4f}x + {lin_coeffs[1]:.4f}")
print(f"R²: {r2_lin:.4f}\n")

poly_coeffs = np.polyfit(x, y, deg=6)
poly_model = np.poly1d(poly_coeffs)
y_pred_poly = poly_model(x)
residuals_poly = y - y_pred_poly
rmse_poly = np.sqrt(np.mean(residuals_poly**2))
r2_poly = 1 - (np.sum(residuals_poly**2) / ss_tot)

print("--- Degree 6 Polynomial Regression Fit ---")
print(f"Coefficients: {np.round(poly_coeffs, 6)}")
print(f"R²: {r2_poly:.4f}\n")

launch_angle_74 = df[(df["launch_angle"] >= 74.0) & (df["launch_angle"] < 75.0)]
max_exit_velo_w_la_74_row = launch_angle_74.loc[launch_angle_74["launch_speed"].idxmax()]
max_exit_velo_w_la_74 = max_exit_velo_w_la_74_row["launch_speed"]

print("--- Max Exit Velocity with Launch Angle 74° ---")
print(
    f"Player: {max_exit_velo_w_la_74_row['player_name']}"
)
print(
    f"Exit Velo: {max_exit_velo_w_la_74} mph | Distance:"
    f" {max_exit_velo_w_la_74_row['hit_distance_sc']} ft"
)

x_line = np.linspace(0, 90, 300)

plt.figure(figsize=(11, 6.5))
plt.scatter(x, y, alpha=0.15, s=8, color="navy", edgecolors="none")
plt.plot(
    x_line,
    lin_poly(x_line),
    color="darkorange",
    lw=2.5,
    linestyle="--",
    label=f"Linear Fit (R² = {r2_lin:.3f})",
)
plt.plot(
    x_line,
    poly_model(x_line),
    color="limegreen",
    lw=2.5,
    label=f"Polynomial Fit (deg=6, R² = {r2_poly:.3f})",
)
plt.scatter(
    [74.07],
    [119.2],
    color="crimson",
    s=100,
    zorder=5,
    label="Launch Angle 74°, Exit Velocity 119 mph",
)
plt.scatter(
    [28.0],
    [119.2],
    color="gold",
    edgecolors="black",
    marker="*",
    s=220,
    zorder=6,
    label="Elly Hardest Hit (28°, 119 mph)",
)
plt.scatter(
    [74],
    [max_exit_velo_w_la_74],
    facecolors="none",
    edgecolors="red",
    s=260,
    linewidths=2.2,
    zorder=7,
    label=(
        f"Hardest hit of Launch Angle 74°"
    ),
)
plt.title(
    "2026 MLB Batted Balls: Exit Velocity vs. Launch Angle (0°–90°)",
    fontsize=13,
    pad=15,
    weight="bold",
)
plt.xlabel("Launch Angle (Degrees)", fontsize=11)
plt.ylabel("Exit Velocity (mph)", fontsize=11)
plt.xlim(0, 90)
plt.ylim(30, 125)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="lower right", fontsize=9.5)
plt.tight_layout()
plt.show()