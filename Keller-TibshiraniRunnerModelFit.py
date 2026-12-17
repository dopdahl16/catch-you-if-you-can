import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

elly_distances_data = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90])
elly_times_data = np.array([0.00, 0.52, 0.80, 1.05, 1.26, 1.47, 1.66, 1.85, 2.02, 2.20, 2.37, 2.53, 2.70, 2.86, 3.01, 3.17, 3.33, 3.49, 3.67])
elly_max_speed = 30.5

# Given time, returns the distance ran using the Keller-Tibshirani model, integrated twice to get distance from acceleration
def keller_tibshirani_distance_model(t, tau):
    return elly_max_speed * t - elly_max_speed * tau * (1 - np.exp(-t / tau))

# Initial Guess: tau 2.5 seconds
params, _ = curve_fit(keller_tibshirani_distance_model, elly_times_data, elly_distances_data, p0=[2.5])
tau_fitted = params[0]
print(f"Fitted tau: {tau_fitted:.4f} seconds")
print(f"Distance Equation: D(t) = {elly_max_speed}t - {elly_max_speed * tau_fitted:.2f} * (1 - e^(-t / {tau_fitted:.4f}))")

times = np.linspace(0, 10, 200)
distances = keller_tibshirani_distance_model(times, tau_fitted)

modeled_distances = keller_tibshirani_distance_model(elly_times_data, tau_fitted)
residuals = elly_distances_data - modeled_distances
root_mean_squared_error = np.sqrt(np.mean(residuals**2))
total_sum_squares = np.sum((elly_distances_data - np.mean(elly_distances_data))**2)
residual_sum_squares = np.sum(residuals**2)
r_squared = 1 - (residual_sum_squares / total_sum_squares)

print(f"Root Mean Squared Error (RMSE): {root_mean_squared_error:.4f} feet")
print(f"Coefficient of Determination (R²): {r_squared:.4f}")
plt.figure(figsize=(10, 6))
plt.scatter(elly_times_data, elly_distances_data, color='red', s=40, label='Original Statcast Data (0-90ft)', zorder=3)
plt.plot(times, distances, color='darkblue', lw=2.5, label='Keller-Tibshirani Model Fit')
plt.xlabel('Time (seconds)')
plt.ylabel('Distance (feet)')
plt.title("Elly Sprint Speed Fitted Curve", fontsize=12, pad=15)
plt.xlim(0, 10)
plt.ylim(0, 300)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc='upper left')
plt.show()