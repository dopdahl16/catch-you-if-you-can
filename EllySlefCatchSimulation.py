import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, brentq
from scipy.integrate import solve_ivp

elly_distances_data = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90])
elly_times_data = np.array([0.00, 0.52, 0.80, 1.05, 1.26, 1.47, 1.66, 1.85, 2.02, 2.20, 2.37, 2.53, 2.70, 2.86, 3.01, 3.17, 3.33, 3.49, 3.67])
elly_max_speed = 30.5

# Given time, returns the distance ran using the Keller-Tibshirani model, integrated twice to get distance from acceleration
def keller_tibshirani_distance_model(t, tau):
    return elly_max_speed * t - elly_max_speed * tau * (1 - np.exp(-t / tau))

# Initial Guess: tau 2.5 seconds
params, _ = curve_fit(keller_tibshirani_distance_model, elly_times_data, elly_distances_data, p0=[2.5])
tau_fitted = params[0]

def sprint_time_for_target_distance(target_distance_ft):
    time_intercept_equation  = lambda t: keller_tibshirani_distance_model(t, tau_fitted) - target_distance_ft
    return brentq(time_intercept_equation , 0.0, 30.0)

# Constants and initial conditions
# exit_velo = 119.2 * 0.44704       # meters per second (119.2 mph)
exit_velo = 101.2 * 0.44704       # meters per second (101.2 mph)
launch_angle = np.radians(30.0)   # radians
drag_coefficient = 0.3519
air_density = 1.225               # kg/m^3
baseball_mass = 0.145             # kg
baseball_radius = 0.037           # meters
baseball_cross_section_area = np.pi * (baseball_radius**2)  # m^2
g = 9.81
ball_x_velocity = exit_velo * np.cos(launch_angle)
ball_y_velocity = exit_velo * np.sin(launch_angle)
drag_factor = (air_density * drag_coefficient * baseball_cross_section_area) / (2 * baseball_mass)
dt = 0.001            # time step in seconds
x_0 = 0.0             # initial x in meters
y_0 = 0.762           # initial y in meters (2.5 feet)
t_0 = 0.0             # initial time
# test_angles = np.linspace(0, 89.9, 2000)
test_angles = np.linspace(-89.9, 89.9, 2000)

# Results Tracking Variables
optimal_angle = 0
max_ball_distance = 0
optimal_hang_time = 0

# derivative function for solve_ivp
def projectile_derivatives(t, state):
    x, y, vx, vy = state
    v = np.sqrt(vx**2 + vy**2)
    return [vx, vy, -drag_factor * vx * v, -g - drag_factor * vy * v]

# halt function for solve_ivp
def hit_ground_event(t, state):
    return state[1]
hit_ground_event.terminal = True
hit_ground_event.direction = -1

for angle in test_angles:
    theta = np.radians(angle)
    initial_state = [x_0, y_0, exit_velo * np.cos(theta), exit_velo * np.sin(theta)]
    
    # numerical integration
    solution = solve_ivp(projectile_derivatives, (0, 30.0), initial_state, events=hit_ground_event, rtol=1e-6, atol=1e-8)
    
    if solution.t_events[0].size > 0:
        hang_time = solution.t_events[0][0]
        ball_distance = solution.y_events[0][0][0] * 3.28084  # landing position converted to feet
        
        # root finder to find Elly's run time for this distance
        elly_run_time = sprint_time_for_target_distance(ball_distance)
        
        if hang_time >= elly_run_time:
            if ball_distance > max_ball_distance:
                max_ball_distance = ball_distance
                optimal_angle = angle
                optimal_hang_time = hang_time

print("--- Integrated Optimization Solution ---")
print(f"Optimal Launch Angle:       {optimal_angle:.2f} degrees")
print(f"Maximized Catch Distance:   {max_ball_distance:.2f} feet")
print(f"Ball Hang Time:             {optimal_hang_time:.2f} seconds")

# track the ball's trajectory across all launch angles
all_ball_distances = []
all_hang_times = []

for angle in test_angles:
    theta = np.radians(angle)
    initial_state = [x_0, y_0, exit_velo * np.cos(theta), exit_velo * np.sin(theta)]
    solution = solve_ivp(projectile_derivatives, (0, 30.0), initial_state, events=hit_ground_event, rtol=1e-6, atol=1e-8)
    if solution.t_events[0].size > 0:
        all_hang_times.append(solution.t_events[0][0])
        all_ball_distances.append(solution.y_events[0][0][0] * 3.28084)

all_ball_distances = np.array(all_ball_distances)
all_hang_times = np.array(all_hang_times)
sprint_times = np.vectorize(sprint_time_for_target_distance)
distance_range = np.linspace(0, 450, 500)
elly_sprint_timeline = sprint_times(distance_range)

plt.figure(figsize=(11, 6.5))
plt.plot(distance_range, elly_sprint_timeline, 
         label=f"Elly's Sprint Timeline", color="teal", lw=2.5, zorder=2)

sort_distances = np.argsort(all_ball_distances)
plt.plot(all_ball_distances[sort_distances], all_hang_times[sort_distances], 
         label="Ball Flight Profiles (All Launch Angles)", color="crimson", lw=2.5, zorder=1)

plt.scatter(max_ball_distance, optimal_hang_time, color="black", s=100, zorder=5)
plt.annotate(f"The Intercept\n({max_ball_distance:.1f} ft at {optimal_hang_time:.2f}s @ {optimal_angle:.1f}°)", 
             xy=(max_ball_distance, optimal_hang_time), 
             xytext=(max_ball_distance - 120, optimal_hang_time + 1.2),
             arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=6),
             fontsize=10, weight='bold')

plt.fill_between(all_ball_distances[sort_distances], all_hang_times[sort_distances], 
                 sprint_times(all_ball_distances[sort_distances]), 
                 where=(all_hang_times[sort_distances] >= sprint_times(all_ball_distances[sort_distances])), 
                 color='blue', alpha=0.5, label='Catchable Flights')

plt.title("Elly's Self-Catch", fontsize=13, pad=15, weight='bold')
plt.xlabel("Distance from Home Plate (Feet)", fontsize=11)
plt.ylabel("Time Elapsed (Seconds)", fontsize=11)
plt.xlim(0, 450)
plt.ylim(0, 11)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="upper left", fontsize=10)
plt.tight_layout()
plt.show()
