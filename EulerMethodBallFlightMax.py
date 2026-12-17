import numpy as np
import matplotlib.pyplot as plt

exit_velo = 119.2 * 0.44704       # meters per second (119.2 mph)
launch_angle = np.radians(30.0)   # radians
drag_coefficient = 0.3519
air_density = 1.225               # kg/m^3
baseball_mass = 0.145             # kg
baseball_radius = 0.037           # meters
baseball_cross_section_area = np.pi * (baseball_radius**2)  # m^2
g = 9.81                          # acceleration due to gravity (m/s^2)
ball_x_velocity = exit_velo * np.cos(launch_angle)
ball_y_velocity = exit_velo * np.sin(launch_angle)
drag_factor = (air_density * drag_coefficient * baseball_cross_section_area) / (2 * baseball_mass)

dt = 0.001          # time step in seconds (1 millisecond)
x = 0.0             # initial x in meters
y = 0.762           # initial y in meters (2.5 feet)
t = 0.0             # initial time

x_history = [x]
y_history = [y]

while y >= 0:
    ball_velocity = np.sqrt(ball_x_velocity**2 + ball_y_velocity**2)
    ball_x_acceleration = -drag_factor * ball_velocity * ball_x_velocity
    ball_y_acceleration = -drag_factor * ball_velocity * ball_y_velocity - g
    x += ball_x_velocity * dt
    y += ball_y_velocity * dt
    ball_x_velocity += ball_x_acceleration * dt
    ball_y_velocity += ball_y_acceleration * dt
    t += dt
    if y >= 0:
        x_history.append(x)
        y_history.append(y)

range_ft = x * 3.28084 # Convert meters back to feet

print(f"Final Distance (With Drag): {range_ft:.2f} feet")
print(f"Total Hang Time: {t:.2f} seconds")

plt.figure(figsize=(10, 5))
plt.plot(np.array(x_history) * 3.28084, np.array(y_history) * 3.28084, label="Ball Flight", color="crimson", lw=2)
plt.title("Blasted Baseball Ballistic Trajectory (119.2 mph at 30°)")
plt.xlabel("Distance (feet)")
plt.ylabel("Height (feet)")
plt.legend()
plt.grid(True)
plt.show()