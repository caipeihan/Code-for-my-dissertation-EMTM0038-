import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

planet_range = range(1, 31, 2)
durations = []

for N in planet_range:

    semi_major_axis_mu, semi_major_axis_sigma = 0.04, 0.02
    orbital_period_mu, orbital_period_sigma = 10.0, 5.0
    radius_mu, radius_sigma = 1.2, 0.4
    mass_mu, mass_sigma = 1.5, 0.8
    np.random.seed(42)
    semi_major_axis = np.random.normal(semi_major_axis_mu, semi_major_axis_sigma, N)
    orbital_period = np.random.normal(orbital_period_mu, orbital_period_sigma, N)
    radius = np.random.normal(radius_mu, radius_sigma, N)
    mass = np.random.normal(mass_mu, mass_sigma, N)
    semi_major_axis = np.clip(semi_major_axis, 0.01, 0.09)
    orbital_period = np.clip(orbital_period, 1, 40)
    radius = np.clip(radius, 0.5, 2.5)
    mass = np.clip(mass, 0.1, 4.0)


    p_transmit_base = 0.3
    max_dist = 0.15
    infection_duration = 20


    def create_weighted_network(a, max_dist=0.15):
        N = len(a)
        network = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                if i != j:
                    dist = abs(a[i] - a[j])
                    if dist < max_dist:
                        network[i][j] = 1
        return network

    network = create_weighted_network(semi_major_axis, max_dist=max_dist)
    Z1 = 4.272061
    Z2 = 3.351778

    def calculate_weight(i, j):
        T_i = orbital_period[i]
        T_j = orbital_period[j]
        R_j = radius[j]
        M_j = mass[j]
        a_i = semi_major_axis[i]
        a_j = semi_major_axis[j]
        distance_factor = 1 - (abs(a_i - a_j) / max_dist)
        w = (1 / (T_i + T_j)) * (R_j ** 2 / Z1) * (1 + (M_j / R_j) / Z2) * distance_factor
        return w

    def simulate_ABM(states, network, p_transmit_base, infection_duration, max_steps=50):
        infection_timer = np.zeros(len(states), dtype=int)
        infection_timer[states == 1] = infection_duration
        history = [states.copy()]
        for step in range(max_steps):
            new_states = states.copy()
            new_timer = infection_timer.copy()
            for i, state in enumerate(states):
                if state == 1:
                    neighbors = np.where(network[i] > 0)[0]
                    for neighbor in neighbors:
                        if states[neighbor] == 0:
                            p_effective = p_transmit_base * calculate_weight(i, neighbor)
                            p_effective = min(p_effective, 1)
                            if np.random.rand() < p_effective:
                                new_states[neighbor] = 1
                                new_timer[neighbor] = infection_duration
                    new_timer[i] -= 1
                    if new_timer[i] == 0:
                        new_states[i] = 2
            states = new_states.copy()
            infection_timer = new_timer.copy()
            history.append(states.copy())
            if np.sum(new_states == 1) == 0:
                break
        return history, len(history) - 1


    num_simulations = 200
    N_seeds = N
    all_durations = []
    for seed in range(N_seeds):
        seed_durations = []
        for _ in range(num_simulations):
            initial_states = np.zeros(N, dtype=int)
            initial_states[seed] = 1
            history, duration = simulate_ABM(initial_states, network, p_transmit_base, infection_duration)
            seed_durations.append(duration)
        all_durations.extend(seed_durations)
    avg_duration = np.mean(all_durations)
    durations.append(avg_duration)


for N, D in zip(planet_range, durations):
    print(f"N = {N}, D = {D:.4f}")




x = np.array(list(planet_range), dtype=float)
y = np.array(durations, dtype=float)

lnx = np.log(x)
beta_hat, alpha_hat = np.polyfit(lnx, y, 1)
y_pred = alpha_hat + beta_hat * lnx


ss_res = np.sum((y - y_pred)**2)
ss_tot = np.sum((y - y.mean())**2)
r2 = 1 - ss_res/ss_tot
print(f"alpha = {alpha_hat:.2f}, beta = {beta_hat:.2f}, R^2 = {r2:.3f}")


N_smooth = np.linspace(x.min(), x.max(), 200)
y_smooth = alpha_hat + beta_hat * np.log(N_smooth)


plt.figure(figsize=(8,5))
plt.plot(x, y, 'o', label="Simulation (mean)")
plt.plot(N_smooth, y_smooth, '-', color='black', label="Log-linear fit")
plt.xlabel("Number of Planets")
plt.ylabel("Average Infection Duration")
plt.title("System Size vs Infection Duration")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()











plt.figure(figsize=(8,5))
plt.plot(planet_range, durations, marker='o')
plt.xlabel("Number of Planets")
plt.ylabel("Average Infection Duration")
plt.title("System Size vs Infection Duration")
plt.grid(True)
plt.tight_layout()
plt.show()
