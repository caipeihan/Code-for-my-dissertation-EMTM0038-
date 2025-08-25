import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ======================
# 1. System data
# ======================
semi_major_axis = [0.01111, 0.01521, 0.02144, 0.02817, 0.03710, 0.04510, 0.06194]
orbital_period = [1.510871, 2.421823, 4.04961, 6.099615, 9.206609, 12.35294, 18.766]
radius = [1.086, 1.056, 0.772, 0.918, 1.045, 1.127, 0.773]
mass = [0.85, 1.38, 0.41, 0.62, 0.68, 1.34, 0.331]

# ======================
# 2. Model parameters
# ======================
p_transmit_base = 0.3
max_dist = 0.15
infection_duration = 20

# ======================
# 3. Build weighted network
# ======================
def create_weighted_network(a, max_dist=0.15):
    N = len(a)
    network = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                dist = abs(a[i] - a[j])
                if dist < max_dist:
                    network[i][j] = 1 - (dist / max_dist)
    return network

network = create_weighted_network(semi_major_axis, max_dist=max_dist)
Z1 = 4.272061
Z2 = 3.351778

# ======================
# 4. Transmission weight function
# ======================
# ======================
# 4. Transmission weight function
# ======================
def calculate_weight(i, j):
    T_i = orbital_period[i]
    T_j = orbital_period[j]
    R_j = radius[j]
    M_j = mass[j]
    a_i = semi_major_axis[i]
    a_j = semi_major_axis[j]
    dist = abs(a_i - a_j)


    if dist >= max_dist:
        return 0.0


    distance_factor = max(0.0, 1 - (dist / max_dist))
    w = (1 / (T_i + T_j)) * (R_j**2 / Z1) * (1 + (M_j / R_j) / Z2) * distance_factor
    return w

# ======================
# 5. ABM simulation (one run)
# ======================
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

# ======================
# 6. Multi-seed statistics
# ======================
def run_seeded_simulations(num_simulations=1000):
    N = len(semi_major_axis)
    df_list = []
    for seed in range(N):
        infection_counts = np.zeros(N)
        duration_list = []
        global_max_infected = 0
        for _ in range(num_simulations):
            initial_states = np.zeros(N, dtype=int)
            initial_states[seed] = 1  # Current seed is infection source
            history, duration = simulate_ABM(initial_states, network, p_transmit_base, infection_duration)
            final_state = history[-1]
            infection_counts += (final_state != 0)
            max_infected_this_run = max([np.sum(step == 1) for step in history])
            if max_infected_this_run > global_max_infected:
                global_max_infected = max_infected_this_run
            duration_list.append(duration)
        infection_probabilities = infection_counts / num_simulations
        average_duration = np.mean(duration_list)
        for i in range(N):
            if i != seed:
                df_list.append({
                    'Initial_Seed': f'Planet {seed+1}',
                    'Target_Planet': f'Planet {i+1}',
                    'Infection_Probability': infection_probabilities[i],
                    'Average_Duration': average_duration,
                    'Max_Simultaneous_Infected': global_max_infected
                })
    final_df = pd.DataFrame(df_list)
    return final_df

# ======================
# 7. Run simulation
# ======================
num_simulations = 1000
final_df = run_seeded_simulations(num_simulations=num_simulations)

# ======================
# 8. Output table and save
# ======================
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.max_rows', None)
print(final_df.to_string(index=False))
final_df.to_csv("seeded_infection_results.csv", index=False)

# ======================
# 8b. Summarize system-level statistics
# ======================
def summarize_system(final_df):
    N = len(semi_major_axis)
    avg_duration = final_df["Average_Duration"].mean()
    avg_infection_prob = final_df["Infection_Probability"].mean()
    max_simul_infected = final_df["Max_Simultaneous_Infected"].max()
    summary = {
        "System": "TRAPPIST-1",
        "Num_Planets": N,
        "Avg_Duration": round(avg_duration, 2),
        "Avg_Infection_Prob": round(avg_infection_prob, 3),
        "Max_Simultaneous_Infected": int(max_simul_infected)
    }
    return summary

summary_stats = summarize_system(final_df)
print("\n=== System-level Summary ===")
for k, v in summary_stats.items():
    print(f"{k}: {v}")

# ======================
# 9. Draw infection probability heatmap
# ======================
N = len(semi_major_axis)
heatmap = np.full((N, N), np.nan)  # Main diagonal set to nan

for idx, row in final_df.iterrows():
    seed = int(row['Initial_Seed'].split()[-1]) - 1
    target = int(row['Target_Planet'].split()[-1]) - 1
    heatmap[seed, target] = row['Infection_Probability']

labels = [f"P{i+1}" for i in range(N)]

plt.figure(figsize=(7, 6))
sns.heatmap(
    heatmap,
    annot=True,
    fmt=".2f",
    cmap="YlOrRd",
    xticklabels=labels,
    yticklabels=labels,
    square=True,
    linewidths=0.5,
    cbar_kws={'label': 'Infection Probability'}
)
plt.xlabel("Target Planet")
plt.ylabel("Initial Seed")
plt.title("Infection Probability Heatmap (Trappist-1)")
plt.tight_layout()
plt.savefig("Trappist-1_infection_heatmap.png", dpi=300)
plt.show()

# ======================
# 10. Weighted transmission probability heatmap
# ======================
weights_matrix = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        if i != j:
            weights_matrix[i, j] = calculate_weight(i, j)

plt.figure(figsize=(7, 6))
sns.heatmap(
    weights_matrix,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    xticklabels=labels,
    yticklabels=labels,
    square=True,
    linewidths=0.5,
    cbar_kws={'label': 'Weighted Transmission Probability'}
)
plt.xlabel("Target Planet")
plt.ylabel("Source Planet")
plt.title("Weighted Transmission Probability Matrix (Trappist-1)")
plt.tight_layout()
plt.savefig("kepler11_weighted_matrix.png", dpi=300)
plt.show()
