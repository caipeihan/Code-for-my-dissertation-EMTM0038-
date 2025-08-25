import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

N = 15
radius_mu, radius_sigma = 1.2, 0.4
mass_mu, mass_sigma = 1.5, 0.8

GAP_CSV = "pooled_delta_a_ge5.csv"
A1_CSV = "pooled_a_min_ge5.csv"


def make_empirical_sampler(series, rng):
    arr = pd.to_numeric(pd.Series(series), errors="coerce").dropna().values
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None

    def sampler():
        return float(rng.choice(arr))

    return sampler


def load_empirical_gap_sampler(gap_csv, rng, winsor_q=None):
    g = pd.read_csv(gap_csv)
    col = g.columns[0]
    s = pd.to_numeric(g[col], errors="coerce").dropna()
    s = s[s > 0]
    if winsor_q is not None and 0 < winsor_q < 0.5 and len(s):
        lo, hi = s.quantile(winsor_q), s.quantile(1 - winsor_q)
        s = s.clip(lower=lo, upper=hi)
    return make_empirical_sampler(s, rng)


def generate_sequential_a_empirical_gap(
        n_planets,
        rng,
        a1_mu=0.05, a1_sigma=0.01,
        gap_sampler=None,
        min_gap=0.0005,
        max_a=0.14,
        g_cap=None
):
    a1 = float(rng.normal(loc=a1_mu, scale=a1_sigma))
    a1 = max(0.01, a1)

    a = [a1]
    for _ in range(n_planets - 1):
        if gap_sampler is None:
            raise ValueError("gap_sampler is empty. Call load_empirical_gap_sampler() first.")
        gap = float(gap_sampler())
        if g_cap is not None:
            gap = min(gap, g_cap)
        gap = max(min_gap, gap)
        nxt = a[-1] + gap
        if max_a is not None and nxt > max_a:
            nxt = max_a
        a.append(nxt)
    return np.array(a, dtype=float)


rng = np.random.default_rng(42)

gap_sampler = load_empirical_gap_sampler(GAP_CSV, rng, winsor_q=0.02)

semi_major_axis = generate_sequential_a_empirical_gap(
    n_planets=N,
    rng=rng,
    a1_mu=0.05, a1_sigma=0.01,
    gap_sampler=gap_sampler,
    max_a=0.14,
    g_cap=None
)

orbital_period = 365.25 * (semi_major_axis ** 1.5)

radius = np.clip(rng.normal(radius_mu, radius_sigma, N), 0.5, 2.5)
mass = np.clip(rng.normal(mass_mu, mass_sigma, N), 0.1, 4.0)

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


def run_seeded_simulations(num_simulations=1000):
    N = len(semi_major_axis)
    df_list = []

    for seed in range(N):
        infection_counts = np.zeros(N)
        duration_list = []
        global_max_infected = 0

        for _ in range(num_simulations):
            initial_states = np.zeros(N, dtype=int)
            initial_states[seed] = 1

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
                    'Initial_Seed': f'Planet {seed + 1}',
                    'Target_Planet': f'Planet {i + 1}',
                    'Infection_Probability': infection_probabilities[i],
                    'Average_Duration': average_duration,
                    'Max_Simultaneous_Infected': global_max_infected
                })

    final_df = pd.DataFrame(df_list)
    return final_df


num_simulations = 1000
final_df = run_seeded_simulations(num_simulations=num_simulations)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.max_rows', None)

print(final_df.to_string(index=False))
final_df.to_csv("seeded_infection_results.csv", index=False)


def summarize_system(final_df):
    N = len(semi_major_axis)
    avg_duration = final_df["Average_Duration"].mean()
    avg_infection_prob = final_df["Infection_Probability"].mean()
    max_simul_infected = final_df["Max_Simultaneous_Infected"].max()
    summary = {
        "System": "Synthetic System",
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

prob_matrix = np.full((N, N), np.nan)
for idx, row in final_df.iterrows():
    seed = int(row['Initial_Seed'].split()[-1]) - 1
    target = int(row['Target_Planet'].split()[-1]) - 1
    prob_matrix[seed, target] = row['Infection_Probability']

np.fill_diagonal(prob_matrix, 0)
labels = [f"P{i + 1}" for i in range(N)]

plt.figure(figsize=(9, 7))
sns.heatmap(
    prob_matrix, annot=True, fmt=".2f", cmap="YlOrRd",
    xticklabels=labels, yticklabels=labels,
    square=True, linewidths=.5, cbar_kws={'label': 'Infection Probability'}
)
plt.xlabel('Target Planet')
plt.ylabel('Initial Seed')
plt.title('Infection Probability Heatmap')
plt.tight_layout()
plt.savefig("infection_probability_heatmap.png", dpi=300)
plt.show()

W = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        if i != j:
            W[i, j] = calculate_weight(i, j)

eigvals, eigvecs = np.linalg.eig(W)
max_eig_idx = np.argmax(np.real(eigvals))
principal_eigvec = np.real(eigvecs[:, max_eig_idx])
centrality = np.abs(principal_eigvec)
centrality = centrality / centrality.sum()

avg_inf_prob = np.zeros(N)
for seed in range(N):
    mask = final_df['Initial_Seed'] == f'Planet {seed + 1}'
    avg_inf_prob[seed] = final_df.loc[mask, 'Infection_Probability'].mean()

plt.figure(figsize=(7, 5))
plt.scatter(centrality, avg_inf_prob, s=70)
for i in range(N):
    plt.text(centrality[i], avg_inf_prob[i], f"P{i + 1}", fontsize=9, ha='right', va='bottom')

plt.xlabel("Eigenvector Centrality")
plt.ylabel("Avg. Infection Probability (as seed)")
plt.title("Node Centrality vs Infection Probability")
plt.tight_layout()
plt.savefig("centrality_vs_infection.png", dpi=300)
plt.show()
