# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression

def make_data(n, slope, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, 1))
    y = slope * x[:, 0] + rng.normal(0, 1, n)
    return x, y

# %% setup
# Dataset A is what we care about. Dataset B is slightly different.
X_test, y_test = make_data(100_000, slope=2.0, seed=0)

# %% modelling
n_runs = 200
n_a = 100
sample_sizes = [0, 20, 100, 1000, 10000]
rows = []

for n_b in sample_sizes:
    for run in range(n_runs):
        X_a, y_a = make_data(n_a, slope=2.0, seed=2 * run + 1)
        X_b, y_b = make_data(n_b, slope=1.5, seed=2 * run + 2)
        model = LinearRegression().fit(np.vstack([X_a, X_b]),
                                       np.concatenate([y_a, y_b]))
        mse = np.mean((model.predict(X_test) - y_test) ** 2)
        rows.append({'n_b': n_b, 'run': run, 'mse': mse})

df = pd.DataFrame(rows)
baseline_mse = df.loc[df['n_b'] == 0, 'mse'].mean()

# %% plot
fig, ax = plt.subplots()
sns.lineplot(
    data=df[df['n_b'] > 0], x='n_b', y='mse',
    marker='o', errorbar='sd', label='Dataset A + Dataset B', ax=ax,
)
ax.axhline(baseline_mse, color='black', linestyle='--', label='Dataset A only (n_B = 0)')
ax.set_xscale('log')
ax.set_xlabel('Number of samples from dataset B')
ax.set_ylabel('Test MSE on dataset A')
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.show()
fig.savefig('plots/sampling_bias.png')
