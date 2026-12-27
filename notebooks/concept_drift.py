# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# %% setup
rng = np.random.default_rng(42)

def old_trend(X, n_samples):
    return 2. * X + rng.normal(0, 2, n_samples)

def new_trend(X, n_samples):
    return 5 + old_trend(X, n_samples)

# %% fixed test set from the old period (shared across seeds)
X_test = rng.uniform(0, 10, 10000)
y_test = old_trend(X_test, 10000)

# %% modelling: fixed clean history, growing amount of drifted data
n_seeds = 30
n_old = 500
sample_sizes = np.linspace(0, 10000, 51, dtype=int)

rows = []
for seed in range(n_seeds):
    X_old = rng.uniform(0, 10, n_old)
    y_old = old_trend(X_old, n_old)

    X_new = rng.uniform(0, 10, sample_sizes[-1])
    y_new = new_trend(X_new, sample_sizes[-1])

    for n_new in sample_sizes:
        X_train = np.concatenate([X_old, X_new[:n_new]])
        y_train = np.concatenate([y_old, y_new[:n_new]])

        model = LinearRegression()
        model.fit(X_train.reshape(-1, 1), y_train)
        mse = mean_squared_error(y_test, model.predict(X_test.reshape(-1, 1)))
        rows.append({'n_new': n_new, 'seed': seed, 'mse': mse})

df = pd.DataFrame(rows)
baseline_mse = df.loc[df['n_new'] == 0, 'mse'].mean()

# %% plot
fig, ax = plt.subplots()
sns.lineplot(
    data=df, x='n_new', y='mse', errorbar=('ci', 95),
    label='Old + new period data', ax=ax,
)
ax.axhline(baseline_mse, color='black', linestyle='--', label='Old period only')
ax.set_xlabel('Additional samples from the new period')
ax.set_ylabel('Test MSE on the old trend')
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.show()
fig.savefig('plots/concept_drift.png')
