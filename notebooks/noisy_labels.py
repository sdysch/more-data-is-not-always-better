# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier

# %% setup data
X_test, y_test = make_moons(20000, noise=0.3, random_state=42)
missed = 0.4
n_seeds = 10
n_jobs = 6
sample_sizes = [0, 100, 1000, 10000, 100000]
rows = []

# %% modelling
for n_noisy in sample_sizes:
    for seed in range(n_seeds):
        # setup data
        X_clean, y_clean = make_moons(1000, noise=0.3, random_state=seed)
        X_new, y_new = make_moons(max(n_noisy, 1), noise=0.3, random_state=seed + 100)
        X_new, y_new = X_new[:n_noisy], y_new[:n_noisy]

        # flip labels
        rng = np.random.default_rng(seed)
        y_new[(y_new == 1) & (rng.random(n_noisy) < missed)] = 0

        # fit and eval model
        model = RandomForestClassifier(min_samples_leaf=20, random_state=0, n_jobs=n_jobs)
        model.fit(np.vstack([X_clean, X_new]), np.concatenate([y_clean, y_new]))
        score = 100 * model.score(X_test, y_test)
        rows.append({'n_noisy': n_noisy, 'seed': seed, 'accuracy': score})

df = pd.DataFrame(rows)
baseline_accuracy = df.loc[df['n_noisy'] == 0, 'accuracy'].mean()

# %% plot
fig, ax = plt.subplots()
sns.lineplot(
    data=df[df['n_noisy'] > 0],
    x='n_noisy',
    y='accuracy',
    marker='o',
    errorbar='sd',
    label='Clean + mislabeled data',
    ax=ax,
)
ax.axhline(baseline_accuracy, color='black', linestyle='--', label='Clean data only')
ax.set_xscale('log')
ax.set_xlabel('Number of mislabeled samples added')
ax.set_ylabel('Test accuracy (%)')
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.show()
fig.savefig('plots/noisy_labels.png')
