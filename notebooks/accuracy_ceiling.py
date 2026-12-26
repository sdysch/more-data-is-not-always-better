# %%
import pandas as pd

from sklearn.base import clone
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

import seaborn as sns
import matplotlib.pyplot as plt

# %% setup common testing dataset
noise = 0.2
X_test, y_test = make_moons(20000, noise=noise, random_state=42)

# %% plot data
fig, ax = plt.subplots()
sns.scatterplot(x=X_test[:, 0], y=X_test[:, 1], hue=y_test,ax=ax)
fig.show()

# %% model params
n_jobs = 6
sample_sizes = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
models = [
    LogisticRegression(random_state=1),
    RandomForestClassifier(min_samples_leaf=20, random_state=1, n_jobs=n_jobs),
    HistGradientBoostingClassifier(random_state=1),
]

# %% run toys
n_seeds = 50
rows = []
for n in sample_sizes:
    for model in models:
        for seed in range(n_seeds):
            X_train, y_train = make_moons(n, noise=noise, random_state=seed)
            score = clone(model).fit(X_train, y_train).score(X_test, y_test)
            rows.append({
                'n': n,
                'model': type(model).__name__,
                'seed': seed,
                'score': score,
            })
df = pd.DataFrame(rows)

# %% aggregate results
fig, ax = plt.subplots()
sns.lineplot(
    data=df, x='n', y='score', hue='model',
    marker='o', errorbar='sd', ax=ax,
)
ax.axhline(1.0, color='black', linestyle='--', label='100% accuracy')
ax.set_xscale('log')
ax.set_xlabel('Number of data points')
ax.set_ylabel('Model accuracy')
ax.legend(title='model')
fig.show()
fig.savefig('plots/accuracy_ceiling.png')
