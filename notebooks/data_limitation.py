# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

rng = np.random.default_rng(42)

def make_data(n, x_high=3, noise=0.0):
    """Two classes, curved boundary. noise = share of randomly flipped labels."""
    X = rng.uniform(-3, 3, size=(n, 2))
    X[:, 0] = rng.uniform(-3, x_high, size=n)
    y = (X[:, 1] > np.sin(2 * X[:, 0])).astype(int)
    flip = rng.random(n) < noise
    y[flip] = 1 - y[flip]
    return X, y


# %% get data
noise = 0.15
X_val, y_val = make_data(20_000, noise=noise)
X, y = make_data(100_000, noise=noise)

# %% plot data
fig, ax = plt.subplots(2, 1, figsize=(6, 9), sharex=True, sharey=True)

x = np.linspace(-3, 3, 400)
for i, _noise in enumerate([0.0, noise]):
    X_plot, y_plot = make_data(1_000, noise=_noise)
    sns.scatterplot(
        x=X_plot[:, 0],
        y=X_plot[:, 1],
        hue=y_plot,
        style=y_plot,
        markers={0: "o", 1: "^"},
        palette={0: "#2a78d6", 1: "#eb6834"},
        s=18,
        ax=ax[i],
        legend=(i == 0)
    )
    sns.lineplot(
        x=x,
        y=np.sin(2 * x),
        color="black",
        lw=2,
        ax=ax[i],
        label="true boundary" if i == 0 else None
    )
    ax[i].set(
        title=f"noise = {_noise:.0%}",
        xlabel="feature 1",
        ylabel="feature 2"
    )

sns.move_legend(ax[0], "lower center", bbox_to_anchor=(0.5, 1.08),
                ncol=3, frameon=False, title=None)
fig.tight_layout()
fig.savefig("plots/data_limitation_data.png", dpi=160, bbox_inches="tight")

# %% modelling
def rf(): return RandomForestClassifier(min_samples_leaf=5, random_state=0)
models = [
    ("logistic", LogisticRegression),
    ("forest", rf)
]
rows = []
for name, new_model in models:
    for n in [100, 250, 500, 1_000, 2_000, 8_000, 10_000, 100_000]:
        m = new_model().fit(X[:n], y[:n])
        rows.append({'name': name, 'n': n, 'train_accuracy': m.score(X[:n], y[:n]), 'val_accuracy': m.score(X_val, y_val)})
df = pd.DataFrame(rows)

# %% plot results
df_long = df.melt(
    id_vars=['name', 'n'],
    value_vars=['train_accuracy', 'val_accuracy'],
    var_name='split', value_name='accuracy',
)
df_long['split'] = df_long['split'].map({
    'train_accuracy': 'train', 'val_accuracy': 'validation',
})

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, name in zip(axes, ['logistic', 'forest']):
    sns.lineplot(
        data=df_long[df_long['name'] == name], x='n', y='accuracy',
        hue='split', style='split', dashes={'train': (4, 2), 'validation': ()},
        marker='o', ax=ax, legend=(ax is axes[0]),
    )
    ax.axhline(1 - noise, color='black', linestyle='--',
               label=f'label-noise ceiling ({1 - noise:.0%})')
    ax.set_xscale('log')
    ax.set_xlabel('Number of training samples')
    ax.set_title(name)
    ax.grid(True, alpha=0.3)
    if ax is axes[0]:
        ax.set_ylabel('Accuracy')
        ax.legend()
fig.tight_layout()
fig.show()
fig.savefig('plots/data_limitation.png')
