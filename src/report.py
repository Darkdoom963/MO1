import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bar(labels, values, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)