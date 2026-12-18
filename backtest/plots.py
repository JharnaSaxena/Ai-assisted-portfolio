"""Figures for the report. Each function saves one PNG and returns its path."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def cumulative_growth(returns, path, title):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, r in returns.items():
        ax.plot(r.index, (1 + r).cumprod(), label=name, linewidth=2 if name != "Nifty50" else 1,
                linestyle="--" if name == "Nifty50" else "-")
    ax.axhline(1, color="black", linewidth=0.5)
    ax.set(title=title, xlabel="Decision week", ylabel="Growth of 1")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, path)


def drawdowns(returns, path, title):
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, r in returns.items():
        wealth = (1 + r).cumprod()
        ax.plot(r.index, (wealth / wealth.cummax() - 1) * 100, label=name, linewidth=1.5)
    ax.set(title=title, xlabel="Decision week", ylabel="Drawdown (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, path)


def weights_area(weights, path, title):
    fig, ax = plt.subplots(figsize=(10, 4))
    weights.plot.area(ax=ax, alpha=0.85, linewidth=0)
    ax.set(title=title, xlabel="Decision week", ylabel="Weight", ylim=(0, 1))
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    return _save(fig, path)
