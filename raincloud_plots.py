import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# 1. Загружаем посчитанные метрики
metrics_df = pd.read_csv("all_models_metrics.csv")

metric_cols = [
    "AUC", "AUPR",
    "max_(SN+SP)/2", "max_MCC",
    "max_ACC", "max_F1",
    "max_SN", "max_SP"
]

titles = {
    "AUC": "ROC-AUC",
    "AUPR": "PR-AUC (AUPR)",
    "max_(SN+SP)/2": "Max Balanced Accuracy (SN+SP)/2",
    "max_MCC": "Max Matthews Correlation (MCC)",
    "max_ACC": "Max Accuracy (ACC)",
    "max_F1": "Max F1-score",
    "max_SN": "Max Sensitivity (SN)",
    "max_SP": "Max Specificity (SP)"
}

# Академическая палитра в стиле Nature (NPG - Nature Publishing Group)
NPG_COLORS = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4"]

models = sorted(metrics_df["model"].unique())
# Сортируем модели так, чтобы первая по алфавиту была сверху
models_rev = models[::-1]

# Настраиваем строгую журнальную типографику
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.color": "#333333",
    "ytick.color": "#333333"
})

# Делаем крупную сетку 4x2 (каждый график просторный)
fig, axes = plt.subplots(4, 2, figsize=(16, 22))
axes = axes.flatten()

np.random.seed(42)  # чтобы разброс точек был аккуратным и воспроизводимым

for idx, metric in enumerate(metric_cols):
    ax = axes[idx]
    
    # Определяем границы по оси X
    if metric == "max_MCC":
        xmin, xmax = -0.35, 1.05
        ax.axvline(0.0, color="#888888", linestyle="--", linewidth=1, zorder=1)
    else:
        xmin, xmax = 0.0, 1.05
        if metric in ["AUC", "max_(SN+SP)/2"]:
            ax.axvline(0.5, color="#888888", linestyle="--", linewidth=1, zorder=1)

    for y_pos, model in enumerate(models_rev):
        color = NPG_COLORS[y_pos % len(NPG_COLORS)]
        vals = metrics_df[metrics_df["model"] == model][metric].dropna().values
        
        if len(vals) == 0:
            continue

        # --- 1. "ОБЛАКО" (Half-Violin / KDE) ---
        # Рисуем только если значения не все одинаковые (иначе KDE не строится)
        if np.std(vals) > 1e-5:
            kde = gaussian_kde(vals, bw_method=0.35)
            x_grid = np.linspace(vals.min(), vals.max(), 200)
            density = kde(x_grid)
            # Нормируем высоту облака, чтобы оно занимало аккуратные 0.38 единицы вверх
            density = density / density.max() * 0.38
            
            ax.fill_between(
                x_grid, y_pos + 0.06, y_pos + 0.06 + density,
                color=color, alpha=0.55, edgecolor=color, linewidth=1.2, zorder=3
            )
        else:
            # Если все точки в одном значении (например, 1.0), рисуем аккуратную вертикальную черту
            ax.plot([vals[0], vals[0]], [y_pos + 0.06, y_pos + 0.35], color=color, linewidth=2.5, zorder=3)

        # --- 2. "ЗОНТИК" (Тонкий Boxplot прямо на базовой линии) ---
        bp = ax.boxplot(
            vals,
            positions=[y_pos],
            vert=False,
            widths=0.08,
            patch_artist=True,
            showfliers=False,
            zorder=4,
            boxprops=dict(facecolor=color, edgecolor="#222222", alpha=0.85, linewidth=1),
            medianprops=dict(color="white", linewidth=1.8),
            whiskerprops=dict(color="#222222", linewidth=1),
            capprops=dict(color="#222222", linewidth=1)
        )

        # --- 3. "КАПЛИ ДОЖДЯ" (Точки конкретных препаратов чуть ниже boxplot) ---
        jitter = np.random.uniform(-0.24, -0.10, size=len(vals))
        ax.scatter(
            vals,
            np.repeat(y_pos, len(vals)) + jitter,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
            s=28,
            alpha=0.85,
            zorder=5
        )

    # Оформление осей конкретного подграфика
    ax.set_yticks(range(len(models_rev)))
    ax.set_yticklabels([m.upper() for m in models_rev], fontsize=11, fontweight="bold")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.45, len(models_rev) - 0.35)
    
    ax.set_title(titles[metric], fontsize=13, fontweight="bold", loc="left", pad=10, color="#111111")
    ax.xaxis.grid(True, linestyle=":", color="#CCCCCC", alpha=0.8, zorder=0)
    
    # Убираем верхнюю и правую рамки (журнальный стандарт)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.suptitle(
    "Распределение метрик качества ML-моделей (Raincloud Plots, LOO CV)",
    fontsize=17,
    fontweight="bold",
    y=0.995,
    color="#111111"
)
plt.tight_layout(rect=[0, 0, 1, 0.985])

# Сохраняем в высоком разрешении (300 DPI)
plt.savefig("raincloud_plots_nature.png", dpi=300, bbox_inches="tight")
plt.show()
