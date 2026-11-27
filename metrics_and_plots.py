
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# ============================================================
# 1. ПУТИ И НАСТРОЙКИ
# ============================================================

base_dir = Path(__file__).resolve().parent
data_dir = base_dir / "ML_course" / "data"
out_dir = base_dir / "plots"
out_dir.mkdir(exist_ok=True)

results = []

NPG_COLORS = [
    "#E64B35", "#4DBBD5", "#00A087",
    "#3C5488", "#F39B7F", "#8491B4"
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "savefig.dpi": 300,
    "axes.linewidth": 0.8
})


# ============================================================
# 2. РАСЧЁТ МЕТРИК
# ============================================================

def calculate_metrics_for_group(y_true, y_score):

    auc = roc_auc_score(y_true, y_score)
    aupr = average_precision_score(y_true, y_score)

    thresholds = np.unique(y_score)

    # Исключаем минимальный порог, если есть другие значения.
    # Если порог только один, оставляем его.
    if len(thresholds) > 1:
        thresholds = thresholds[1:]

    records = []

    for theta in thresholds:

        y_pred = (y_score >= theta).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()

        sn = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        bal_acc = (sn + sp) / 2.0

        acc = (tp + tn) / (
            tp + tn + fp + fn
        )

        f1 = (
            (2 * tp) / (2 * tp + fp + fn)
            if (2 * tp + fp + fn) > 0
            else 0.0
        )

        denom = np.sqrt(
            (tp + fp) *
            (tp + fn) *
            (tn + fp) *
            (tn + fn)
        )

        mcc = (
            ((tp * tn) - (fp * fn)) / denom
            if denom > 0
            else 0.0
        )

        records.append({
            "SN": sn,
            "SP": sp,
            "bal_acc": bal_acc,
            "ACC": acc,
            "MCC": mcc,
            "F1": f1
        })

    df_th = pd.DataFrame(records)

    # Оптимальный порог по Balanced Accuracy
    best_idx = df_th["bal_acc"].idxmax()

    return {
        "AUC": auc,
        "AUPR": aupr,
        "max_(SN+SP)/2": df_th["bal_acc"].max(),
        "max_MCC": df_th["MCC"].max(),
        "max_ACC": df_th["ACC"].max(),
        "max_F1": df_th["F1"].max(),
        "SN_at_opt_theta": df_th.loc[best_idx, "SN"],
        "SP_at_opt_theta": df_th.loc[best_idx, "SP"],
    }


# ============================================================
# 3. СБОР ДАННЫХ
# ============================================================

for folder in data_dir.iterdir():

    if folder.is_dir() and folder.name.startswith("noToxic_"):

        match = re.match(
            r"^noToxic_(?P<drug>[A-Za-z]+)(?P<dose>\d+)\.csv_(?P<model>\w+)$",
            folder.name
        )

        csv_path = folder / "y_flowps_score.csv"

        if match and csv_path.exists():

            df = pd.read_csv(csv_path)

            if df["Y"].nunique() < 2:
                continue

            m = calculate_metrics_for_group(
                df["Y"].values,
                df["Y1"].values
            )

            m["drug"] = match.group("drug")
            m["dose"] = int(match.group("dose"))
            m["model"] = match.group("model")

            results.append(m)


metrics_df = pd.DataFrame(results)

if metrics_df.empty:
    raise ValueError(
        "Не найдено данных для построения графиков. "
        "Проверьте путь к папке data и структуру файлов."
    )

metrics_df.to_csv(
    base_dir / "all_models_metrics.csv",
    index=False
)

models_rev = sorted(metrics_df["model"].unique())[::-1]


# ============================================================
# 4. НАЗВАНИЯ МЕТРИК
# ============================================================

titles = {
    "AUC": "ROC-AUC (способность разделять ответчиков и неответчиков)",
    "AUPR": "PR-AUC / AUPR (качество на положительном классе)",
    "max_(SN+SP)/2": "Max Balanced Accuracy: (SN + SP) / 2",
    "max_MCC": "Max Matthews Correlation Coefficient (MCC)",
    "max_ACC": "Max Accuracy (общая доля верных ответов)",
    "max_F1": "Max F1-score",
    "SN_at_opt_theta": "Sensitivity (SN) при оптимальном пороге θ",
    "SP_at_opt_theta": "Specificity (SP) при оптимальном пороге θ"
}


# ============================================================
# 5. ФУНКЦИЯ ПОСТРОЕНИЯ RAINCLOUD PLOT
# ============================================================

def plot_single_raincloud(ax, metric):

    np.random.seed(42)

    all_vals = metrics_df[metric].dropna()

    if all_vals.empty:
        return

    # Автоматическое масштабирование X
    value_range = all_vals.max() - all_vals.min()
    pad = max(value_range * 0.08, 0.01)

    xmin = max(
        -0.5 if metric == "max_MCC" else 0.0,
        all_vals.min() - pad
    )

    xmax = min(
        1.02,
        all_vals.max() + pad
    )

    # Линия случайного угадывания
    if metric in ["AUC", "max_(SN+SP)/2"]:

        if xmin <= 0.5 <= xmax:
            ax.axvline(
                0.5,
                color="#D62728",
                linestyle="--",
                linewidth=1.2,
                alpha=0.7,
                label="Случайное угадывание (0.5)",
                zorder=1
            )

    elif metric == "max_MCC":

        if xmin <= 0.0 <= xmax:
            ax.axvline(
                0.0,
                color="#D62728",
                linestyle="--",
                linewidth=1.2,
                alpha=0.7,
                label="Случайное угадывание (0.0)",
                zorder=1
            )

    # --------------------------------------------------------
    # Отрисовка каждой модели
    # --------------------------------------------------------

    for y_pos, model in enumerate(models_rev):

        color = NPG_COLORS[y_pos % len(NPG_COLORS)]

        vals = metrics_df[
            metrics_df["model"] == model
        ][metric].dropna().values

        if len(vals) == 0:
            continue

        # ----------------------------------------------------
        # Облако плотности (KDE)
        # ----------------------------------------------------

        if len(vals) > 1 and np.std(vals) > 1e-4:

            kde = gaussian_kde(
                vals,
                bw_method=0.35
            )

            x_grid = np.linspace(
                vals.min(),
                vals.max(),
                200
            )

            density = kde(x_grid)

            if density.max() > 0:

                density = (
                    density / density.max() * 0.36
                )

                ax.fill_between(
                    x_grid,
                    y_pos + 0.06,
                    y_pos + 0.06 + density,
                    color=color,
                    alpha=0.55,
                    edgecolor=color,
                    linewidth=1.3,
                    zorder=3
                )

        # ----------------------------------------------------
        # Boxplot
        # ----------------------------------------------------

        ax.boxplot(
            vals,
            positions=[y_pos],
            orientation="horizontal",
            widths=0.09,
            patch_artist=True,
            showfliers=False,
            zorder=4,

            boxprops=dict(
                facecolor=color,
                edgecolor="#222222",
                alpha=0.9,
                linewidth=1
            ),

            medianprops=dict(
                color="white",
                linewidth=2
            ),

            whiskerprops=dict(
                color="#222222",
                linewidth=1
            ),

            capprops=dict(
                color="#222222",
                linewidth=1
            )
        )

        # ----------------------------------------------------
        # Подпись медианы
        # ----------------------------------------------------

        med = np.median(vals)

        # Поднимаем подпись выше облака KDE.
        # Раньше она располагалась внутри области облака.
        ax.text(
            med,
            y_pos + 0.46,
            f"{med:.2f}",
            fontsize=9,
            fontweight="bold",
            color="#111111",
            ha="center",
            va="bottom",
            zorder=6
        )

        # ----------------------------------------------------
        # Точки препаратов
        # ----------------------------------------------------

        jitter = np.random.uniform(
            -0.23,
            -0.09,
            size=len(vals)
        )

        ax.scatter(
            vals,
            np.repeat(y_pos, len(vals)) + jitter,
            color=color,
            edgecolor="#222222",
            linewidth=0.6,
            s=36,
            alpha=0.85,
            zorder=5
        )

    # --------------------------------------------------------
    # Оформление осей
    # --------------------------------------------------------

    ax.set_yticks(range(len(models_rev)))

    ax.set_yticklabels(
        [m.upper() for m in models_rev],
        fontsize=10,
        fontweight="bold"
    )

    ax.tick_params(
        axis="y",
        pad=7,
        length=0
    )

    ax.set_xlim(xmin, xmax)

    ax.set_ylim(
        -0.42,
        len(models_rev) - 0.30
    )

    ax.set_title(
        titles[metric],
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=10
    )

    ax.xaxis.grid(
        True,
        linestyle=":",
        color="#CCCCCC",
        alpha=0.9,
        zorder=0
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="x",
        labelsize=9,
        pad=5
    )


# ============================================================
# 6. ОТДЕЛЬНЫЕ ГРАФИКИ ДЛЯ ВСЕХ 8 МЕТРИК
# ============================================================

for metric in titles.keys():

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    plot_single_raincloud(
        ax,
        metric
    )

    fig.tight_layout(
        pad=2.0
    )

    safe_name = (
        metric
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
    )

    fig.savefig(
        out_dir / f"{safe_name}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.25
    )

    plt.close(fig)


# ============================================================
# 7. СВОДНЫЙ ГРАФИК 2x2 (4 ГЛАВНЫЕ МЕТРИКИ)
# ============================================================

summary_metrics = [
    "AUC",
    "AUPR",
    "max_(SN+SP)/2",
    "max_MCC"
]

fig, axes = plt.subplots(
    2,
    2,
    figsize=(18, 12)
)

for ax, metric in zip(
    axes.flatten(),
    summary_metrics
):

    plot_single_raincloud(
        ax,
        metric
    )


fig.suptitle(
    "Сравнение ML-моделей по 4 ключевым метрикам (LOO CV)",
    fontsize=16,
    fontweight="bold",
    y=0.985
)

# Ручная компоновка:
# больше пространства между строками и столбцами.
fig.subplots_adjust(
    left=0.09,
    right=0.98,
    top=0.92,
    bottom=0.07,
    hspace=0.48,
    wspace=0.20
)

fig.savefig(
    out_dir / "SUMMARY_4_metrics.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.25
)

plt.show()
plt.close(fig)


# ============================================================
# 8. ИНФОРМАЦИЯ О РЕЗУЛЬТАТАХ
# ============================================================

print("Построение графиков завершено!")
print(f"Количество моделей: {len(models_rev)}")
print(f"Количество групп: {len(metrics_df)}")
print(f"Графики сохранены в: {out_dir}")
print(f"Таблица метрик: {base_dir / 'all_models_metrics.csv'}")
