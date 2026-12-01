from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go

base_dir = Path(__file__).resolve().parent
metrics_df = pd.read_csv(base_dir / "all_models_metrics.csv")

NPG_COLORS = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4"]
models = sorted(metrics_df["model"].unique())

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

metric_keys = list(titles.keys())
fig = go.Figure()

# Создаем слои (traces) для каждой метрики и каждой модели
traces_per_metric = len(models)

for m_idx, metric in enumerate(metric_keys):
    is_visible = (m_idx == 0)  # По умолчанию при открытии показываем первую метрику (AUC)
    
    for mod_idx, model in enumerate(models):
        color = NPG_COLORS[mod_idx % len(NPG_COLORS)]
        sub_df = metrics_df[metrics_df["model"] == model].dropna(subset=[metric])
        
        # Формируем красивый текст для всплывающей карточки при наведении мыши
        hover_texts = [
            f"<b>Модель:</b> {row['model'].upper()}<br>"
            f"<b>Препарат:</b> {row['drug']}<br>"
            f"<b>Концентрация:</b> {row['dose']} нМ/л<br>"
            f"<b>{metric}:</b> {row[metric]:.4f}"
            for _, row in sub_df.iterrows()
        ]
        
        # Violin (верхняя половинка "тучи" + встроенный boxplot + все точки "дождя")
        fig.add_trace(
            go.Violin(
                x=sub_df[metric],
                y=[model.upper()] * len(sub_df),
                name=model.upper(),
                legendgroup=model.upper(),
                showlegend=is_visible,
                visible=is_visible,
                orientation="h",
                side="positive",          # Рисуем "тучу" только сверху (как в Raincloud plot)
                width=0.75,
                points="all",             # Показываем все реальные точки
                jitter=0.25,              # Аккуратный разброс точек, чтобы видеть совпадения
                pointpos=-0.22,           # Точки располагаются строго под базовой линией ("дождь")
                marker=dict(
                    color=color,
                    size=8,
                    opacity=0.85,
                    line=dict(width=1, color="#222222")
                ),
                line=dict(color=color, width=1.8),
                fillcolor=color,
                opacity=0.65,
                box=dict(
                    visible=True,         # Внутри виден boxplot с медианой и квартилями
                    width=0.18,
                    fillcolor="rgba(255,255,255,0.85)",
                    line=dict(color="#222222", width=1.5)
                ),
                meanline=dict(visible=False),
                text=hover_texts,
                hoverinfo="text",         # При наведении показываем нашу красивую карточку
                spanmode="hard"           # Обрезаем края тучи строго по реальным min и max
            )
        )

# Создаем кнопки выпадающего меню для переключения между 8 метриками
buttons = []
for m_idx, metric in enumerate(metric_keys):
    visibility = [False] * (len(metric_keys) * traces_per_metric)
    start = m_idx * traces_per_metric
    end = start + traces_per_metric
    for i in range(start, end):
        visibility[i] = True
        
    buttons.append(
        dict(
            label=metric,
            method="update",
            args=[
                {"visible": visibility, "showlegend": visibility},
                {"title.text": f"<b>{titles[metric]}</b><br><sup>Наведите курсор на точку, чтобы увидеть код препарата и концентрацию (нМ/л)</sup>"}
            ]
        )
    )

fig.update_layout(
    title=dict(
        text=f"<b>{titles[metric_keys[0]]}</b><br><sup>Наведите курсор на точку, чтобы увидеть код препарата и концентрацию (нМ/л)</sup>",
        x=0.02,
        y=0.95,
        font=dict(size=18, family="Arial")
    ),
    updatemenus=[
        dict(
            buttons=buttons,
            direction="down",
            showactive=True,
            x=0.99,
            xanchor="right",
            y=1.12,
            yanchor="top",
            bgcolor="#F4F6F8",
            bordercolor="#CCCCCC",
            font=dict(size=13)
        )
    ],
    template="plotly_white",
    height=750,
    margin=dict(l=80, r=40, t=110, b=60),
    xaxis=dict(
        title="Значение метрики",
        gridcolor="#E5E5E5",
        zeroline=True,
        zerolinecolor="#D62728",
        zerolinewidth=1
    ),
    yaxis=dict(
        title="",
        categoryorder="array",
        categoryarray=[m.upper() for m in models[::-1]],  # Сверху вниз по алфавиту
        tickfont=dict(size=13, family="Arial")
    ),
    legend=dict(
        title="<b>Модели</b> (клик — скрыть)",
        orientation="v",
        yanchor="top",
        y=1,
        xanchor="left",
        x=1.02
    )
)

output_html = base_dir / "interactive_raincloud.html"
fig.write_html(output_html)
print(f"Готово! Открой файл в любом браузере: {output_html}")
