import tkinter as tk
from tkinter import ttk, filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

VARIANT_NUMBER = 40

root = tk.Tk()
root.title(f"Дашборд: Вариант {VARIANT_NUMBER}")
root.geometry("1000x700")
root.configure(bg="#f0f2f5")

df_raw = None
df_work = None
fig = plt.Figure(figsize=(9, 5.5), dpi=100)
canvas = None
current_chart = "line"
station_var = None

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False

df_raw = pd.read_csv('data.csv')
ctrl_frame = tk.Frame(root, bg="#f0f2f5")
ctrl_frame.pack(fill=tk.X, padx=10, pady=5)

station_var = tk.StringVar(value="Все")

def get_filtered_data():
    sel = station_var.get()

    if sel == "Все":

        return df_work.copy()

    return df_work.loc[df_work['les_id'] == int(sel)].copy()

def on_station_change(event=None):

    change_chart(current_chart)

def preprocess_data():
    data = df_raw.copy()

    data = data[~np.isnan(data['area'])]
    data = data[~np.isnan(data['ery'])]
    data = data[~np.isnan(data['mel'])]
    data = data[~np.isnan(data['mois'])]

    data['area'] = np.where(data['area'] < 0, 0, data['area'])

    data['ery'] = np.clip(data['ery'], 0, 100)
    data['mel'] = np.clip(data['mel'], 0, 100)

    p95 = np.percentile(data['mois'], 95)
    data['mois'] = np.clip(data['mois'], 0, p95)

    dell = 1e-8

    area = data['area'].astype(float)

    s_del = np.nan_to_num(data['mois'], nan=1)
    s_del = np.where(s_del == 0, dell, s_del)

    severity = (data['area'] * data['ery']) / s_del

    severity = np.nan_to_num(severity, nan=0, posinf=0, neginf=0)

    data['severity'] = severity.astype(np.float32)

    mean_a = np.nanmean(area)

    data['inflamed'] = ((data['ery'] > 70) & (area > mean_a)).astype(np.int8)

    total_replaced = 0
    group_replacements = {}

    groups = data['les_id'].unique()

    for g in groups:
        mask = data['les_id'] == g

        group_vals = data.loc[mask, 'area']

        q1 = np.percentile(group_vals, 25)
        q3 = np.percentile(group_vals, 75)

        iqr = q3 - q1

        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr

        median = np.median(group_vals)

        outliers = ((group_vals < low) | (group_vals > high))

        replaced_count = outliers.sum()

        data.loc[mask & outliers, 'area'] = median

        group_replacements[g] = replaced_count
        total_replaced += replaced_count

    data['area'] = np.where(data['area'] < 0, 0, data['area'])
    data['ery'] = np.clip(data['ery'], 0, 100)
    data['mel'] = np.clip(data['mel'], 0, 100)
    data['mois'] = np.where(data['mois'] < 0, 0, data['mois'])

    return data


plot_frame = tk.Frame(root, bg="white", relief=tk.SUNKEN, bd=1)
plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

canvas = FigureCanvasTkAgg(fig, master=plot_frame)
canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

toolbar = NavigationToolbar2Tk(canvas, plot_frame)
toolbar.update()
toolbar.pack(side=tk.TOP, fill=tk.X)

def clear_figure():
    fig.clear()

def plot_line():
    clear_figure()

    ax = fig.add_subplot(111)

    data = get_filtered_data()

    data['ery_round'] = (data['ery'] // 10 * 10).astype(int)
    avg_area = data.groupby('ery_round')['area'].mean()

    ax.plot(avg_area.index, avg_area.values, marker='o')

    ax.set_title("Средняя площадь по индексу эритемы")
    ax.set_xlabel("Эритема (округ. до 10)")
    ax.set_ylabel("Площадь, см²")

    ax.grid(True)

    fig.tight_layout()
    canvas.draw_idle()

def plot_bar():
    clear_figure()

    ax = fig.add_subplot(111)

    data = get_filtered_data()

    data['ery_round'] = (data['ery'] // 10 * 10).astype(int)
    counts = data['ery_round'].value_counts().sort_index()

    ax.bar(counts.index.astype(str), counts.values)

    ax.set_title("Количество осмотров по эритеме")
    ax.set_xlabel("Эритема (округ. до 10)")
    ax.set_ylabel("Количество")

    fig.tight_layout()
    canvas.draw_idle()

def plot_scatter():
    clear_figure()

    ax = fig.add_subplot(111)

    data = get_filtered_data()

    ax.scatter(data['area'], data['mois'], alpha=0.6)

    ax.set_title("Площадь vs Гидратация")
    ax.set_xlabel("Площадь, см²")
    ax.set_ylabel("Гидратация, %")

    fig.tight_layout()
    canvas.draw_idle()

def plot_heat_map():
    clear_figure()

    ax = fig.add_subplot(111)

    data = get_filtered_data()

    corr = data[['area', 'ery', 'mel', 'mois', 'severity']].corr()

    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)

    ax.set_title("Тепловая карта")

    fig.tight_layout()
    canvas.draw_idle()

def kdel_plot():
    clear_figure()

    ax = fig.add_subplot(111)

    data = get_filtered_data()

    def area_spec(area):
        if pd.isna(area):
            return "0"
        elif area <= 5:
            return "small"
        elif area <= 20:
            return "medium"
        else:
            return "large"
    
    data['area_spec'] = data['area'].apply(area_spec)

    sns.boxenplot(data=data, x="area_spec", y="area", order=['small', 'medium', 'large'], ax=ax)

    ax.set_title("Импровизация")
    ax.set_xlabel("Категория площади")
    ax.set_ylabel("Площадь, см²")
    fig.tight_layout()
    canvas.draw_idle()

def att_his():
    clear_figure()

    ax = fig.add_subplot(111)

    data = get_filtered_data()

    def mel_spec(mel):
        if pd.isna(mel):
            return "0"
        elif mel < 30:
            return "low_mel"
        elif mel < 70:
            return "medium_mel"
        else:
            return "high_mel"

    data['mel_spec'] = data['mel'].apply(mel_spec)

    sns.boxplot(data=data, x="mel_spec", y="mel", order=['low_mel', 'medium_mel', 'high_mel'], ax=ax)

    ax.set_title("Импровизация 2")
    ax.set_xlabel("Тип пигментации")
    ax.set_ylabel("Пигментация")
    fig.tight_layout()
    canvas.draw_idle()

def change_chart(chart_type):
    global current_chart

    current_chart = chart_type

    if chart_type == "line":
        plot_line()

    elif chart_type == "bar":
        plot_bar()

    elif chart_type == "scatter":
        plot_scatter()

    elif chart_type == "heat":
        plot_heat_map()
    
    elif chart_type == "imp":
        kdel_plot()
    
    elif chart_type == "imp2":
        att_his()

def export_plot():
    filepath = filedialog.asksaveasfilename(defaultextension=".png",
    filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
    if filepath:
        fig.savefig(filepath, dpi=300, bbox_inches='tight')

tk.Label(ctrl_frame, text="Поражение:", bg="#f0f2f5").pack(side=tk.LEFT, padx=4)

station_combo = ttk.Combobox(ctrl_frame, textvariable=station_var, values=["Все"] + sorted(df_raw['les_id'].unique().astype(str).tolist(), key=int), width=10,state="readonly")

station_combo.pack(side=tk.LEFT, padx=4)

station_combo.bind("<<ComboboxSelected>>", on_station_change)

tk.Button(ctrl_frame, text="Линейный", command=lambda: change_chart("line"), width=14).pack(side=tk.LEFT, padx=4)

tk.Button(ctrl_frame, text="Столбчатый", command=lambda: change_chart("bar"), width=14).pack(side=tk.LEFT, padx=4)

tk.Button(ctrl_frame, text="Scatter", command=lambda: change_chart("scatter"), width=14).pack(side=tk.LEFT, padx=4)

tk.Button(ctrl_frame, text="HeatMap", command=lambda: change_chart("heat"), width=14).pack(side=tk.LEFT, padx=4)

tk.Button(ctrl_frame, text="Boxenplot", command=lambda: change_chart("imp"), width=14).pack(side=tk.LEFT, padx=4)

tk.Button(ctrl_frame, text="Boxplot", command=lambda: change_chart("imp2"), width=14).pack(side=tk.LEFT, padx=4)

df_work = preprocess_data()
root.update()
plot_line()
root.mainloop()
