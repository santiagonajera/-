"""
=============================================================================
  FORECAST DE VENTAS POR HORA — RESTAURANTE  |  Prophet + Python
  DataChainDesign · Curso Básico de Forecasting
=============================================================================
  Entrada  : ventas_restaurante_v2.csv  (timestamp + 6 productos)
  Salida   : carpeta  resultados_forecast_v2/
               ├── forecast_<producto>.csv
               ├── grafico_<producto>.png
               └── resumen_metricas.csv
  Config   : 2 años histórico · 9 semanas forecast
=============================================================================
"""

import warnings, os, time
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── Paleta ─────────────────────────────────────────────────────────────────
P = {
    "bg":     "#080C12",
    "card":   "#0F1621",
    "grid":   "#1C2333",
    "main":   "#E8F0FE",
    "muted":  "#6E7D9B",
    "red":    "#FF5370",
    "amber":  "#FFD166",
}

COLORS = ["#00E5C3","#FF6B6B","#FFD166","#7B8CFF","#06D6A0","#FF9F1C"]

PRODUCTS = [
    "Hamburguesa_Clasica","Pizza_Margherita","Pollo_a_la_Brasa",
    "Pasta_Alfredo","Refresco","Tiramisu"
]

CSV_PATH      = "ventas_restaurante_v2.csv"
OUTPUT_DIR    = "resultados_forecast_v2"
HORIZON_WEEKS = 9
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": P["bg"],  "axes.facecolor": P["card"],
    "text.color": P["main"],      "axes.labelcolor": P["main"],
    "xtick.color": P["muted"],    "ytick.color": P["muted"],
    "axes.edgecolor": P["grid"],  "grid.color": P["grid"],
    "grid.linestyle": "--",       "grid.linewidth": 0.5,
    "font.family": "DejaVu Sans",
})

# ── 1. Carga ───────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  📊  FORECAST PROPHET · 6 PRODUCTOS · 9 SEMANAS")
print("="*65)
print(f"\n[1/5] Cargando '{CSV_PATH}' ...")
df_raw = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
print(f"      ✓ {len(df_raw):,} registros  |  período: "
      f"{df_raw['timestamp'].min().date()} → {df_raw['timestamp'].max().date()}")

# ── 2. Modelo Prophet ──────────────────────────────────────────────────────
def run_prophet(df_raw, product, color):
    df_p = df_raw[["timestamp", product]].rename(
        columns={"timestamp": "ds", product: "y"})

    cutoff   = df_p["ds"].max() - pd.Timedelta(weeks=3)
    df_train = df_p[df_p["ds"] <= cutoff]
    df_test  = df_p[df_p["ds"] >  cutoff]

    m = Prophet(
        seasonality_mode        = "multiplicative",
        daily_seasonality       = True,
        weekly_seasonality      = True,
        yearly_seasonality      = True,
        changepoint_prior_scale = 0.06,
        seasonality_prior_scale = 12,
        interval_width          = 0.90,
    )
    m.add_seasonality(name="bi_weekly", period=14, fourier_order=5)
    m.fit(df_train)

    horizon_h = HORIZON_WEEKS * 7 * 24
    future    = m.make_future_dataframe(periods=horizon_h, freq="h")
    fc        = m.predict(future)
    for col in ["yhat","yhat_lower","yhat_upper"]:
        fc[col] = fc[col].clip(lower=0)

    tm = df_test.merge(fc[["ds","yhat"]], on="ds", how="left")
    mae  = mean_absolute_error(tm["y"], tm["yhat"].fillna(0))
    rmse = np.sqrt(mean_squared_error(tm["y"], tm["yhat"].fillna(0)))
    mape = (np.abs((tm["y"] - tm["yhat"]) / tm["y"].replace(0, np.nan))
              .dropna().mean()) * 100

    return df_p, fc, m, {"product":product,
                          "MAE":round(mae,2),"RMSE":round(rmse,2),"MAPE_%":round(mape,2)}

# ── 3. Gráfico individual ──────────────────────────────────────────────────
def plot_product(df_p, fc, product, color, metrics, path):
    last_real = df_p["ds"].max()
    fig = plt.figure(figsize=(19, 10), facecolor=P["bg"])
    gs  = gridspec.GridSpec(2, 3, figure=fig,
                            left=0.06, right=0.97, top=0.87, bottom=0.10,
                            hspace=0.50, wspace=0.32)

    # Panel 1 — serie completa (últimas 12 sem + 9 sem forecast)
    ax1 = fig.add_subplot(gs[0, :])
    w_start = last_real - pd.Timedelta(weeks=12)
    h_win = df_p[df_p["ds"] >= w_start]
    f_win = fc[fc["ds"] >= w_start]
    ax1.plot(h_win["ds"], h_win["y"], color=P["muted"], lw=0.7, alpha=0.55, label="Real")
    ax1.plot(f_win["ds"], f_win["yhat"], color=color, lw=2, label="Forecast", zorder=5)
    ax1.fill_between(f_win["ds"], f_win["yhat_lower"], f_win["yhat_upper"],
                     color=color, alpha=0.13, label="IC 90%")
    ax1.axvline(last_real, color=P["red"], lw=2, ls="--", alpha=0.9)
    ax1.text(last_real + pd.Timedelta(hours=6), ax1.get_ylim()[1]*0.88,
             "→ inicio\n   forecast", color=P["red"], fontsize=8)
    ax1.set_title("Serie horaria: últimas 12 sem. + proyección 9 semanas", fontsize=11)
    ax1.legend(loc="upper left", fontsize=8, facecolor=P["card"], edgecolor=P["grid"])
    ax1.grid(True)

    # Panel 2 — patrón horario (promedio por hora del día)
    ax2 = fig.add_subplot(gs[1, 0])
    fc_future = fc[fc["ds"] > last_real]
    hr_avg = fc_future.groupby(fc_future["ds"].dt.hour)["yhat"].mean()
    ax2.bar(hr_avg.index, hr_avg.values, color=color, alpha=0.85,
            edgecolor=P["bg"], lw=0.5)
    ax2.set_title("Patrón horario (forecast)", fontsize=10)
    ax2.set_xlabel("Hora del día"); ax2.set_ylabel("Unid. promedio")
    ax2.grid(True, axis="y")

    # Panel 3 — patrón semanal
    ax3 = fig.add_subplot(gs[1, 1])
    days = ["Lun","Mar","Mié","Jue","Vie","Sáb","Dom"]
    wk_avg = fc_future.groupby(fc_future["ds"].dt.dayofweek)["yhat"].mean()
    bar_c  = [P["amber"] if d >= 5 else color for d in range(7)]
    ax3.bar(days, wk_avg.values, color=bar_c, edgecolor=P["bg"], lw=0.5)
    ax3.set_title("Patrón semanal (forecast)", fontsize=10)
    ax3.set_ylabel("Unid. promedio/hora")
    ax3.grid(True, axis="y")

    # Panel 4 — forecast diario agregado (9 semanas)
    ax4 = fig.add_subplot(gs[1, 2])
    fc_daily = fc_future.set_index("ds").resample("D").sum().reset_index()
    ax4.plot(fc_daily["ds"], fc_daily["yhat"], color=color, lw=2)
    ax4.fill_between(fc_daily["ds"], fc_daily["yhat_lower"], fc_daily["yhat_upper"],
                     color=color, alpha=0.18)
    ax4.set_title("Forecast diario · 9 semanas", fontsize=10)
    ax4.set_ylabel("Unid. totales/día")
    ax4.grid(True)
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=30, fontsize=8)

    fig.suptitle(f"▶  {product.replace('_',' ')}  |  Prophet · Forecast Horario · 9 Semanas",
                 fontsize=14, fontweight="bold", color=P["main"], y=0.96)
    fig.text(0.5, 0.01,
             f"Holdout 3 sem. →  MAE: {metrics['MAE']:.2f}   "
             f"RMSE: {metrics['RMSE']:.2f}   MAPE: {metrics['MAPE_%']:.1f}%",
             ha="center", fontsize=9, color=P["muted"])
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=P["bg"])
    plt.close(fig)


# ── 4. Gráfico resumen 6 productos ────────────────────────────────────────
def plot_summary(all_fc, all_hist, path):
    fig, axes = plt.subplots(3, 2, figsize=(20, 18), facecolor=P["bg"])
    axes = axes.flatten()
    for i, (prod, color) in enumerate(zip(PRODUCTS, COLORS)):
        ax = axes[i]
        h  = all_hist[prod]
        fc = all_fc[prod]
        last_real = h["ds"].max()

        dh = h.set_index("ds")["y"].resample("D").sum().reset_index()
        df = fc.set_index("ds")[["yhat","yhat_lower","yhat_upper"]].resample("D").sum().reset_index()

        ax.plot(dh["ds"], dh["y"], color=P["muted"], lw=1.1, alpha=0.5)
        ax.plot(df["ds"], df["yhat"], color=color, lw=2.2)
        ax.fill_between(df["ds"], df["yhat_lower"], df["yhat_upper"],
                        color=color, alpha=0.15)
        ax.axvline(last_real, color=P["red"], lw=1.5, ls="--", alpha=0.85)
        ax.set_title(prod.replace("_"," "), fontsize=12, color=color, fontweight="bold")
        ax.grid(True); ax.set_ylabel("Unid/día", fontsize=8)

    fig.suptitle("RESUMEN · 6 PRODUCTOS · FORECAST 9 SEMANAS · DATOS DIARIOS AGREGADOS",
                 fontsize=14, fontweight="bold", color=P["main"], y=1.005)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=P["bg"])
    plt.close(fig)
    print(f"      ✓ Resumen guardado: {path}")


# ── 5. Ejecución ───────────────────────────────────────────────────────────
print(f"\n[2/5] Entrenando Prophet · 6 productos · {HORIZON_WEEKS} sem forecast ...\n")
all_fc, all_hist, all_metrics = {}, {}, []

for idx, (prod, color) in enumerate(zip(PRODUCTS, COLORS)):
    t0 = time.time()
    print(f"  [{idx+1}/6] {prod} ...", end=" ", flush=True)
    df_p, fc, m, metrics = run_prophet(df_raw, prod, color)
    fc[["ds","yhat","yhat_lower","yhat_upper"]].to_csv(
        os.path.join(OUTPUT_DIR, f"forecast_{prod}.csv"), index=False)
    plot_product(df_p, fc, prod, color, metrics,
                 os.path.join(OUTPUT_DIR, f"grafico_{prod}.png"))
    all_fc[prod] = fc; all_hist[prod] = df_p; all_metrics.append(metrics)
    print(f"✓  MAE={metrics['MAE']:.1f}  MAPE={metrics['MAPE_%']:.1f}%  ({time.time()-t0:.1f}s)")

print(f"\n[3/5] Gráfico resumen ...")
plot_summary(all_fc, all_hist, os.path.join(OUTPUT_DIR, "grafico_resumen_6productos.png"))

print(f"\n[4/5] Métricas ...")
df_m = pd.DataFrame(all_metrics)
df_m.to_csv(os.path.join(OUTPUT_DIR, "resumen_metricas.csv"), index=False)
print("\n" + df_m.to_string(index=False))

print(f"\n[5/5] ✅  Archivos en → ./{OUTPUT_DIR}/")
print("="*65)
