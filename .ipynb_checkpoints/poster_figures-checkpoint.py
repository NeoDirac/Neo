# -*- coding: utf-8 -*-
"""
poster_figures.py - Figuras del poster eSPACE 2027 (relacion M_BH - sigma)
===========================================================================
Genera las figuras del poster con estilo CONSISTENTE, siguiendo los
comentarios de la tutora. Los notebooks originales NO se modifican; en cada
seccion de este script queda comentado el codigo original correspondiente
(abreviado) y debajo la version corregida, para ver los cambios.

Salidas (300 dpi, en la carpeta de este script):
  fig2_MM13_relation.png        Fig. 2  - muestra MM13 (N=72)
  fig3_full_relation.png        Fig. 3  - muestra completa (N=91)
  fig4_relation_residuals.png   Fig. 4  - relacion + residuos (panel corto)
  fig_combined_MM13_new.png     NUEVA   - Figs. 2+3 combinadas (ambas rectas,
                                bandas, outliers, residuos abajo, incluye
                                NGC 221 con sigma = 75 km/s)
  fig5_ETG_relation.png         Fig. 5  - submuestra ETG (53 MM13 + 19 nuevas)

Correcciones respecto al codigo original:
  1. Ejes identicos en TODAS las figuras: x = sigma (km/s), escala log,
     limites [60, 450]; y = M_BH (M_sun), escala log, limites [1e6, 1e11].
     (Antes la Fig. 4 usaba log10(sigma/200) en x y log M_BH lineal en y:
     por eso su escala no coincidia con las Figs. 2 y 3.)
  2. Etiquetas cortas: "M_BH (M_sun)" en y y "sigma (km/s)" en x.
  3. Panel de residuos mucho mas corto: height_ratios=[3.2, 1] (antes [2, 1])
     y compartiendo el MISMO eje x que el panel principal (sharex).
  4. Etiquetas alpha/beta correctas en las leyendas: en la celda 10 de
     week6-7(2ndpart).ipynb y en la celda 6 de week6.ipynb estaban
     INTERCAMBIADAS (alpha mostraba la pendiente).
  5. Barras de error: el cap de xerr_low usaba la columna de M_BH
     (copy-paste de yerr); ahora usa sigma*0.999. Los NaN de las 19
     galaxias nuevas (sin errores de sigma publicados) se pasan a 0 para
     que al menos se vean sus barras verticales.
  6. NGC 221 (M32, sigma = 75 km/s) queda dentro del rango: antes
     ax.set_xlim(80, 410) la cortaba.
  7. 300 dpi y misma tipografia en todas (labels 20, ticks 14, leyenda 12.5).

Uso:  python poster_figures.py   (o %run poster_figures.py en Jupyter)
Requiere MBH_table_final.csv en la misma carpeta.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter
from matplotlib.patches import Patch
from scipy import stats

# ----------------------------------------------------------------------------
# Carga de datos y ajustes (igual que en los notebooks, sin cambios)
# ----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "MBH_table_final.csv"),
                 encoding="utf-8-sig", thousands=",")

# --- ORIGINAL (celda 5, week6-7(2ndpart).ipynb) -----------------------------
# df["yerr_low"] = np.clip(df["$M_{BH}$"] - df["$M_{BH}$ lower"], 0, df["$M_{BH}$"]*0.999)
# df["yerr_up"]  = np.clip(df["$M_{BH}$ upper"] - df["$M_{BH}$"], 0, None)
# df["xerr_low"] = np.clip(df["Sigma"] - df["Sigma lower"], 0, df["$M_{BH}$"]*0.999)  # <-- cap equivocado
# df["xerr_up"]  = np.clip(df["Sigma upper"] - df["Sigma"], 0, None)
# --- CORREGIDO: cap con la columna correcta y NaN -> 0 ----------------------
yerr_low = (df["M_BH"] - df["M_BH_lower"]).clip(lower=0).fillna(0).values
yerr_up  = (df["M_BH_upper"] - df["M_BH"]).clip(lower=0).fillna(0).values
xerr_low = (df["sigma"] - df["sigma lower"]).clip(lower=0, upper=df["sigma"] * 0.999).fillna(0).values
xerr_up  = (df["sigma upper"] - df["sigma"]).clip(lower=0).fillna(0).values

sig = df["sigma"].astype(float).values
mbh = df["M_BH"].astype(float).values
names = df["Galaxy"].str.strip().values
is_new = (df["Source"] == "New").values
is_mm13 = df["Source"].isin(["MM13", "MM13_updated"]).values   # 72 galaxias
early_types = ["E", "S0", "E/S0", "S0/E"]
is_etg = df["Morph"].isin(early_types).values                  # 53 MM13 + 19 new


def fit_relation(mask):
    """Ajuste lineal en espacio logaritmico (identico a np.polyfit de los
    notebooks): log10(M) = alpha + beta * log10(sigma/200)."""
    x = np.log10(sig[mask] / 200.0)
    y = np.log10(mbh[mask])
    slope, intercept = np.polyfit(x, y, 1)          # polyfit: (pendiente, intersepto)
    res = y - (intercept + slope * x)
    rms = np.std(res)
    return slope, intercept, rms


beta_full, alpha_full, rms_full = fit_relation(np.ones(len(df), bool))
beta_mm13, alpha_mm13, rms_mm13 = fit_relation(is_mm13)
beta_etg, alpha_etg, rms_etg = fit_relation(is_etg)

res_full = np.log10(mbh) - (alpha_full + beta_full * np.log10(sig / 200.0))
outlier_mask = np.abs(res_full) > 2 * rms_full

NICE = {"CIRC": "Circinus", "NGC708": "NGC 708", "NGC1600": "NGC 1600"}
OFFSETS = {"CIRC": ((10, -4), "left"), "NGC708": ((-7, 14), "right"),
           "NGC1600": ((-40, 8), "left")}

print("Ajustes (log10 M = alpha + beta log10(sigma/200)):")
print(f"  MM13  (N={is_mm13.sum()}): alpha={alpha_mm13:.3f}  beta={beta_mm13:.3f}  rms={rms_mm13:.3f} dex")
print(f"  Full  (N={len(df)}): alpha={alpha_full:.3f}  beta={beta_full:.3f}  rms={rms_full:.3f} dex")
print(f"  ETG   (N={is_etg.sum()}): alpha={alpha_etg:.3f}  beta={beta_etg:.3f}  rms={rms_etg:.3f} dex")
print(f"Outliers (>2 rms): {[f'{NICE.get(n, n)} ({res_full[i]:+.2f})' for i, n in zip(np.where(outlier_mask)[0], names[outlier_mask])]}")

# ----------------------------------------------------------------------------
# Estilo comun (tutora: misma escala, misma forma, misma fuente, 300 dpi)
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 20, "xtick.labelsize": 14,
    "ytick.labelsize": 14, "legend.fontsize": 12.5, "axes.titlesize": 19,
    "axes.linewidth": 0.9,
})

XLIM, YLIM = (60, 450), (1e6, 1e11)          # limites identicos en todo
C_MM13, C_NEW, C_OUT = "#ADD8E6", "#FFA500", "#DC143C"
SGRID = np.linspace(60, 450, 300)            # km/s


def style_axis(ax, bottom=True):
    """Ejes identicos en todas las figuras (x en km/s log, no en log sigma/200)."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xticks([100, 200, 400])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())   # sin etiquetas como 3x10^2
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=3)
    ax.tick_params(axis="y", which="minor", length=3)
    if bottom:
        ax.set_xlabel(r"$\sigma$ (km/s)")
    ax.set_ylabel(r"$M_{BH}$ ($M_\odot$)")


def fit_line(slope, intercept):
    return 10 ** (intercept + slope * np.log10(SGRID / 200.0))


def draw_points(ax, mask, color, marker="o", size=48, label=None, zorder=3):
    """Puntos + barras de error. Con eje y logaritmico basta pasar las
    diferencias lineales (m - m_lower, m_upper - m): matplotlib transforma
    los extremos de la barra al dibujarla."""
    ax.errorbar(sig[mask], mbh[mask],
                yerr=[yerr_low[mask], yerr_up[mask]],
                xerr=[xerr_low[mask], xerr_up[mask]],
                fmt=" ", color="0.25", elinewidth=0.8, capsize=1, zorder=1.5)
    ax.scatter(sig[mask], mbh[mask], color=color, marker=marker, s=size,
               edgecolor="black", linewidth=0.5, label=label, zorder=zorder)


def draw_bands(ax, slope, intercept, rms):
    yfit = intercept + slope * np.log10(SGRID / 200.0)
    ax.fill_between(SGRID, 10 ** (yfit - rms), 10 ** (yfit + rms),
                    color="gray", alpha=0.18, zorder=0)
    ax.fill_between(SGRID, 10 ** (yfit - 2 * rms), 10 ** (yfit + 2 * rms),
                    color="gray", alpha=0.10, zorder=0)


def draw_outliers(ax, annotate=True):
    for i in np.where(outlier_mask)[0]:
        n = names[i]
        ax.scatter(sig[i], mbh[i], color=C_OUT, marker="*", s=260,
                   edgecolor="black", linewidth=0.5, zorder=5)
        if annotate:
            (dx, dy), ha = OFFSETS.get(n, ((6, 10), "left"))
            ax.annotate(NICE.get(n, n), (sig[i], mbh[i]),
                        xytext=(dx, dy), textcoords="offset points",
                        fontsize=11.5, zorder=6, ha=ha)


def resid_points(ax):
    for mask, color, marker, size in [(is_mm13 & ~outlier_mask, C_MM13, "o", 40),
                                      (is_new & ~outlier_mask, C_NEW, "*", 190)]:
        ax.scatter(sig[mask], res_full[mask], color=color, marker=marker, s=size,
                   edgecolor="black", linewidth=0.5, zorder=3)
    for i in np.where(outlier_mask)[0]:
        ax.scatter(sig[i], res_full[i], color=C_OUT, marker="*", s=210,
                   edgecolor="black", linewidth=0.5, zorder=5)


def style_resid(ax):
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.set_xticks([100, 200, 400])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(-1.8, 1.4)
    ax.set_yticks([-1, 0, 1])
    ax.tick_params(labelsize=13)
    ax.axhline(0, color="black", linewidth=1)
    ax.axhline(2 * rms_full, color="gray", linestyle="--", linewidth=1)
    ax.axhline(-2 * rms_full, color="gray", linestyle="--", linewidth=1)
    ax.set_ylabel(r"$\Delta\log M_{BH}$ (dex)", fontsize=16)
    ax.set_xlabel(r"$\sigma$ (km/s)")


def save(fig, fname):
    fig.savefig(os.path.join(HERE, fname), dpi=300)
    plt.close(fig)
    print("guardado:", fname)


# ----------------------------------------------------------------------------
# FIG 2 - Relacion MM13 (reemplaza a original_relation.png / mcconnelgalaxies.png)
# ORIGINAL (celda 8, week6-7(2ndpart).ipynb): puntos naranjas, xlim(80,410),
# ylim(1e6,2e10), xlabel "Stellar Velocity Dispersion sigma (km/s)", dpi=150.
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
draw_points(ax, is_mm13, C_MM13, label=f"MM13 galaxies (N={is_mm13.sum()})")
ax.plot(SGRID, fit_line(beta_mm13, alpha_mm13), "k--", linewidth=1.6, zorder=4,
        label=f"MM13 fit: $\\alpha$={alpha_mm13:.2f}, $\\beta$={beta_mm13:.2f}")
ax.plot([], [], " ", label=f"$\\sigma_{{\\rm RMS}}$ = {rms_mm13:.2f} dex")
style_axis(ax)
ax.set_title(f"MM13 sample (N={is_mm13.sum()})")
ax.legend(loc="upper left")
save(fig, "fig2_MM13_relation.png")

# ----------------------------------------------------------------------------
# FIG 3 - Muestra completa (reemplaza a newgalaxies.png, celda 10)
# ORIGINAL: alpha,beta intercambiados en la leyenda; xlim(80,410) cortaba a
# NGC 221; xerr con cap de M_BH; barras de las galaxias nuevas invisibles (NaN).
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
draw_points(ax, is_mm13, C_MM13, label=f"MM13 galaxies (N={is_mm13.sum()})")
draw_points(ax, is_new, C_NEW, marker="*", size=230, label=f"New galaxies (N={is_new.sum()})")
ax.plot(SGRID, fit_line(beta_full, alpha_full), "k--", linewidth=1.6, zorder=4,
        label=f"Fit: $\\alpha$={alpha_full:.2f}, $\\beta$={beta_full:.2f}")
ax.plot([], [], " ", label=f"$\\sigma_{{\\rm RMS}}$ = {rms_full:.2f} dex")
style_axis(ax)
ax.set_title(f"Updated sample (N={len(df)})")
ax.legend(loc="upper left")
save(fig, "fig3_full_relation.png")

# ----------------------------------------------------------------------------
# FIG 4 - Relacion + residuos (reemplaza a msigma_with_residuals.png, celda 35)
# ORIGINAL: eje x en log10(sigma/200) lineal y log M lineal (no coincidia con
# Figs. 2/3), height_ratios=[2,1], sin etiqueta de ejes corta.
# ----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7.2), sharex=True,
                               gridspec_kw={"height_ratios": [3.2, 1]},
                               constrained_layout=True)
draw_points(ax1, is_mm13 & ~outlier_mask, C_MM13, label=f"MM13 galaxies (N={is_mm13.sum()})")
draw_points(ax1, is_new & ~outlier_mask, C_NEW, marker="*", size=230,
            label=f"New galaxies (N={is_new.sum()})")
draw_outliers(ax1)
ax1.plot(SGRID, fit_line(beta_full, alpha_full), "k--", linewidth=1.6, zorder=4,
         label=f"Fit: $\\alpha$={alpha_full:.2f}, $\\beta$={beta_full:.2f}")
draw_bands(ax1, beta_full, alpha_full, rms_full)
handles, labels_ = ax1.get_legend_handles_labels()
handles += [plt.Line2D([], [], color=C_OUT, marker="*", ls="none", markersize=11),
            Patch(facecolor="gray", alpha=0.18), Patch(facecolor="gray", alpha=0.10)]
labels_ += [f"Outliers (>2$\\sigma_{{\\rm RMS}}$)", r"$\pm1\,\sigma_{\rm RMS}$", r"$\pm2\,\sigma_{\rm RMS}$"]
ax1.legend(handles, labels_, loc="upper left", fontsize=11)
style_axis(ax1, bottom=False)
ax1.set_title(f"Updated sample with residuals (N={len(df)})")
resid_points(ax2)
style_resid(ax2)
save(fig, "fig4_relation_residuals.png")

# ----------------------------------------------------------------------------
# NUEVA FIGURA COMBINADA (Figs. 2+3 juntas, como pidio la tutora):
# ambas muestras (nuevas en otro color), ambas rectas de ajuste, bandas de
# dispersion, nombres de los outliers y residuos abajo en panel corto.
# ----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7.2), sharex=True,
                               gridspec_kw={"height_ratios": [3.2, 1]},
                               constrained_layout=True)
draw_points(ax1, is_mm13 & ~outlier_mask, C_MM13, label=f"MM13 galaxies (N={is_mm13.sum()})")
draw_points(ax1, is_new & ~outlier_mask, C_NEW, marker="*", size=230,
            label=f"New galaxies (N={is_new.sum()})")
draw_outliers(ax1)
ax1.plot(SGRID, fit_line(beta_mm13, alpha_mm13), "--", color="#D62728",
         linewidth=1.6, zorder=4,
         label=f"MM13 fit: $\\alpha$={alpha_mm13:.2f}, $\\beta$={beta_mm13:.2f}")
ax1.plot(SGRID, fit_line(beta_full, alpha_full), "k--", linewidth=1.6, zorder=4,
         label=f"Updated fit: $\\alpha$={alpha_full:.2f}, $\\beta$={beta_full:.2f}")
draw_bands(ax1, beta_full, alpha_full, rms_full)
handles, labels_ = ax1.get_legend_handles_labels()
handles += [plt.Line2D([], [], color=C_OUT, marker="*", ls="none", markersize=11),
            Patch(facecolor="gray", alpha=0.18), Patch(facecolor="gray", alpha=0.10)]
labels_ += [f"Outliers (>2$\\sigma_{{\\rm RMS}}$)", r"$\pm1\,\sigma_{\rm RMS}$", r"$\pm2\,\sigma_{\rm RMS}$"]
ax1.legend(handles, labels_, loc="upper left", fontsize=10.5)
style_axis(ax1, bottom=False)
ax1.set_title(f"MM13 + new galaxies (N={len(df)})")
resid_points(ax2)
style_resid(ax2)
save(fig, "fig_combined_MM13_new.png")

# ----------------------------------------------------------------------------
# FIG 5 - Submuestra ETG (reemplaza a grafico_final.png, celda 6 de week6.ipynb)
# ORIGINAL: alpha/beta intercambiados en la leyenda de la celda 6.
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
draw_points(ax, is_etg & is_mm13, C_MM13, label=f"MM13 ETGs (N={(is_etg & is_mm13).sum()})")
draw_points(ax, is_etg & is_new, C_NEW, marker="*", size=230,
            label=f"New ETGs (N={(is_etg & is_new).sum()})")
ax.plot(SGRID, fit_line(beta_etg, alpha_etg), "k--", linewidth=1.6, zorder=4,
        label=f"ETG fit: $\\alpha$={alpha_etg:.2f}, $\\beta$={beta_etg:.2f}")
ax.plot([], [], " ", label=f"$\\sigma_{{\\rm RMS}}$ = {rms_etg:.2f} dex")
style_axis(ax)
ax.set_title(f"Early-type galaxies (N={is_etg.sum()})")
ax.legend(loc="upper left")
save(fig, "fig5_ETG_relation.png")

print("\nListo. Recuerda: si usas la Fig. 2 regenerada, el ajuste MM13 con el")
print("CSV actual da alpha=8.32, beta=5.58 (el texto del poster dice 8.31/5.54,")
print("que salio de una version anterior del CSV).")
