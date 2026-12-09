"""Figuras 1-4 del examen 3 y convergencia temporal del simulador (dt = 1 s frente a 0.5 s).
Uso:  python examen3/figuras.py   (después de desarrollo.py y experimentos.py)
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experimentos import correr  # noqa: E402
from filtros import leer_verdad  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
AQUI = Path(__file__).resolve().parent
RES, DATOS = AQUI / "resultados", AQUI / "datos"
AZUL, NAR, VERDE, GRIS, MOR = "#1f5fa8", "#e4572e", "#2e7d32", "#8a94a0", "#7b2cbf"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6ebf0", "savefig.dpi": 170,
                     "legend.frameon": False, "axes.axisbelow": True})


def h(t):
    return t / 3600


# ---------------------------------------------------------------- convergencia temporal del simulador
info = {}
x1, _ = leer_verdad(DATOS / "nominal_101_verdad.csv")
x05, _ = leer_verdad(DATOS / "dt_0p5" / "nominal_101_verdad.csv")
info["dt_convergencia_max_dif_C"] = dict(zip(("Ta", "Tp", "Tw"), (float(v) for v in np.max(np.abs(x1 - x05), axis=0))))
json.dump(info, open(RES / "analisis.json", "w", encoding="utf-8"), indent=1)
print(info)

# Figuras de una columna: 4,2 in de ancho y letra de 10 pt, que impresas a ~8,6 cm quedan en ~8 pt.
COL = 4.2


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(RES / nombre)
    plt.close(fig)


# ---------------------------------------------------------------- figura 1: decisión en desarrollo
dev = json.load(open(RES / "desarrollo_barrido.json", encoding="utf-8"))
dev = [d for d in dev if d["alfa_Qp"] == 1]
etq = ["3", "5", "6"]
col = [GRIS, GRIS, AZUL]
fig, ax = plt.subplots(1, 2, figsize=(COL, 2.3))
ax[0].bar(etq, [100 * d["cobertura"] for d in dev], color=col, width=0.6)
ax[0].axhline(95, color=NAR, ls="--", lw=1)
ax[0].set_ylim(0, 110)
ax[0].set_title("Cobertura [%]", fontsize=10, loc="left")
ax[1].bar(etq, [d["ancho"] for d in dev], color=col, width=0.6)
ax[1].axhline(2.0, color=NAR, ls="--", lw=1)
ax[1].set_ylim(0, 2.4)
ax[1].set_title("Ancho IC 95 % [°C]", fontsize=10, loc="left")
for a_ in ax:
    a_.set_xlabel("Estados del modelo")
    a_.grid(axis="x", visible=False)
guardar(fig, "fig1_desarrollo.png")

# ---------------------------------------------------------------- figura 2: trayectorias prueba
fig, axs = plt.subplots(2, 2, figsize=(8.5, 4.6), sharex=True, sharey=True)
nombres = {"nominal": "Nominal", "puerta_oculta": "Puerta oculta",
           "perdida": "Pérdida de mediciones (10 min, hora 6)", "falla": "Falla de refrigeración (2 h, hora 4)"}
guard = {}
for ax, esc in zip(axs.flat, nombres):
    out, est, serie, xv, dv = correr(esc, 201, guardar=True)
    guard[esc] = (est, serie, xv, dv)
    t = h(serie.t)
    k6, k3, p6 = est["KF-6"], est["KF-3"], est["PF-6/1000"]
    if esc == "perdida":
        ax.axvspan(6, 6 + 10 / 60, color=GRIS, alpha=0.25, lw=0)
    if esc == "falla":
        ax.axvspan(4, 6, color=GRIS, alpha=0.15, lw=0)
    ax.fill_between(t, k6.lo, k6.hi, color=AZUL, alpha=0.15, lw=0, label="KF-6: intervalo 95 %")
    ax.plot(t, k6.x[:, 1], color=AZUL, lw=1.5, label="KF-6")
    ax.plot(t, k3.x[:, 1], color=MOR, lw=1.1, ls="--", label="KF-3 (modelo del enunciado)")
    ax.plot(t, p6.x[:, 1], color=VERDE, lw=1.1, ls=":", label="PF-6 (1000 partículas)")
    ax.plot(t, xv[:, 1], color=NAR, lw=1.8, label="$T_p$ verdadero")
    ax.set_title(nombres[esc], fontsize=10, loc="left")
    ax.set_ylim(-27, -21.5)
for a_ in axs[1]:
    a_.set_xlabel("Tiempo [h]")
for a_ in axs[:, 0]:
    a_.set_ylabel("$T_p$ [°C]")
h_, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=9.5)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(RES / "fig2_trayectorias_201.png")
plt.close(fig)

# ---------------------------------------------------------------- figura 3: diagnóstico Kalman
est, serie, xv, dv = guard["perdida"]
k6 = est["KF-6"]
t = h(serie.t)
fig, ax = plt.subplots(1, 2, figsize=(COL, 2.3))
sel = (t >= 5.8) & (t <= 6.5)
ax[0].axvspan(6, 6 + 10 / 60, color=GRIS, alpha=0.25, lw=0)
ax[0].plot(t[sel], np.sqrt(k6.var[sel, 0]), color=AZUL, label="$T_a$")
ax[0].plot(t[sel], np.sqrt(k6.var[sel, 1]), color=NAR, label="$T_p$")
ax[0].set_title("σ en la pérdida [°C]", fontsize=10, loc="left")
ax[0].set_xlabel("Tiempo [h]")
ax[0].legend(fontsize=9)
ax[1].plot(t, np.sqrt(k6.var[:, 5]), color=VERDE)
ax[1].set_title("σ de $q_d$ [W]", fontsize=10, loc="left")
ax[1].set_xlabel("Tiempo [h]")
guardar(fig, "fig3_diagnostico_kf.png")

# ---------------------------------------------------------------- figura 4: partículas (ESS y degeneración)
est, serie, xv, dv = guard["nominal"]
t = h(serie.t)
fig, ax = plt.subplots(1, 2, figsize=(COL, 2.3))
mm = np.convolve(est["PF-6/1000"].extra["neff"] / 1000, np.ones(60) / 60, mode="same")   # media móvil 10 min
ax[0].plot(t[30:-30], mm[30:-30], color=VERDE, lw=1.3)
ax[0].axhline(0.5, color=NAR, ls="--", lw=1)
ax[0].set_ylim(0, 1)
ax[0].set_title("$N_{eff}/N$ (PF-6)", fontsize=10, loc="left")
ax[0].set_xlabel("Tiempo [h]")
ax[1].plot(t, est["KF-6"].hi - est["KF-6"].lo, color=AZUL, lw=1.3, label="KF-6")
ax[1].plot(t, est["PF-6/1000"].hi - est["PF-6/1000"].lo, color=VERDE, lw=1.3, label="PF-6")
ax[1].set_yscale("log")
ax[1].set_title("Ancho IC de $T_p$ [°C]", fontsize=10, loc="left")
ax[1].set_xlabel("Tiempo [h]")
ax[1].legend(fontsize=9)
guardar(fig, "fig4_particulas.png")
print("Figuras listas en", RES)
