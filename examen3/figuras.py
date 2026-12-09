"""Figuras y análisis complementarios del examen 3 (observabilidad, convergencia dt, diagnósticos).
Uso:  python examen3/figuras.py   (después de experimentos.py)
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experimentos import correr
from filtros import leer_verdad, modelo_discreto

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comun.modelo import observabilidad  # noqa: E402

AQUI = Path(__file__).resolve().parent
RES, DATOS = AQUI / "resultados", AQUI / "datos"
AZUL, NAR, VERDE, GRIS, MOR = "#1f5fa8", "#e4572e", "#2e7d32", "#8a94a0", "#7b2cbf"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6ebf0", "savefig.dpi": 170,
                     "legend.frameon": False})
h = lambda t: t / 3600

# ---------------------------------------------------------------- análisis numéricos
info = {}
for v in ("3", "6"):
    m = modelo_discreto(v)
    O, r, c = observabilidad(m.F[0], m.H)
    info[f"observabilidad_{v}"] = {"rango": r, "n": m.n, "cond": float(c)}
x1, _ = leer_verdad(DATOS / "nominal_101_verdad.csv")
x05, _ = leer_verdad(DATOS / "dt_0p5" / "nominal_101_verdad.csv")
info["dt_convergencia_max_dif_C"] = [float(v) for v in np.max(np.abs(x1 - x05), axis=0)]
json.dump(info, open(RES / "analisis.json", "w"), indent=1)
print(info)

# ---------------------------------------------------------------- figura 1: decisión en desarrollo
dev = json.load(open(RES / "desarrollo_barrido.json"))
dev = [d for d in dev if d["alfa_Qp"] == 1]
fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
etq = [f"{d['variante']} estados" for d in dev]
ax[0].bar(etq, [100 * d["cobertura"] for d in dev], color=[GRIS, GRIS, AZUL])
ax[0].axhline(95, color=NAR, ls="--", lw=1)
ax[0].set_ylabel("Cobertura del IC 95 % [%]")
ax[1].bar(etq, [d["rmse"] for d in dev], color=[GRIS, GRIS, AZUL], label="RMSE")
ax[1].bar(etq, [d["ancho"] for d in dev], color="none", edgecolor=NAR, lw=1.5, label="Ancho IC 95 %")
ax[1].axhline(2.0, color=NAR, ls=":", lw=1)
ax[1].set_ylabel("°C")
ax[1].legend(fontsize=8)
fig.suptitle("Desarrollo (semillas 101–105): elección del modelo del Kalman", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig1_desarrollo.png")
plt.close(fig)

# ---------------------------------------------------------------- figura 2: trayectorias prueba
fig, axs = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True)
nombres = {"nominal": "Nominal (puerta conocida)", "puerta_oculta": "Puerta oculta",
           "perdida": "Pérdida de mediciones 10 min (h 6)", "falla": "Falla de refrigeración 2 h (h 4)"}
guard = {}
for ax, esc in zip(axs.flat, nombres):
    out, est, serie, xv, dv = correr(esc, 201, guardar=True)
    guard[esc] = (est, serie, xv, dv)
    t = h(serie.t)
    k6, k3, p3 = est["KF-6"], est["KF-3"], est["PF-3/1000"]
    ax.plot(t, serie.z[:, 0], color=GRIS, lw=0.4, alpha=0.5, label="Aire RTD (ingenuo)")
    ax.fill_between(t, k6.lo, k6.hi, color=AZUL, alpha=0.18, lw=0, label="KF-6 IC 95 %")
    ax.plot(t, k6.x[:, 1], color=AZUL, lw=1.4, label="KF-6")
    ax.plot(t, k3.x[:, 1], color=MOR, lw=1, ls="--", label="KF-3")
    ax.plot(t, p3.x[:, 1], color=VERDE, lw=1, ls=":", label="PF-3 (1000)")
    ax.plot(t, xv[:, 1], color=NAR, lw=1.6, label="Tp verdadero")
    if esc == "perdida":
        ax.axvspan(6, 6 + 10 / 60, color=NAR, alpha=0.15)
    if esc == "falla":
        ax.axvspan(4, 6, color=NAR, alpha=0.08)
    ax.set_title(nombres[esc], fontsize=10, loc="left")
    ax.set_ylim(-28, -21)
axs[1, 0].set_xlabel("Tiempo [h]")
axs[1, 1].set_xlabel("Tiempo [h]")
axs[0, 0].set_ylabel("°C")
axs[1, 0].set_ylabel("°C")
h_, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=6, fontsize=8)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(RES / "fig2_trayectorias_201.png")
plt.close(fig)

# ---------------------------------------------------------------- figura 3: diagnóstico Kalman
est, serie, xv, dv = guard["perdida"]
k6 = est["KF-6"]
t = h(serie.t)
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
ax[0].plot(t, k6.extra["innov"][:, 0], color=AZUL, lw=0.4)
ax[0].set_title("Innovación RTD (KF-6)", fontsize=9, loc="left")
ax[0].set_xlabel("Tiempo [h]")
ax[0].set_ylabel("°C")
sel = (t >= 5.8) & (t <= 6.5)
ax[1].plot(t[sel], np.sqrt(k6.var[sel, 0]), color=AZUL, label="σ(Ta)")
ax[1].plot(t[sel], np.sqrt(k6.var[sel, 1]), color=NAR, label="σ(Tp)")
ax[1].axvspan(6, 6 + 10 / 60, color=NAR, alpha=0.15)
ax[1].set_ylabel("°C")
ax[1].legend(fontsize=8)
ax[1].set_title("Pérdida de datos: solo predicción", fontsize=9, loc="left")
ax[1].set_xlabel("Tiempo [h]")
ax[2].plot(t, np.sqrt(k6.var[:, 5]), color=VERDE)
ax[2].set_title("σ de la perturbación de calor qd [W]", fontsize=9, loc="left")
ax[2].set_xlabel("Tiempo [h]")
fig.tight_layout()
fig.savefig(RES / "fig3_diagnostico_kf.png")
plt.close(fig)

# ---------------------------------------------------------------- figura 4: partículas (ESS y degeneración)
est, serie, xv, dv = guard["nominal"]
t = h(serie.t)
fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
for k, c in (("PF-3/200", GRIS), ("PF-3/1000", VERDE)):
    N = int(k.split("/")[1])
    ax[0].plot(t, est[k].extra["neff"] / N, color=c, lw=0.5, label=f"{k}  ({est[k].extra['remuestreos'].sum()} remuestreos)")
ax[0].axhline(0.5, color=NAR, ls="--", lw=1)
ax[0].set_ylabel("Neff / N")
ax[0].set_xlabel("Tiempo [h]")
ax[0].legend(fontsize=8)
ax[0].set_title("Tamaño efectivo de muestra", fontsize=9, loc="left")
for k, c in (("KF-3", MOR), ("PF-3/1000", VERDE), ("KF-6", AZUL), ("PF-6/1000", NAR)):
    ax[1].plot(t, est[k].hi - est[k].lo, color=c, lw=1, label=k)
ax[1].set_yscale("log")
ax[1].set_ylabel("Ancho IC 95 % de Tp [°C]")
ax[1].set_xlabel("Tiempo [h]")
ax[1].legend(fontsize=8)
ax[1].set_title("Degeneración: el PF pierde dispersión en Tp", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(RES / "fig4_particulas.png")
plt.close(fig)
print("Figuras listas en", RES)
