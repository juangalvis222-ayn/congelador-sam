"""Paso 4 · Propagación de incertidumbre: tabla de fuentes, Σy ≈ J Σθ Jᵀ frente a Monte Carlo
de la misma cadena en condición estable (Ta = −25 °C, Tw = −20.45 °C) y rango de validez."""
import numpy as np

import config
import incertidumbre as I
import medicion as med

plt = config.estilo()
N_MC = 200_000


def main():
    out = {}
    J = I.jacobiano()
    St = I.sigma_theta()
    Sy = J @ St @ J.T
    u_lin = np.sqrt(np.diag(Sy))
    th = I.muestrear(np.random.default_rng(401), N_MC)
    Y = I.cadena(th, cuantizar=True)
    u_mc = Y.std(1, ddof=1)
    # error MC de la desviación estándar (aprox. normal): u/sqrt(2(N-1))
    tabla = []
    for k, s in enumerate(I.SALIDAS):
        lo, hi = np.percentile(Y[k], [2.5, 97.5])
        T0 = -20.45 if "pared" in s else -25.0
        cob = np.mean(np.abs(Y[k] - T0) <= 1.96 * u_lin[k])   # cobertura de ±1.96·u_lin centrado en T verdadera
        tabla.append([s, u_lin[k], u_mc[k], u_mc[k] / np.sqrt(2 * (N_MC - 1)), u_mc[k] / u_lin[k] - 1,
                      Y[k].mean() - T0, lo - T0, hi - T0, 2 * 1.96 * u_lin[k], hi - lo, cob])
    config.guardar_csv("paso4_lineal_vs_montecarlo.csv", tabla,
                       ["salida", "u_lineal_C", "u_MC_C", "error_MC_de_u_C", "dif_relativa",
                        "sesgo_MC_C", "p2.5_C", "p97.5_C", "ancho95_lineal_C", "ancho95_MC_C",
                        "cobertura_MC_de_pm1.96u_lin"])
    corr_lin = Sy / np.outer(u_lin, u_lin)
    out["corr_cal_rtd_ntc_lineal"] = corr_lin[3, 4]
    out["corr_cal_rtd_ntc_MC"] = np.corrcoef(Y[3], Y[4])[0, 1]
    assert np.all(np.abs(u_mc / u_lin - 1) < 0.02), u_mc / u_lin

    # tabla de fuentes con coeficientes y contribuciones (crudo y calibrado)
    filas = []
    for i, f in enumerate(I.FUENTES):
        uth = I.u_std(f)
        dist = f"uniforme ±{f[2]:.4g}" if f[1] == "U" else f"normal σ={f[2]:.4g}"
        filas.append([f[0], f[6], dist, f[3], f[4], f[5], uth,
                      J[0, i], abs(J[0, i]) * uth, J[1, i], abs(J[1, i]) * uth,
                      abs(J[3, i]) * uth, abs(J[4, i]) * uth, abs(J[6, i]) * uth])
    config.guardar_csv("paso4_fuentes.csv", filas,
                       ["fuente", "canal", "distribucion", "unidades", "momento_sorteo", "tipo", "u_theta",
                        "c_crudo_rtd", "contrib_crudo_rtd_C", "c_crudo_ntc", "contrib_crudo_ntc_C",
                        "contrib_cal_rtd_C", "contrib_cal_ntc_C", "contrib_fusion_C"])

    # Vref: común (se cancela) vs contado dos veces (solo en el divisor)
    Jd = I.jacobiano(vref_separado=True)
    iv = I.NOMBRES.index("dVref")
    uv = I.u_std(I.FUENTES[iv])
    out["vref_comun_contrib_crudo_rtd_ntc_C"] = [abs(J[0, iv]) * uv, abs(J[1, iv]) * uv]
    out["vref_doble_conteo_contrib_crudo_rtd_ntc_C"] = [abs(Jd[0, iv]) * uv, abs(Jd[1, iv]) * uv]
    assert abs(J[0, iv]) * uv < 1e-6 and abs(J[1, iv]) * uv < 1e-6

    # rango de validez: u_MC / u_lin sobre la temperatura de operación
    Tg = np.arange(-50, 1, 5.0)
    val = []
    thv = I.muestrear(np.random.default_rng(402), 40_000)
    for T in Tg:
        Jt = I.jacobiano(Ta=T)
        ul = np.sqrt(np.diag(Jt @ St @ Jt.T))
        um = I.cadena(thv, Ta=T, cuantizar=True).std(1)
        val.append([T, *(um / ul)])
    config.guardar_csv("paso4_validez_lineal.csv", val, ["Ta_C", *[f"uMC/ulin_{s}" for s in I.SALIDAS]])
    val = np.array(val)
    out["max_desviacion_relativa_uMC_ulin_-50a0C"] = np.abs(val[:, 1:] - 1).max()
    out["tabla"] = {t[0]: dict(u_lin=t[1], u_mc=t[2], ancho_lin=t[8], ancho_mc=t[9], cobertura=t[10]) for t in tabla}
    config.guardar_json("paso4_incertidumbre.json", out)

    # figura (ancho de página, 3 paneles)
    fig, ax = plt.subplots(1, 3, figsize=(config.ANCHO, 2.45))
    claves = [("crudo_rtd", "RTD cruda"), ("crudo_ntc", "NTC cruda"), ("cal_rtd", "RTD calibr."),
              ("cal_ntc", "NTC calibr."), ("fusion", "Fusión")]
    claves = [(k, v.replace(" ", chr(10))) for k, v in claves]     # etiquetas en dos líneas
    grupos = {"Sesgo fijo y tolerancias": lambda f: f[5].startswith("sesgo"),
              "Calibración": lambda f: "calibración" in f[5],
              "Ruido por muestra": lambda f: f[5] == "ruido", "Cuantización": lambda f: f[5] == "cuantización"}
    base = np.zeros(len(claves))
    for g_, cond in grupos.items():
        idx = [i for i, f in enumerate(I.FUENTES) if cond(f)]
        var = np.array([np.sum((J[I.SALIDAS.index(k), idx] ** 2) * np.diag(St)[idx]) for k, _ in claves])
        ax[0].bar(range(len(claves)), var, bottom=base, label=g_, width=.7)
        base += var
    ax[0].set_xticks(range(len(claves)), [c[1] for c in claves], fontsize=7.5)
    ax[0].set(title="(a) Varianza por tipo de fuente (lineal)", ylabel="Varianza [°C²]", ylim=(0, 0.2))
    ax[0].legend(fontsize=7, loc="upper right")
    lsb_rtd = med.resolucion(-25.0, "rtd")      # °C por LSB de la RTD a −25 °C
    for k, lab in ((0, "RTD cruda"), (1, "NTC cruda"), (3, "RTD calibrada"), (6, "Fusión")):
        # ancho de clase = 4 LSB de la RTD: evita aliasing con los niveles cuantizados
        h, b = np.histogram(Y[k] + 25.0, bins=np.arange(-1.4, 1.4001, 4 * lsb_rtd), density=True)
        l, = ax[1].plot(0.5 * (b[1:] + b[:-1]), h, lw=1.0, label=lab)
        x = np.linspace(-1.4, 1.4, 300)
        ax[1].plot(x, np.exp(-0.5 * (x / u_lin[k]) ** 2) / (u_lin[k] * np.sqrt(2 * np.pi)), ls="--", lw=.8,
                   color=l.get_color())
    ax[1].set(title="(b) Error a −25 °C: MC (—) y normal lineal (--)", xlabel="Error [°C]", ylabel="Densidad")
    ax[1].legend(fontsize=7, loc="upper left", handlelength=1.2, borderaxespad=0.1)
    ax[1].set_xlim(-1.4, 1.4)
    nombres = {"crudo_rtd": "RTD cruda", "crudo_ntc": "NTC cruda", "cal_rtd": "RTD calibrada",
               "cal_ntc": "NTC calibrada", "fusion": "Fusión"}
    for j, s_ in enumerate(I.SALIDAS):
        if s_ in nombres:
            ax[2].plot(val[:, 0], val[:, j + 1], marker="o", ms=2.5, lw=.9, label=nombres[s_])
    ax[2].axhline(1, color="k", lw=.6)
    ax[2].set(title="(c) Validez de la linealización", xlabel="$T_a$ de operación [°C]",
              ylabel="$u_{MC}$ / $u_{lineal}$", ylim=(0.98, 1.02))
    ax[2].legend(fontsize=7, ncol=2, loc="upper center")
    config.guardar_fig(fig, "fig5_incertidumbre.png")
    print("Paso 4 OK")
    for t in tabla:
        print(t[0], np.round(t[1:], 4))
    print({k: v for k, v in out.items() if k != "tabla"})
    return out


if __name__ == "__main__":
    main()
