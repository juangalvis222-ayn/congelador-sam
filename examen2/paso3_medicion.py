"""Paso 3 · Cadena de medida por etapas, resolución/saturación, calibración y validación.

Etapas (RTD y NTC): E0 sensor ideal + inversión; E1 + divisor + ADC 16 bits (cuantización);
E2 + tolerancias de la unidad (R0/R25 ±0.1 %, α/β ±0.5 %); E3 + sesgo por canal (±0.3 °C);
E4 + ruido por muestra (aplicado a la temperatura antes del sensor). Pared: zw = Tw + bw + vw.
"""
import numpy as np

import calibracion as cal
import config
import gemelo as g
import medicion as med

plt = config.estilo()
T25 = -25.0


def limites_saturacion(tipo):
    """Temperaturas (modelo nominal) a las que el código llega a 0 y a NMAX.

    n = 0    <=> V < 0.5 LSB          <=> R < Rlim·0.5/(NMAX − 0.5)
    n = NMAX <=> V >= (NMAX − 0.5) LSB <=> R >= Rlim·(NMAX − 0.5)/0.5
    """
    Rl = med.RLIM[tipo]
    R_min, R_max = Rl * 0.5 / (med.NMAX - 0.5), Rl * (med.NMAX - 0.5) / 0.5
    inv = med.t_rtd if tipo == "rtd" else med.t_ntc
    return {0: float(inv(R_min)), med.NMAX: float(inv(R_max)), "R_min": R_min, "R_max": R_max}


def main():
    out = {}
    TT = np.linspace(-50, 0, 501)

    # ---------------- resolución y saturación
    res_tab = []
    for tipo in ("rtd", "ntc"):
        sat = limites_saturacion(tipo)
        n25 = int(med.medir_resistivo(np.array(T25), tipo, devolver_codigo=True)[1])
        res_tab.append([tipo, med.resolucion(T25, tipo), med.sensibilidad_v(T25, tipo) * 1e3, n25,
                        med.resolucion(-50, tipo), med.resolucion(0, tipo),
                        sat[0], sat[med.NMAX],
                        float(med.medir_resistivo(np.array(-50.0), tipo, devolver_codigo=True)[1]),
                        float(med.medir_resistivo(np.array(0.0), tipo, devolver_codigo=True)[1])])
    config.guardar_csv("paso3_resolucion_saturacion.csv", res_tab,
                       ["sensor", "res_C_por_LSB_-25C", "sens_mV_por_C_-25C", "codigo_-25C",
                        "res_-50C", "res_0C", "T_codigo_0_C", "T_codigo_65535_C",
                        "codigo_-50C", "codigo_0C"])
    out["resolucion"] = {r[0]: {"C_por_LSB_-25": r[1], "mV_por_C": r[2], "codigo": r[3],
                                "T_sat_codigo0": r[6], "T_sat_codigoMax": r[7],
                                "codigo_-50": r[8], "codigo_0": r[9]} for r in res_tab}

    # ---------------- etapas sobre una unidad (primera trayectoria de la semilla 101)
    lote = g.sortear_lote(config.SEMILLAS_DES, config.N_MC)
    s = lote["sens"]
    u = {k: v[0] for k, v in s.items()}       # unidad 1 (sesgo: fila de 3 canales)
    et = {}
    et["rtd"] = {
        "E0 ideal + inversión": med.t_rtd(med.r_rtd(TT)) - TT,
        "E1 + divisor + ADC": med.medir_resistivo(TT, "rtd") - TT,
        "E2 + tolerancias": med.medir_resistivo(TT, "rtd", R0=u["R0"], alfa=u["alfa"]) - TT,
        "E3 + sesgo": med.medir_resistivo(TT, "rtd", R0=u["R0"], alfa=u["alfa"], sesgo=u["sesgo"][0]) - TT,
    }
    et["ntc"] = {
        "E0 ideal + inversión": med.t_ntc(med.r_ntc(TT)) - TT,
        "E1 + divisor + ADC": med.medir_resistivo(TT, "ntc") - TT,
        "E2 + tolerancias": med.medir_resistivo(TT, "ntc", R25=u["R25"], beta=u["beta"]) - TT,
        "E3 + sesgo": med.medir_resistivo(TT, "ntc", R25=u["R25"], beta=u["beta"], sesgo=u["sesgo"][1]) - TT,
    }
    assert np.abs(et["rtd"]["E0 ideal + inversión"]).max() < 1e-10
    assert np.abs(et["ntc"]["E0 ideal + inversión"]).max() < 1e-10
    for tipo in ("rtd", "ntc"):   # cuantización: error <= ~ medio LSB en temperatura
        assert np.all(np.abs(et[tipo]["E1 + divisor + ADC"]) <= 0.51 * med.resolucion(TT, tipo) + 1e-9)
    # E4: ruido por muestra (MC de 4000 muestras a -25 °C) + dispersión poblacional de E2/E3
    rng = np.random.default_rng(7)
    filas = []
    for tipo, kw_u in (("rtd", dict(R0=u["R0"], alfa=u["alfa"])), ("ntc", dict(R25=u["R25"], beta=u["beta"]))):
        j = 0 if tipo == "rtd" else 1
        ruido = med.SIGMA[tipo] * rng.standard_normal(4000)
        e4 = med.medir_resistivo(np.full(4000, T25), tipo, sesgo=u["sesgo"][j], ruido=ruido, **kw_u) - T25
        kw_p = dict(R0=s["R0"], alfa=s["alfa"]) if tipo == "rtd" else dict(R25=s["R25"], beta=s["beta"])
        p2 = med.medir_resistivo(np.full(config.N_MC, T25), tipo, **kw_p) - T25
        p3 = med.medir_resistivo(np.full(config.N_MC, T25), tipo, sesgo=s["sesgo"][:, j], **kw_p) - T25
        i25 = np.argmin(np.abs(TT - T25))
        for nombre, v in et[tipo].items():
            pob = {"E2 + tolerancias": p2.std(), "E3 + sesgo": p3.std()}.get(nombre, 0.0)
            filas.append([tipo, nombre, v[i25], np.abs(v).max(), pob])
        filas.append([tipo, "E4 + ruido (por muestra)", e4.mean(), np.abs(e4).max(), e4.std()])
        et[tipo]["E4_banda"] = med.SIGMA[tipo]
    ew = med.medir_pared(np.full(4000, T25), u["sesgo"][2], med.SIGMA["pared"] * rng.standard_normal(4000)) - T25
    filas.append(["pared", "zw = Tw + bw + vw", ew.mean(), np.abs(ew).max(), ew.std()])
    config.guardar_csv("paso3_etapas.csv", filas,
                       ["canal", "etapa", "error_unidad_-25C", "max_abs_error_-50a0C", "desv_poblacion_o_ruido_C"])

    # ---------------- elección del modelo de corrección de la NTC (sin ruido: solo error de modelo)
    # Se decide SIN usar los baños de validación (−35/−25/−15): residuo en los 4 baños de
    # calibración y error en puntos de comprobación fuera del rango de validación (−50, −5, 0 °C).
    PUNTOS_ELECCION = [-50.0, -5.0, 0.0]
    eleccion = []
    for modo in ("lineal", "inversa"):
        modos = dict(cal.MODOS, ntc=modo)
        _, r0 = cal.calibrar(np.random.default_rng(1), s, modos, banos_val=PUNTOS_ELECCION,
                             sigma_ref=0.0, k_ruido=0.0)
        res_cal = np.abs(r0["ntc"]["cal_residuo"]).max()
        e = np.abs(r0["ntc"]["val_corr"]).max(1)
        eleccion.append([modo, res_cal, *e])
    config.guardar_csv("paso3_modelo_ntc_sin_ruido.csv", eleccion,
                       ["modo_ntc", "max_residuo_calibracion_C", "max_err_-50C", "max_err_-5C", "max_err_0C"])
    out["modelo_ntc"] = {e[0]: e[1:] for e in eleccion}
    elegido = min(eleccion, key=lambda e: max(e[1:]))[0]
    assert elegido == cal.MODOS["ntc"], (elegido, cal.MODOS["ntc"])
    out["modelo_ntc_elegido"] = elegido

    # ---------------- calibración y validación sobre la población de desarrollo (800 unidades)
    S = len(config.SEMILLAS_DES)
    res_all = {c: {} for c in med.CANALES}
    for k, sem in enumerate(config.SEMILLAS_DES):
        idx = np.arange(k, config.N_MC, S)
        sub = {kk: v[idx] for kk, v in s.items()}
        _, rr = cal.calibrar(np.random.default_rng(sem + 20000), sub)
        for c in med.CANALES:
            for kk, v in rr[c].items():
                res_all[c].setdefault(kk, []).append(v)
    res_all = {c: {kk: np.concatenate(v, 1) for kk, v in d.items()} for c, d in res_all.items()}
    tabla = []
    for c in med.CANALES:
        r = res_all[c]
        for i, Tb in enumerate(cal.BANOS_CAL):
            e = r["cal_crudo"][i]
            tabla.append([c, "calibración", Tb, e.mean(), np.sqrt((e ** 2).mean()),
                          np.sqrt((r["cal_residuo"][i] ** 2).mean()), np.nan, np.nan])
        for i, Tb in enumerate(cal.BANOS_VAL):
            e0, e1 = r["val_crudo"][i], r["val_corr"][i]
            upred = np.sqrt(cal.u_calibracion(Tb, c) ** 2 + med.SIGMA[c] ** 2 / cal.M_BANO)
            tabla.append([c, "validación", Tb, e0.mean(), np.sqrt((e0 ** 2).mean()),
                          np.sqrt((e1 ** 2).mean()), np.abs(e1).max(), upred])
    config.guardar_csv("paso3_calibracion_validacion.csv", tabla,
                       ["canal", "fase", "T_bano_C", "sesgo_medio_crudo_C", "RMSE_crudo_C",
                        "RMSE_corregido_C", "max_abs_corregido_C", "u_predicha_C"])
    out["cal_val"] = {f"{f[0]}_{f[1]}_{f[2]:g}": dict(rmse_crudo=f[4], rmse_corr=f[5], max_corr=f[6], u_pred=f[7])
                      for f in tabla}
    for c in med.CANALES:   # la calibración debe mejorar la validación
        assert np.sqrt((res_all[c]["val_corr"] ** 2).mean()) < 0.5 * np.sqrt((res_all[c]["val_crudo"] ** 2).mean())
    config.guardar_json("paso3_medicion.json", out)

    # ---------------- figura (ancho de página, 3 paneles; leyenda común abajo)
    fig, ax = plt.subplots(1, 3, figsize=(config.ANCHO, 2.55))
    Tg = np.linspace(-135, 40, 500)
    for tipo, nm in (("rtd", r"RTD ($R_\mathrm{lim}$ 100 Ω)"), ("ntc", r"NTC ($R_\mathrm{lim}$ 100 kΩ)")):
        ax[0].semilogy(Tg, med.resolucion(Tg, tipo), label=nm)
    ax[0].axvspan(-50, -15, color="tab:green", alpha=.10, label="Rango del producto")
    sat = out["resolucion"]["ntc"]["T_sat_codigoMax"]
    ax[0].axvline(sat, color="tab:orange", ls="--", lw=.9, label=f"NTC satura (< {config.coma(sat, 1)} °C)")
    ax[0].set(title="(a) Resolución del ADC de 16 bits", xlabel="Temperatura [°C]", ylabel="°C por LSB")
    ax[0].legend(fontsize=7, loc="upper right")
    colores = {"E1 + divisor + ADC": "tab:orange", "E2 + tolerancias": "tab:green", "E3 + sesgo": "tab:red",
               "E0 ideal + inversión": "k"}
    for k, tipo in enumerate(("rtd", "ntc")):
        a = ax[1 + k]
        e3 = et[tipo]["E3 + sesgo"]
        sg = 1.96 * med.SIGMA[tipo]
        a.fill_between(TT, e3 - sg, e3 + sg, color="0.6", alpha=.25, label="E4 + ruido (±1,96σ)")
        for nombre, col in colores.items():
            estilo = dict(ls="--", lw=.8, zorder=5) if nombre.startswith("E0") else dict(lw=1.1)
            a.plot(TT, et[tipo][nombre], color=col, label=nombre, **estilo)
        a.set(title=f"({'b' if k == 0 else 'c'}) Error por etapas · {tipo.upper()} (unidad 1)",
              xlabel="Temperatura verdadera [°C]", ylabel="Error de reconstrucción [°C]")
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, fontsize=7.5, handlelength=1.5)
    config.guardar_fig(fig, "fig4_cadena_medida.png")
    print("Paso 3 OK")
    for f in res_tab + filas + eleccion:
        print(f)
    for f in tabla:
        print(f[:2], np.round(f[2:], 4))
    return out


if __name__ == "__main__":
    main()
