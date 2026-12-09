"""Paso 5 · Experimentos Monte Carlo con semillas de DESARROLLO (101–105).

(a) sello nominal, (b) fuga Gs ×2, (c) mejora de medición (fusión RTD+NTC calibrada) — mismas
realizaciones (números aleatorios comunes); falla de refrigeración 2 h desde la hora 4;
convergencia 100→200→400→800 trayectorias con error Monte Carlo. Al final se CIERRA la
configuración (calibración, pesos, intervalos) en resultados/config_cerrada.json.
"""
import numpy as np

import calibracion as cal
import config
import gemelo as g
import incertidumbre as I
import medicion as med
import montecarlo as mc

plt = config.estilo()
NS = (100, 200, 400, 800)


def limpiar(mm):
    return {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in mm.items()}


def pareado(xa, xb):
    """Diferencia media b − a con error estándar pareado (CRN) y no pareado (referencia)."""
    d = xb - xa
    n = d.size
    return dict(media_a=xa.mean(), media_b=xb.mean(), dif=d.mean(), se_pareado=d.std(ddof=1) / np.sqrt(n),
                se_independiente=np.sqrt(xa.var(ddof=1) / n + xb.var(ddof=1) / n))


def barrido_falla(semillas, N=200, horas=(2, 4, 6, 7, 8)):
    """Duración de la falla (desde la hora 4) vs probabilidad de excursión de Tp.

    Para fallas largas el horizonte se extiende a 4 h + duración + 2 h (hasta 14 h); las puertas se
    generan sobre ese horizonte extendido. Son N = 200 sorteos PROPIOS de este barrido (mismas
    semillas, pero otro tamaño de lote), distintos de las 800 trayectorias del lote principal.
    """
    hor_max = max(config.HORIZONTE, (4 + max(horas) + 2) * 3600.0)
    lote = g.sortear_lote(semillas, N, horizonte=hor_max)
    filas = []
    for hdur in horas:
        hor = max(config.HORIZONTE, (4 + hdur + 2) * 3600.0)
        P = g.mascara_puerta(lote["puertas"], horizonte=hor)
        o = g.simular(lote["par"], lote["Te"], puerta=P, falla=(4 * 3600.0, (4 + hdur) * 3600.0), horizonte=hor)
        Tpmax = o["Tp"].max(0)
        exc = Tpmax > -15.0
        filas.append([hdur, N, exc.mean(), np.sqrt(exc.mean() * (1 - exc.mean()) / N) if 0 < exc.mean() < 1 else 0.0,
                      np.median(Tpmax), np.percentile(Tpmax, 97.5), np.median(o["Ta"].max(0))])
    return filas


def main():
    r = mc.ejecutar_lote(config.SEMILLAS_DES)
    tr = r["tray"]
    out = {"N": r["N"]}     # (los tiempos de cómputo van a tiempos_ejecucion.json)

    # ---- convergencia Monte Carlo
    conv = []
    for esc in ("a_nominal", "b_fuga_x2", "a_falla", "b_falla"):
        for n in NS:
            s = mc.resumen_riesgo(tr[esc], n, rng=np.random.default_rng(n))
            conv.append([esc, n, s["P_exc_Tp"], s["P_exc_Tp_se"], s["P_exc_Tp_sup95"],
                         s["P_Ta_max_>-15"], s["P_Ta_max_>-15_se"],
                         s["Tp_max_p95"], s["Tp_max_p95_se"], s["Tp_max_p97.5"], s["Tp_max_p97.5_se"],
                         s["Ta_max_p95"], s["Ta_max_p95_se"], s["Ta_max_p97.5"], s["Ta_max_p97.5_se"],
                         s["Tp_max_p97.5_ic_inf"], s["Tp_max_p97.5_ic_sup"],
                         s["Ta_max_p97.5_ic_inf"], s["Ta_max_p97.5_ic_sup"]])
    # se_* de percentiles: bootstrap (400 remuestreos). Con N = 100 el percentil 97.5 depende de
    # 2–3 valores extremos y el bootstrap lo subestima; por eso se añade el IC 95 % por
    # estadísticos de orden (ic_sup = inf: cota superior abierta, mayor que el máximo observado).
    cols = ["escenario", "N", "P_exc_Tp", "se", "cota_sup95", "P_Ta_max_>-15", "se_Ta",
            "Tp_max_p95", "se_p95", "Tp_max_p97.5", "se_p97.5", "Ta_max_p95", "se_Ta_p95", "Ta_max_p97.5", "se_Ta_p97.5",
            "Tp_p97.5_ic95_orden_inf", "Tp_p97.5_ic95_orden_sup", "Ta_p97.5_ic95_orden_inf", "Ta_p97.5_ic95_orden_sup"]
    config.guardar_csv("paso5_convergencia_MC.csv", conv, cols)
    out["convergencia"] = [dict(zip(cols, f)) for f in conv]

    # ---- comparaciones pareadas (CRN): (a) vs (b), con y sin falla
    comp = {}
    for (ea, eb) in (("a_nominal", "b_fuga_x2"), ("a_falla", "b_falla")):
        for k in ("ciclo_trabajo", "energia_kWh", "Tp_max", "Ta_max"):
            comp[f"{eb}-{ea}|{k}"] = pareado(tr[ea][k], tr[eb][k])
    for k in ("dTp_falla", "Ta_max_falla", "rec_Ta_min", "dTp_12h_vs_4h"):
        comp[f"b_falla-a_falla|{k}"] = pareado(tr["a_falla"][k], tr["b_falla"][k])
    out["comparacion_ab"] = comp
    filas = [[k.split("|")[0], k.split("|")[1], v["media_a"], v["media_b"], v["dif"], v["se_pareado"], v["se_independiente"]]
             for k, v in comp.items()]
    config.guardar_csv("paso5_comparacion_ab_CRN.csv", filas,
                       ["comparacion", "metrica", "media_a", "media_b", "dif_b_menos_a", "se_pareado_CRN", "se_independiente"])

    # ---- falla: resumen por escenario
    falla = {}
    for esc in ("a_falla", "b_falla"):
        t = tr[esc]
        falla[esc] = {
            "P_exc_Tp": t["excursion_Tp"].mean(), "t_fuera_Tp_min_medio": t["t_fuera_Tp_min"].mean(),
            "t_fuera_Tp_min_max": t["t_fuera_Tp_min"].max(),
            "Tp_max_mediana": np.median(t["Tp_max"]), "Tp_max_p97.5": np.percentile(t["Tp_max"], 97.5),
            "Tp_max_max": t["Tp_max"].max(),
            "dTp_falla_mediana": np.median(t["dTp_falla"]), "dTp_falla_p97.5": np.percentile(t["dTp_falla"], 97.5),
            "Ta_max_falla_mediana": np.median(t["Ta_max_falla"]), "Ta_max_falla_p97.5": np.percentile(t["Ta_max_falla"], 97.5),
            "rec_Ta_min_mediana": np.nanmedian(t["rec_Ta_min"]), "rec_Ta_min_p97.5": np.nanpercentile(t["rec_Ta_min"], 97.5),
            "frac_rec_Tp_0.5C": np.mean(~np.isnan(t["rec_Tp_0.5C_min"])),
            "frac_rec_Tp_1C": np.mean(~np.isnan(t["rec_Tp_1C_min"])),
            "rec_Tp_1C_h_mediana": np.nanmedian(t["rec_Tp_1C_min"]) / 60 if np.any(~np.isnan(t["rec_Tp_1C_min"])) else np.nan,
            "dTp_12h_vs_4h_mediana": np.median(t["dTp_12h_vs_4h"]),
            "t_Tp_max_h_mediana": np.median(t["t_Tp_max_h"]),
            "Tp_banda_p97.5_max": float(np.max(r["escenarios"][esc]["Tp_pct"][4])),
        }
    out["falla"] = falla
    out["barrido_duracion_falla"] = barrido_falla(config.SEMILLAS_DES)
    config.guardar_csv("paso5_barrido_duracion_falla.csv", out["barrido_duracion_falla"],
                       ["horas_falla", "N", "P_exc_Tp", "se", "Tp_max_mediana", "Tp_max_p97.5", "Ta_max_mediana"])

    # ---- medición (desarrollo): crudo vs calibrado vs fusión, mismas realizaciones
    out["medicion_des"] = {e: limpiar(m) for e, m in r["medicion"].items()}
    out["frac_estable"] = {k: v for k, v in r.items() if k.startswith("frac_estable")}
    # mejora (c) frente a RTD calibrado: ancho y RMSE en estable (mismo lote)
    m = r["medicion"]["a_nominal"]
    out["mejora_c"] = {
        "ancho_rtd_cal": m["rtd|calibrado|estable"]["ancho"], "ancho_fusion": m["fusion|calibrado|estable"]["ancho"],
        "rmse_rtd_cal": m["rtd|calibrado|estable"]["rmse"], "rmse_fusion": m["fusion|calibrado|estable"]["rmse"],
        "rmse_rtd_crudo": m["rtd|crudo|estable"]["rmse"],
        "cob_p5_tray_rtd_crudo": m["rtd|crudo|estable"]["cob_p5_tray"],
        "cob_p5_tray_rtd_cal": m["rtd|calibrado|estable"]["cob_p5_tray"],
        "cob_p5_tray_fusion": m["fusion|calibrado|estable"]["cob_p5_tray"],
    }
    filas_c = []
    for etiqueta, clave in (("RTD crudo", "rtd|crudo|estable"), ("RTD calibrado", "rtd|calibrado|estable"),
                            ("NTC calibrado", "ntc|calibrado|estable"),
                            ("Fusión RTD+NTC calibrada (c)", "fusion|calibrado|estable")):
        mm = m[clave]
        filas_c.append([etiqueta, mm["sesgo"], mm["rmse"], mm["ancho"], mm["cobertura"], mm["cob_p5_tray"]])
    config.guardar_csv("paso5_mejora_c_desarrollo.csv", filas_c,
                       ["opcion", "sesgo_C", "RMSE_C", "ancho95_C", "cobertura", "cobertura_p5_por_trayectoria"])
    config.guardar_json("paso5_experimentos_des.json", out)

    # ---- configuración cerrada antes de tocar las semillas de prueba
    config.guardar_json("config_cerrada.json", {
        "modos_calibracion": cal.MODOS, "banos_cal": cal.BANOS_CAL, "banos_val": cal.BANOS_VAL,
        "muestras_por_bano": cal.M_BANO, "peso_rtd_fusion": I.W_RTD, "k_cobertura": 1.96,
        "u_crudo": mc.u_crudo(), "ventana_estable_s": mc.VENTANA_ESTABLE,
        "mejora_elegida": "calibración por unidad + fusión RTD+NTC (peso por varianza inversa)",
        "semillas_desarrollo": config.SEMILLAS_DES,
    })

    # ---- figura (ancho de página, 4 paneles): convergencia MC y bandas de la falla
    NOMBRE = {"a_falla": "Sello nominal + falla", "b_falla": "Fuga ×2 + falla", "a_nominal": "Sello nominal"}
    COLOR = {"a_falla": "tab:blue", "b_falla": "tab:red", "a_nominal": "tab:gray"}
    fig, ax = plt.subplots(1, 4, figsize=(config.ANCHO, 2.5))
    desp = {"a_falla": 0.97, "b_falla": 1.03, "a_nominal": 1.0}
    for esc in ("a_falla", "b_falla", "a_nominal"):
        f = [c for c in conv if c[0] == esc]
        n = np.array([c[1] for c in f]) * desp[esc]
        p, se = np.array([c[5] for c in f]), np.array([c[6] for c in f])
        ax[0].errorbar(n, p, 1.96 * se, marker="o", ms=3, capsize=2, lw=.9, color=COLOR[esc], label=NOMBRE[esc])
        if esc != "a_nominal":
            v, sv = np.array([c[9] for c in f]), np.array([c[10] for c in f])
            ax[1].errorbar(n, v, 1.96 * sv, marker="o", ms=3, capsize=2, lw=.9, color=COLOR[esc], label=NOMBRE[esc])
    from matplotlib.ticker import NullFormatter
    for a, tit, yl in ((ax[0], "(a) P($T_{a,máx}$ > −15 °C)", "Probabilidad"),
                       (ax[1], "(b) Percentil 97,5 de $T_{p,máx}$", "°C")):
        a.set(xscale="log", title=tit, xlabel="Trayectorias N", ylabel=yl)
        a.set_xticks(NS, [str(x) for x in NS])
        a.xaxis.set_minor_formatter(NullFormatter())
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=7.5)
    for j, (var, tit) in enumerate((("Ta_pct", "(c) Aire $T_a$ en la falla"), ("Tp_pct", "(d) Producto $T_p$ en la falla"))):
        a = ax[2 + j]
        for esc in ("a_falla", "b_falla"):
            b = r["escenarios"][esc]
            th = b["bandas_t_h"]
            a.fill_between(th, b[var][0], b[var][4], color=COLOR[esc], alpha=.15, lw=0)
            a.plot(th, b[var][2], color=COLOR[esc], lw=1.0, label=NOMBRE[esc])
        a.axvspan(4, 6, color="0.5", alpha=.12)
        a.set(xlabel="Tiempo [h]", ylabel="°C", title=tit)
    ax[2].text(5, -12.4, "falla", ha="center", fontsize=7.5, color="0.3")
    config.guardar_fig(fig, "fig6_montecarlo_falla.png")
    print("Paso 5 OK", {k: v for k, v in out.items() if k in ("falla", "mejora_c", "barrido_duracion_falla")})
    return out


if __name__ == "__main__":
    main()
