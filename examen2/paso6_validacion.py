"""Paso 6 · Validar y decidir con semillas de PRUEBA (201–205), con la configuración ya cerrada.

Métricas del aire reconstruido (y pared) por canal y condición: sesgo, RMSE, ancho y cobertura
del intervalo 95 %; probabilidad y tiempo fuera de rango de Tp; recuperación tras la falla;
verificación de la meta metrológica (ancho ≤ 2 °C en operación estable) y mejora recomendada.
"""
import json

import numpy as np

import calibracion as cal
import config
import incertidumbre as I
import montecarlo as mc

plt = config.estilo()
META_ANCHO = 2.0
FILAS = [("rtd", "crudo"), ("rtd", "calibrado"), ("ntc", "crudo"), ("ntc", "calibrado"),
         ("fusion", "calibrado"), ("pared", "crudo"), ("pared", "calibrado"), ("aire_como_Tp", "calibrado")]
CONDS = [("a_nominal", "estable"), ("a_nominal", "perturbado"), ("a_falla", "falla_sin_frio")]


def verificar_config():
    """La configuración usada en prueba debe ser la misma que se cerró con desarrollo."""
    with open(config.RES / "config_cerrada.json", encoding="utf-8") as f:
        cc = json.load(f)
    assert cc["modos_calibracion"] == cal.MODOS
    assert abs(cc["peso_rtd_fusion"] - I.W_RTD) < 1e-12
    assert cc["muestras_por_bano"] == cal.M_BANO
    return cc


def main():
    cc = verificar_config()
    with open(config.RES / "paso5_experimentos_des.json", encoding="utf-8") as f:
        des = json.load(f)
    r = mc.ejecutar_lote(config.SEMILLAS_PRU)
    tabla = []
    for canal, metodo in FILAS:
        for esc, cond in CONDS:
            clave = f"{canal}|{metodo}|{cond}"
            md = des["medicion_des"][esc][clave]
            mp = r["medicion"][esc][clave]
            tabla.append([canal, metodo, f"{esc}:{cond}", md["sesgo"], md["rmse"], md["ancho"], md["cobertura"],
                          mp["sesgo"], mp["rmse"], mp["ancho"], mp["cobertura"], mp["cob_se"], mp["cob_p5_tray"],
                          mp["n"], "n/a" if canal == "aire_como_Tp" else bool(mp["ancho"] <= META_ANCHO)])
    cols = ["canal", "metodo", "condicion", "des_sesgo", "des_rmse", "des_ancho95", "des_cobertura",
            "pru_sesgo", "pru_rmse", "pru_ancho95", "pru_cobertura", "pru_cob_se", "pru_cob_p5_tray", "pru_n",
            "cumple_ancho<=2C"]
    config.guardar_csv("paso6_validacion_medicion.csv", tabla, cols)

    # riesgo del producto y recuperación (prueba)
    tr = r["tray"]
    riesgo = []
    for esc in ("a_nominal", "b_fuga_x2", "a_falla", "b_falla"):
        s = mc.resumen_riesgo(tr[esc], r["N"])
        t = tr[esc]
        fila = [esc, r["N"], int(t["excursion_Tp"].sum()), s["P_exc_Tp"], s["P_exc_Tp_sup95"],
                t["t_fuera_Tp_min"].mean(), t["t_fuera_Tp_min"].max(), np.median(t["Tp_max"]), s["Tp_max_p97.5"], s["Tp_max_p97.5_se"],
                t["Tp_max"].max(), s["Ta_max_p97.5"], s["P_Ta_max_>-15"], s["P_Ta_max_>-15_se"],
                t["ciclo_trabajo"].mean(), t["energia_kWh"].mean()]
        if "rec_Ta_min" in t:
            fila += [np.nanmedian(t["rec_Ta_min"]), np.nanpercentile(t["rec_Ta_min"], 97.5),
                     np.median(t["dTp_falla"]), np.mean(~np.isnan(t["rec_Tp_1C_min"])),
                     np.nanmedian(t["rec_Tp_1C_min"]) / 60]
        else:
            fila += [np.nan] * 5
        riesgo.append(fila)
    cols_r = ["escenario", "N", "n_excursiones_Tp", "P_exc_Tp", "cota_sup95_P_exc", "t_fuera_Tp_min_medio",
              "t_fuera_Tp_min_max", "Tp_max_mediana", "Tp_max_p97.5", "se_p97.5", "Tp_max_max", "Ta_max_p97.5", "P_Ta_max_>-15", "se",
              "ciclo_trabajo_medio", "energia_kWh_media", "rec_Ta_min_mediana", "rec_Ta_min_p97.5",
              "dTp_falla_mediana", "frac_Tp_recupera_1C", "rec_Tp_1C_h_mediana"]
    config.guardar_csv("paso6_riesgo_producto_prueba.csv", riesgo, cols_r)

    # decisión: comparar opciones de medición del aire en estable (prueba), mismas realizaciones
    m = r["medicion"]["a_nominal"]
    opciones = {"RTD crudo": "rtd|crudo|estable", "RTD calibrado": "rtd|calibrado|estable",
                "NTC calibrado": "ntc|calibrado|estable", "Fusión RTD+NTC calibrada": "fusion|calibrado|estable"}
    decision = {k: {kk: m[v][kk] for kk in ("sesgo", "rmse", "ancho", "cobertura", "cob_p5_tray")} for k, v in opciones.items()}
    meta = {f"{c}|{mt}": bool(r["medicion"]["a_nominal"][f"{c}|{mt}|estable"]["ancho"] <= META_ANCHO)
            for c, mt in FILAS if c != "aire_como_Tp"}
    out = {"N": r["N"], "decision_opciones_estable": decision,
           "meta_ancho_<=2C_estable": meta, "config_cerrada": cc,
           "riesgo": [dict(zip(cols_r, f)) for f in riesgo],
           "medicion_pru": {e: {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in mm.items()}
                            for e, mm in r["medicion"].items()}}
    config.guardar_json("paso6_validacion_prueba.json", out)

    # figura (ancho de página, 3 paneles)
    fig, ax = plt.subplots(1, 3, figsize=(config.ANCHO, 2.45))
    sel = [("rtd", "crudo"), ("rtd", "calibrado"), ("ntc", "crudo"), ("ntc", "calibrado"), ("fusion", "calibrado"),
           ("pared", "calibrado")]
    NOM = {"rtd": "RTD", "ntc": "NTC", "fusion": "Fusión", "pared": "Pared"}
    lab = [f"{NOM[c]}" + chr(10) + ("cruda" if mt == "crudo" else "calibr.") for c, mt in sel]
    x = np.arange(len(sel))
    for j, (cond, col, nom) in enumerate((("estable", "tab:blue", "Estable"),
                                          ("perturbado", "tab:orange", "Perturbada"))):
        an = [r["medicion"]["a_nominal"][f"{c}|{mt}|{cond}"]["ancho"] for c, mt in sel]
        cb = [r["medicion"]["a_nominal"][f"{c}|{mt}|{cond}"]["cobertura"] for c, mt in sel]
        ax[0].bar(x + (j - .5) * .38, an, .38, color=col, label=nom)
        ax[1].plot(x + (j - .5) * .22, cb, "o", ms=4, color=col, label=nom)
    ax[0].axhline(META_ANCHO, color="k", ls="--", lw=.9, label="Meta 2 °C")
    ax[0].set(title="(a) Ancho del intervalo 95 %", ylabel="°C", ylim=(0, 2.6))
    ax[1].axhline(0.95, color="k", ls="--", lw=.9)
    ax[1].set(title="(b) Cobertura empírica", ylabel="Fracción", ylim=(0.93, 0.965))
    for a in ax[:2]:
        a.set_xticks(x, lab, fontsize=7)
    ax[0].legend(fontsize=7, ncol=3, loc="upper center", columnspacing=.8, handlelength=1.2)
    bx = [m[f"{c}|{mt}|estable"]["_cob_tray"] for c, mt in sel]
    ax[2].boxplot(bx, tick_labels=lab, whis=(5, 95), showfliers=False, medianprops=dict(color="tab:red"))
    ax[2].axhline(0.95, color="k", ls="--", lw=.9)
    ax[2].set(title="(c) Cobertura por trayectoria (estable)", ylabel="Fracción")
    ax[2].tick_params(axis="x", labelsize=7)
    config.guardar_fig(fig, "fig7_validacion.png")
    print("Paso 6 OK")
    for f in tabla:
        print(f[:3], np.round(f[3:14], 4), f[14])
    for f in riesgo:
        print(f)
    print(decision)
    return out


if __name__ == "__main__":
    main()
