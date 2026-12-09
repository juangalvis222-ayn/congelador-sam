"""Llena la plantilla del informe con los números de resultados/ y genera el PDF con Chrome.

Todas las cifras y tablas del informe salen directamente de los archivos de resultados
(marcadores @@CLAVE@@ en plantilla_informe_E2.html).
Uso:  python examen2/informe/construir_informe.py
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
AQUI = Path(__file__).resolve().parent
RES = AQUI.parent / "resultados"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def num(x, d=2, signo=False):
    v = float(x)
    s = f"{v:+.{d}f}" if signo else f"{v:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def pct(x, d=1):
    return f"{100 * float(x):.{d}f}".replace(".", ",") + " %"


def cient(x, d=1):
    """Notación a·10^b en HTML."""
    m, e = f"{float(x):.{d}e}".split("e")
    return f"{m.replace('.', ',')}·10<sup>{int(e)}</sup>".replace("-", "−")


def leer_csv(nombre):
    return list(csv.DictReader(open(RES / nombre, encoding="utf-8")))


def leer_json(nombre):
    return json.load(open(RES / nombre, encoding="utf-8"))


V = {}
# ------------------------------------------------------------------ paso 1
c1 = leer_json("paso1_chequeos.json")
V["EQ"] = num(c1["equilibrio_desviacion_max_C"], 1)
ta, tp, tw = c1["calentamiento_12h_Ta_Tp_Tw_final_C"]
V["CAL_TA"], V["CAL_TP"], V["CAL_TW"] = num(ta, 1), num(tp, 1), num(tw, 1)
V["Q250"], V["Q300"] = (num(v, 1) for v in c1["Ta_1h_q250_vs_q300_C"])
V["PA"], V["PC"] = (num(v, 1) for v in c1["Ta_10min_puerta_abierta_vs_cerrada_C"])
V["DTA1H"], V["DTP1H"] = (num(v, 2) for v in c1["calentamiento_1h_dTa_dTp_C"])
V["TAU"] = num(c1["tau_producto_h"], 1)
V["AMP_TA"], V["AMP_TP"] = num(c1["amplitud_ciclo_Ta_Tp_C"][0], 2), num(c1["amplitud_ciclo_Ta_Tp_C"][1], 3)
dif = c1["lazo_cerrado_max_dif_puntual_1s_vs_0p5s_Ta_Tp_Tw_C"]
V["DIF_TA"], V["DIF_TP"], V["DIF_TW"] = num(dif[0], 2), num(dif[1], 3), num(dif[2], 3)
V["RK4_EX"] = cient(max(c1["max_dif_rk4_vs_exacta_C"]))
V["EUL_EX"] = num(c1["max_dif_euler_vs_exacta_C"][0], 3)
V["LA"] = cient(max(c1["lazo_abierto_q0_12h_max_dif_1s_vs_0p5s_C"], c1["lazo_abierto_q250_1h_max_dif_1s_vs_0p5s_C"]))
e1 = c1["lazo_cerrado_estadisticos_[ciclo,periodo_min,Ta_media,Tp_media,Tp_final]_1s"]
e05 = c1["lazo_cerrado_estadisticos_0p5s"]
V["CIC1"], V["CIC05"] = pct(e1[0], 2), pct(e05[0], 2)
V["PER1"], V["PER05"] = num(e1[1], 2), num(e05[1], 2)
V["TPF1"], V["TPF05"] = num(e1[4], 3), num(e05[4], 3)
V["NENC"] = str(c1["n_encendidos"])
V["ENER"] = num(c1["energia_12h_kWh"], 3)

# ------------------------------------------------------------------ paso 2
c2 = leer_json("paso2_operacion.json")
m = c2["manual"]
V["M_SUBE"], V["M_PICO"], V["M_PICOC"] = num(m["Ta_sube_durante_apertura_C"], 1), num(m["Ta_pico_abierta_C"], 1), num(m["Ta_pico_cerrada_C"], 1)
V["M_DTP"], V["M_E"], V["M_VB"] = num(m["dTp_max_C"], 3), num(m["energia_extra_1h_Wh"], 1), num(m["t_vuelta_banda_min"], 1)
V["M_Q"] = num(m["calor_adicional_apertura_J"] / 1000, 1)
fu = leer_csv("paso2_fuga_sello.csv")
V["FUGA_CIC"] = " / ".join(pct(f["ciclo_trabajo"]) for f in fu)
V["FUGA_C1"], V["FUGA_C2"] = pct(fu[1]["ciclo_trabajo"]), pct(fu[2]["ciclo_trabajo"])
V["FUGA_E"] = " / ".join(num(f["energia_12h_kWh"], 3) for f in fu)
al = c2["aleatoria"]
V["AL_N"], V["AL_S"] = str(al["n_aperturas"]), num(al["duracion_total_s"], 0)
V["AL_TA"], V["AL_TP"] = num(al["Ta_max_C"], 1), num(al["Tp_max_C"], 2)

# ------------------------------------------------------------------ paso 3
rs = {r["sensor"]: r for r in leer_csv("paso3_resolucion_saturacion.csv")}
et = {(r["canal"], r["etapa"]): r for r in leer_csv("paso3_etapas.csv")}
V["E1_RTD"] = num(et[("rtd", "E1 + divisor + ADC")]["max_abs_error_-50a0C"], 4)
V["E1_NTC"] = num(et[("ntc", "E1 + divisor + ADC")]["max_abs_error_-50a0C"], 4)
V["E3_RTD"] = num(et[("rtd", "E3 + sesgo")]["desv_poblacion_o_ruido_C"], 3)
V["E3_NTC"] = num(et[("ntc", "E3 + sesgo")]["desv_poblacion_o_ruido_C"], 3)
mn = {r["modo_ntc"]: r for r in leer_csv("paso3_modelo_ntc_sin_ruido.csv")}
V["NTC_INV_RES"], V["NTC_LIN_RES"] = num(mn["inversa"]["max_residuo_calibracion_C"], 4), num(mn["lineal"]["max_residuo_calibracion_C"], 4)
V["NTC_INV_0"], V["NTC_LIN_0"] = num(mn["inversa"]["max_err_0C"], 4), num(mn["lineal"]["max_err_0C"], 4)
V["NTC_INV_50"], V["NTC_LIN_50"] = num(mn["inversa"]["max_err_-50C"], 4), num(mn["lineal"]["max_err_-50C"], 4)
cv = [r for r in leer_csv("paso3_calibracion_validacion.csv") if r["fase"] == "validación"]


def rango(canal, col, d=3):
    v = [float(r[col]) for r in cv if r["canal"] == canal]
    return f"{num(min(v), d)}–{num(max(v), d)}"


razones = [float(r["RMSE_crudo_C"]) / float(r["RMSE_corregido_C"]) for r in cv]
V["RAZ_MIN"], V["RAZ_MAX"] = num(min(razones), 1), num(max(razones), 1)
maxc = {c: max(float(r["max_abs_corregido_C"]) for r in cv if r["canal"] == c) for c in ("rtd", "ntc", "pared")}
V["MAXC_RTD"], V["MAXC_NTC"], V["MAXC_PAR"] = num(maxc["rtd"], 2), num(maxc["ntc"], 2), num(maxc["pared"], 2)
filas = []
for c, nom in (("rtd", "RTD"), ("ntc", "NTC"), ("pared", "Pared")):
    if c in rs:
        r = rs[c]
        res = f"{num(r['res_C_por_LSB_-25C'], 4 if c == 'rtd' else 5)}"
        sens = num(r["sens_mV_por_C_-25C"], 2)
        sat = (f"código 0 bajo {num(r['T_codigo_0_C'], 1)} °C" if c == "rtd" else
               f"código 65535 bajo {num(r['T_codigo_65535_C'], 1)} °C")
        cod = f"{float(r['codigo_-50C']):.0f}–{float(r['codigo_0C']):.0f}"
    else:
        res, sens, sat, cod = "—", "—", "canal directo", "—"
    filas.append(f"<tr><td>{nom}</td><td>{res}</td><td>{sens}</td><td>{cod}</td><td>{sat}</td>"
                 f"<td>{rango(c, 'RMSE_crudo_C')}</td><td>{rango(c, 'RMSE_corregido_C')}</td>"
                 f"<td>{rango(c, 'u_predicha_C')}</td></tr>")
V["TABLA1"] = "\n".join(filas)
V["RES_RTD"], V["RES_NTC"] = num(rs["rtd"]["res_C_por_LSB_-25C"], 4), num(rs["ntc"]["res_C_por_LSB_-25C"], 5)
V["SAT_NTC"] = num(rs["ntc"]["T_codigo_65535_C"], 1)

# ------------------------------------------------------------------ paso 4
lm = {r["salida"]: r for r in leer_csv("paso4_lineal_vs_montecarlo.csv")}
nom4 = {"crudo_rtd": "RTD cruda", "crudo_ntc": "NTC cruda", "crudo_pared": "Pared cruda", "cal_rtd": "RTD calibrada",
        "cal_ntc": "NTC calibrada", "cal_pared": "Pared calibrada", "fusion": "Fusión RTD+NTC"}
filas = []
for k, nom in nom4.items():
    r = lm[k]
    filas.append(f"<tr><td>{nom}</td><td>{num(r['u_lineal_C'], 4)}</td><td>{num(r['u_MC_C'], 4)}</td>"
                 f"<td>{num(r['ancho95_lineal_C'], 3)}</td><td>{num(r['ancho95_MC_C'], 3)}</td>"
                 f"<td>{pct(r['cobertura_MC_de_pm1.96u_lin'])}</td></tr>")
V["TABLA2"] = "\n".join(filas)
V["EMC_U"] = num(max(float(r["error_MC_de_u_C"]) for r in lm.values()), 4)
fu4 = {r["fuente"]: r for r in leer_csv("paso4_fuentes.csv")}
V["C_SES"], V["C_R0"], V["C_ALF"] = (num(fu4[k]["contrib_crudo_rtd_C"], 3) for k in ("sesgo_rtd", "dR0", "dalfa"))
V["C_RUI"], V["C_Q"] = num(fu4["v_rtd"]["contrib_crudo_rtd_C"], 3), num(fu4["q_rtd"]["contrib_crudo_rtd_C"], 3)
V["FRAC_RUIDO_CAL"] = pct(0.15 ** 2 / float(lm["cal_rtd"]["u_lineal_C"]) ** 2, 0)
j4 = leer_json("paso4_incertidumbre.json")
V["VREF_C"] = cient(max(j4["vref_comun_contrib_crudo_rtd_ntc_C"]), 0)
V["VREF_D_RTD"], V["VREF_D_NTC"] = (num(v, 2) for v in j4["vref_doble_conteo_contrib_crudo_rtd_ntc_C"])
V["VAL_LIN"] = pct(j4["max_desviacion_relativa_uMC_ulin_-50a0C"])
V["CORR_L"], V["CORR_M"] = num(j4["corr_cal_rtd_ntc_lineal"], 3), num(j4["corr_cal_rtd_ntc_MC"], 3)
V["U_RTD_L"], V["U_RTD_M"] = num(lm["crudo_rtd"]["u_lineal_C"], 4), num(lm["crudo_rtd"]["u_MC_C"], 4)
V["W_RTD_L"], V["W_RTD_M"] = num(lm["crudo_rtd"]["ancho95_lineal_C"], 3), num(lm["crudo_rtd"]["ancho95_MC_C"], 3)

# ------------------------------------------------------------------ paso 5 (desarrollo)
d5 = leer_json("paso5_experimentos_des.json")
fa, fb = d5["falla"]["a_falla"], d5["falla"]["b_falla"]
V["D_DTP"], V["D_DTP97"] = num(fa["dTp_falla_mediana"], 2), num(fa["dTp_falla_p97.5"], 2)
V["D_TPMAX_A"], V["D_TPMAX_B"] = num(fa["Tp_max_max"], 2), num(fb["Tp_max_max"], 2)
V["D_RECA"], V["D_RECP"] = num(fa["rec_Ta_min_mediana"], 1), num(fa["rec_Tp_1C_h_mediana"], 1)
V["D_FRAC05"] = pct(fa["frac_rec_Tp_0.5C"], 2)
V["D_TAMAX"], V["D_TAMAX97"] = num(fa["Ta_max_falla_mediana"], 1), num(fa["Ta_max_falla_p97.5"], 1)
cr = {(r["comparacion"], r["metrica"]): r for r in leer_csv("paso5_comparacion_ab_CRN.csv")}
c_cic = cr[("b_fuga_x2-a_nominal", "ciclo_trabajo")]
V["CRN_CA"], V["CRN_CB"] = pct(c_cic["media_a"], 2), pct(c_cic["media_b"], 2)
V["CRN_DC"] = num(100 * float(c_cic["dif_b_menos_a"]), 2)
V["CRN_DC_EE"] = num(100 * 1.96 * float(c_cic["se_pareado_CRN"]), 2)
c_e = cr[("b_fuga_x2-a_nominal", "energia_kWh")]
V["CRN_E"] = pct(float(c_e["dif_b_menos_a"]) / float(c_e["media_a"]))
c_tp = cr[("b_falla-a_falla", "Tp_max")]
V["CRN_TP"], V["CRN_TP_EE"] = num(c_tp["dif_b_menos_a"], 3), num(1.96 * float(c_tp["se_pareado_CRN"]), 3)
V["CRN_TA"] = num(cr[("b_falla-a_falla", "Ta_max")]["dif_b_menos_a"], 2)
V["CRN_REC"] = num(cr[("b_falla-a_falla", "rec_Ta_min")]["dif_b_menos_a"], 2)
ratios = [float(r["se_independiente"]) / float(r["se_pareado_CRN"]) for r in cr.values()]
V["CRN_MIN"], V["CRN_MAX"] = num(min(ratios), 1), num(max(ratios), 0)
cg = {(r["escenario"], int(r["N"])): r for r in leer_csv("paso5_convergencia_MC.csv")}
V["CONV_P"] = " → ".join(f"{num(cg[('a_falla', n)]['P_Ta_max_>-15'], 3)} ± {num(1.96 * float(cg[('a_falla', n)]['se_Ta']), 3)}"
                         for n in (100, 200, 400, 800))
V["CONV_P800"] = f"{num(cg[('a_falla', 800)]['P_Ta_max_>-15'], 2)} ± {num(1.96 * float(cg[('a_falla', 800)]['se_Ta']), 2)}"
q100, q800 = cg[("a_falla", 100)], cg[("a_falla", 800)]
V["CONV_TP100"] = f"{num(q100['Tp_max_p97.5'], 2)} ± {num(1.96 * float(q100['se_p97.5']), 2)}"
V["CONV_TP800"] = f"{num(q800['Tp_max_p97.5'], 2)} ± {num(1.96 * float(q800['se_p97.5']), 2)}"
V["OS800"] = f"[{num(q800['Tp_p97.5_ic95_orden_inf'], 2)}; {num(q800['Tp_p97.5_ic95_orden_sup'], 2)}]"
V["CONV_TA100"] = f"{num(q100['Ta_max_p97.5'], 1)} ± {num(1.96 * float(q100['se_Ta_p97.5']), 1)}"
V["CONV_TA800"] = f"{num(q800['Ta_max_p97.5'], 1)} ± {num(1.96 * float(q800['se_Ta_p97.5']), 1)}"
assert q100["Tp_p97.5_ic95_orden_sup"] == "inf"
bf = {int(r["horas_falla"]): r for r in leer_csv("paso5_barrido_duracion_falla.csv")}
V["B6_P97"] = num(bf[6]["Tp_max_p97.5"], 1)
V["B7"] = f"{round(float(bf[7]['P_exc_Tp']) * 200)}/200"
V["B8"] = f"{round(float(bf[8]['P_exc_Tp']) * 200)}/200"
V["B8P"] = pct(bf[8]["P_exc_Tp"], 1)
assert float(bf[6]["P_exc_Tp"]) == 0.0
mc_ = {r["opcion"]: r for r in leer_csv("paso5_mejora_c_desarrollo.csv")}
V["DEV_RMSE_CRU"] = num(mc_["RTD crudo"]["RMSE_C"], 3)
V["DEV_RMSE_CAL"] = num(mc_["RTD calibrado"]["RMSE_C"], 3)
V["DEV_RMSE_FUS"] = num(mc_["Fusión RTD+NTC calibrada (c)"]["RMSE_C"], 3)
V["DEV_W_CAL"] = num(mc_["RTD calibrado"]["ancho95_C"], 3)
V["DEV_W_FUS"] = num(mc_["Fusión RTD+NTC calibrada (c)"]["ancho95_C"], 3)
V["FRAC_EST"] = pct(d5["frac_estable"]["frac_estable_a_nominal"], 1)

# ------------------------------------------------------------------ paso 6 (prueba)
vm = {(r["canal"], r["metodo"], r["condicion"]): r for r in leer_csv("paso6_validacion_medicion.csv")}
E, P, F = "a_nominal:estable", "a_nominal:perturbado", "a_falla:falla_sin_frio"
filas = []
for (c, mt), nom in ((("rtd", "crudo"), "RTD cruda"), (("rtd", "calibrado"), "RTD calibrada"),
                     (("ntc", "crudo"), "NTC cruda"), (("ntc", "calibrado"), "NTC calibrada"),
                     (("fusion", "calibrado"), "Fusión calibrada (c)"), (("pared", "calibrado"), "Pared calibrada"),
                     (("aire_como_Tp", "calibrado"), "Aire (fusión) usado como T<sub>p</sub>")):
    e, p, f = vm[(c, mt, E)], vm[(c, mt, P)], vm[(c, mt, F)]
    clase = ' class="sel"' if c == "fusion" else (' class="esc"' if c == "aire_como_Tp" else "")
    filas.append(f"<tr{clase}><td>{nom}</td><td>{num(e['pru_sesgo'], 4, True)}</td><td>{num(e['pru_rmse'], 3)}</td>"
                 f"<td>{num(e['pru_ancho95'], 2)}</td><td>{pct(e['pru_cobertura'])}</td><td>{pct(p['pru_cobertura'])}</td>"
                 f"<td>{pct(f['pru_cobertura'])}</td><td>{pct(e['pru_cob_p5_tray'])}</td><td>{num(e['des_rmse'], 3)}</td></tr>")
V["TABLA3"] = "\n".join(filas)
V["EE_COB"] = num(max(float(r["pru_cob_se"]) for r in vm.values()), 3)
g = lambda c, mt, k, cond=E: vm[(c, mt, cond)][k]
V["P_RMSE_CRU"], V["P_RMSE_CAL"], V["P_RMSE_FUS"] = num(g("rtd", "crudo", "pru_rmse"), 3), num(g("rtd", "calibrado", "pru_rmse"), 3), num(g("fusion", "calibrado", "pru_rmse"), 3)
V["P_W_CRU"], V["P_W_FUS"], V["P_W_NTC"] = num(g("rtd", "crudo", "pru_ancho95"), 2), num(g("fusion", "calibrado", "pru_ancho95"), 2), num(g("ntc", "crudo", "pru_ancho95"), 2)
V["P_P5_CRU"], V["P_P5_FUS"] = pct(g("rtd", "crudo", "pru_cob_p5_tray")), pct(g("fusion", "calibrado", "pru_cob_p5_tray"))
p5cal = [float(g(c, "calibrado", "pru_cob_p5_tray")) for c in ("rtd", "ntc", "fusion", "pared")]
V["P5CAL_MIN"], V["P5CAL_MAX"] = pct(min(p5cal)), pct(max(p5cal))
V["RED_RMSE"] = pct(1 - float(g("fusion", "calibrado", "pru_rmse")) / float(g("rtd", "crudo", "pru_rmse")), 0)
V["RED_FUS_CAL"] = pct(1 - float(g("fusion", "calibrado", "pru_rmse")) / float(g("rtd", "calibrado", "pru_rmse")), 1)
V["PX_RMSE_E"], V["PX_RMSE_P"], V["PX_RMSE_F"] = (num(vm[("aire_como_Tp", "calibrado", k)]["pru_rmse"], 2) for k in (E, P, F))
V["PX_COB_E"], V["PX_COB_F"] = pct(g("aire_como_Tp", "calibrado", "pru_cobertura")), pct(g("aire_como_Tp", "calibrado", "pru_cobertura", F))
ri = {r["escenario"]: r for r in leer_csv("paso6_riesgo_producto_prueba.csv")}
V["T_TPMAX_A"], V["T_TPMAX_B"] = num(ri["a_falla"]["Tp_max_max"], 2), num(ri["b_falla"]["Tp_max_max"], 2)
V["T_P97_A"] = f"{num(ri['a_falla']['Tp_max_p97.5'], 2)} ± {num(1.96 * float(ri['a_falla']['se_p97.5']), 2)}"
V["T_RECA"], V["T_RECA97"] = num(ri["a_falla"]["rec_Ta_min_mediana"], 1), num(ri["a_falla"]["rec_Ta_min_p97.5"], 1)
V["T_RECP"], V["T_FRACP"] = num(ri["a_falla"]["rec_Tp_1C_h_mediana"], 1), pct(ri["a_falla"]["frac_Tp_recupera_1C"], 0)
V["T_DTP"] = num(ri["a_falla"]["dTp_falla_mediana"], 2)
V["T_CIC_A"], V["T_CIC_B"] = pct(ri["a_nominal"]["ciclo_trabajo_medio"], 2), pct(ri["b_fuga_x2"]["ciclo_trabajo_medio"], 2)
V["T_TFUERA"] = num(max(float(r["t_fuera_Tp_min_max"]) for r in ri.values()), 0)
assert all(r["n_excursiones_Tp"] == "0" for r in ri.values())
V["COTA"] = pct(ri["a_falla"]["cota_sup95_P_exc"], 2)

# ------------------------------------------------------------------ derivados
sys.path.insert(0, str(AQUI.parent))
import calibracion as cal  # noqa: E402
V["MARGEN"] = num(-15.0 - max(float(fa["Tp_max_max"]), float(fb["Tp_max_max"]), float(ri["b_falla"]["Tp_max_max"])), 1)
V["D_TPMAX_B1"] = num(fb["Tp_max_max"], 1)
V["RATIO_RES"] = num(float(rs["rtd"]["res_C_por_LSB_-25C"]) / float(rs["ntc"]["res_C_por_LSB_-25C"]), 0)
V["UCAL_RTD"], V["UCAL_NTC"] = num(cal.u_calibracion(-25.0, "rtd"), 3), num(cal.u_calibracion(-25.0, "ntc"), 3)
V["COTA200"] = pct(3 / 200, 1)
dd = max(abs(float(r["pru_rmse"]) - float(r["des_rmse"])) for k, r in vm.items() if k[0] != "aire_como_Tp")
V["DIF_DEV_PRU"] = num(dd, 3)

plantilla = (AQUI / "plantilla_informe_E2.html").read_text(encoding="utf-8")
salida = plantilla
for k, v in V.items():
    salida = salida.replace(f"@@{k}@@", v)
assert "@@" not in salida, "quedó un marcador sin llenar: " + salida[salida.index("@@"):salida.index("@@") + 30]
(AQUI / "informe_E2.html").write_text(salida, encoding="utf-8")
pdf = AQUI / "Informe_E2_JuanDiegoGarcia.pdf"
subprocess.run([str(CHROME), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", (AQUI / "informe_E2.html").as_uri()], check=True, capture_output=True)
print("PDF:", pdf)
if "--valores" in sys.argv:
    for k, v in V.items():
        if not k.startswith("TABLA"):
            print(k, "=", v)
