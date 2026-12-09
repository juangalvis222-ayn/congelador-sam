"""Genera las filas de las Tablas II, III y IV del informe LaTeX a partir de resultados/.

Escribe tabla_cadena.tex, tabla_linmc.tex y tabla_prueba.tex (solo filas; main.tex las
incluye con \\csname @@input\\endcsname). Misma lógica y redondeo que construir_informe.py.
Uso:  python tablas_e2.py
"""
import csv
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RES = AQUI.parents[1] / "resultados"


def num(x, d=2, signo=False):
    v = float(x)
    s = f"{v:+.{d}f}" if signo else f"{v:.{d}f}"
    s = s.replace(".", ",")
    return s.replace("-", r"\textminus{}").replace("+", "$+$")


def pct(x, d=1):
    return f"{100 * float(x):.{d}f}".replace(".", ",") + r"\,\%"


def leer_csv(nombre):
    return list(csv.DictReader(open(RES / nombre, encoding="utf-8")))


def escribir(nombre, filas):
    (AQUI / nombre).write_text("\n".join(filas) + "\n", encoding="utf-8")
    print(nombre, "listo")


# ---------------------------------------------------------------- Tabla II: cadena y validación
rs = {r["sensor"]: r for r in leer_csv("paso3_resolucion_saturacion.csv")}
cv = [r for r in leer_csv("paso3_calibracion_validacion.csv") if r["fase"] == "validación"]


def rango(canal, col, d=3):
    v = [float(r[col]) for r in cv if r["canal"] == canal]
    return f"{num(min(v), d)}--{num(max(v), d)}"


filas = []
for c, nom in (("rtd", "RTD"), ("ntc", "NTC"), ("pared", "Pared")):
    res = num(rs[c]["res_C_por_LSB_-25C"], 4 if c == "rtd" else 5) if c in rs else "--"
    filas.append(" & ".join([nom, res, rango(c, "RMSE_crudo_C"), rango(c, "RMSE_corregido_C"),
                             rango(c, "u_predicha_C")]) + r" \\")
escribir("tabla_cadena.tex", filas)

# ---------------------------------------------------------------- Tabla III: lineal frente a MC
lm = {r["salida"]: r for r in leer_csv("paso4_lineal_vs_montecarlo.csv")}
nom4 = {"crudo_rtd": "RTD cruda", "crudo_ntc": "NTC cruda", "crudo_pared": "Pared cruda",
        "cal_rtd": "RTD calibrada", "cal_ntc": "NTC calibrada", "cal_pared": "Pared calibrada",
        "fusion": "Fusión RTD+NTC"}
filas = []
for k, nom in nom4.items():
    r = lm[k]
    filas.append(" & ".join([nom, num(r["u_lineal_C"], 4), num(r["u_MC_C"], 4), num(r["ancho95_lineal_C"], 3),
                             num(r["ancho95_MC_C"], 3), pct(r["cobertura_MC_de_pm1.96u_lin"])]) + r" \\")
escribir("tabla_linmc.tex", filas)

# ---------------------------------------------------------------- Tabla IV: validación en prueba
vm = {(r["canal"], r["metodo"], r["condicion"]): r for r in leer_csv("paso6_validacion_medicion.csv")}
E, P, F = "a_nominal:estable", "a_nominal:perturbado", "a_falla:falla_sin_frio"
filas = []
for (c, mt), nom in ((("rtd", "crudo"), "RTD cruda"), (("rtd", "calibrado"), "RTD calibrada"),
                     (("ntc", "crudo"), "NTC cruda"), (("ntc", "calibrado"), "NTC calibrada"),
                     (("fusion", "calibrado"), "Fusión calibrada (c)"), (("pared", "calibrado"), "Pared calibrada"),
                     (("aire_como_Tp", "calibrado"), r"Aire (fusión) como $T_p$")):
    e, p, f = vm[(c, mt, E)], vm[(c, mt, P)], vm[(c, mt, F)]
    celdas = [nom, num(e["pru_sesgo"], 4, True), num(e["pru_rmse"], 3), num(e["pru_ancho95"], 2),
              pct(e["pru_cobertura"]), pct(p["pru_cobertura"]), pct(f["pru_cobertura"]),
              pct(e["pru_cob_p5_tray"]), num(e["des_rmse"], 3)]
    if c == "fusion":
        filas.append(r"\rowcolor{azulclaro}" + " & ".join(r"\textbf{" + x + "}" for x in celdas) + r" \\")
    elif c == "aire_como_Tp":
        filas.append(r"\midrule")
        filas.append(" & ".join(celdas) + r" \\")
    else:
        filas.append(" & ".join(celdas) + r" \\")
escribir("tabla_prueba.tex", filas)

# ---------------------------------------------------------------- Tabla III: fuentes de incertidumbre
fu = leer_csv("paso4_fuentes.csv")
assert len(fu) == 29, len(fu)


def par(fila):
    """'uniforme ±0.3' -> ('U', 0.3); 'normal σ=0.05' -> ('N', 0.05)."""
    d = fila["distribucion"]
    return ("U", float(d.split("±")[1])) if d.startswith("uniforme") else ("N", float(d.split("=")[1]))


F = {r["fuente"]: par(r) for r in fu}
grupos = {k: [r["fuente"] for r in fu if r["fuente"].startswith(k)] for k in ("sesgo_", "eref_", "vb_", "v_", "q_")}
assert [len(grupos[k]) for k in ("sesgo_", "eref_", "vb_", "v_", "q_")] == [3, 4, 12, 3, 2]
assert len({F[k] for k in grupos["sesgo_"]}) == 1 and F["sesgo_rtd"][0] == "U"
assert len({F[k] for k in grupos["eref_"]}) == 1
assert all(F[k] == F["q_rtd"] for k in grupos["q_"])
R0N, ALFAN, R25N, BETAN, VREF = 100.0, 0.00385, 10e3, 3950.0, 3.3
tol = [100 * F["dR0"][1] / R0N, 100 * F["dR25"][1] / R25N, 100 * F["dalfa"][1] / ALFAN, 100 * F["dbeta"][1] / BETAN]
assert abs(tol[0] - tol[1]) < 1e-9 and abs(tol[2] - tol[3]) < 1e-9
sv = {c: F[f"vb_{c}_-40"][1] for c in ("rtd", "ntc", "pared")}
for c, sig in (("rtd", 0.15), ("ntc", 0.35), ("pared", 0.20)):
    assert abs(sv[c] - sig / 30 ** 0.5) < 1e-4 and abs(F[f"v_{c}"][1] - sig) < 1e-12


def n(x, d):
    return f"{x:.{d}f}".replace(".", ",")


def nm(x, d):
    """Número con coma decimal para modo matemático."""
    return f"{x:.{d}f}".replace(".", "{,}")


filas = [
    rf"Sesgo $b$ (3) & $\mathcal{{U}}(\pm{nm(F['sesgo_rtd'][1], 1)})$ & \textdegree C & unidad \\",
    rf"$R_0$, $R_{{25}}$ (2) & $\mathcal{{U}}(\pm{nm(tol[0], 1)}\text{{\,\%}})$ & rel. & unidad \\",
    rf"$\alpha$, $\beta$ (2) & $\mathcal{{U}}(\pm{nm(tol[2], 1)}\text{{\,\%}})$ & rel. & unidad \\",
    rf"$e_\mathrm{{ref}}$ (4) & $\mathcal{{N}}(0;\ {nm(F['eref_-40'][1], 2)})$ & \textdegree C & baño, común a canales \\",
    rf"Ruido en baño (12) & $\mathcal{{N}}(0;\ \sigma/\sqrt{{30}})$ & \textdegree C & baño y canal \\",
    rf"Ruido $v$ (3) & $\mathcal{{N}}(0;\ \sigma)$ & \textdegree C & muestra \\",
    rf"Cuantización (2) & $\mathcal{{U}}(\pm\tfrac12\,\mathrm{{LSB}})$ & V & muestra \\",
    rf"$V_\mathrm{{ref}}$ (1) & $\mathcal{{U}}(\pm{nm(F['dVref'][1], 3)})$ & V & unidad; común, se cancela \\",
]
NOTA_FUENTES = (rf"$\sigma$ = {n(F['v_rtd'][1], 2)}/{n(F['v_ntc'][1], 2)}/{n(F['v_pared'][1], 2)}\gC{{}} (RTD/NTC/pared); "
                rf"$\tfrac12$\,LSB = {n(F['q_rtd'][1] * 1e6, 1)}\,\textmu V; $V_\mathrm{{ref}}$: {n(100 * F['dVref'][1] / VREF, 0)}\,\% supuesto. "
                r"Entre paréntesis, número de fuentes (29 en total).")
(AQUI / "nota_fuentes.tex").write_text(NOTA_FUENTES + "\n", encoding="utf-8")
escribir("tabla_fuentes.tex", filas)
