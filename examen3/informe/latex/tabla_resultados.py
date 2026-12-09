"""Genera tabla_resultados.tex (Tabla II del informe) a partir de resultados/tabla_metodos.csv."""
import csv
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RES = AQUI.parents[1] / "resultados"
NOMBRES = {"nominal": "Nominal", "puerta_oculta": "Puerta oculta", "perdida": "Pérdida 10 min", "falla": "Falla 2 h"}
METODOS = {"ingenuo": "Aire RTD (ingenuo)", "KF-3": "KF-3", "PF-3/200": "PF-3, 200",
           "PF-3/1000": "PF-3, 1000", "KF-6": "KF-6", "PF-6/1000": "PF-6, 1000"}


def num(x, d=2, signo=False):
    if x in ("", None):
        return "--"
    v = float(x)
    s = f"{v:+.{d}f}" if signo else f"{v:.{d}f}"
    return s.replace(".", ",").replace("-", r"\textminus{}")


def pct(x):
    if x in ("", None):
        return "--"
    v = 100 * float(x)
    s = f"{v:.1f}" if v < 10 or 99 < v < 100 else f"{v:.0f}"
    return s.replace(".", ",") + r"\,\%"


filas = list(csv.DictReader(open(RES / "tabla_metodos.csv", encoding="utf-8")))
out = []
for i, r in enumerate(filas):
    esc = r["escenario"]
    primera = i == 0 or filas[i - 1]["escenario"] != esc
    if primera and i > 0:
        out.append(r"\midrule")
    celdas = [NOMBRES[esc] if primera else "", METODOS[r["metodo"]], num(r["rmse"]), num(r["sesgo"], signo=True),
              num(r["ancho"]), num(r["ancho_ultima_hora"], 3), pct(r["cobertura"])]
    if r["metodo"] == "KF-6":
        celdas = celdas[:1] + [r"\textbf{" + c + "}" for c in celdas[1:]]
        out.append(r"\rowcolor{azulclaro}" + " & ".join(celdas) + r" \\")
    else:
        out.append(" & ".join(celdas) + r" \\")
(AQUI / "tabla_resultados.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
print("tabla_resultados.tex lista")
