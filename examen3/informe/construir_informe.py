"""Llena la plantilla del informe con los números de resultados/ y genera el PDF con Chrome.

Así la tabla y las cifras del informe salen directamente de los archivos de resultados.
Uso:  python examen3/informe/construir_informe.py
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
NOMBRES = {"nominal": "Nominal", "puerta_oculta": "Puerta oculta", "perdida": "Pérdida 10 min", "falla": "Falla 2 h"}
METODOS = {"ingenuo": "Aire RTD (ingenuo)", "KF-3": "KF-3", "PF-3/200": "PF-3 · 200",
           "PF-3/1000": "PF-3 · 1000", "KF-6": "KF-6", "PF-6/1000": "PF-6 · 1000"}


def num(x, d=2, signo=False):
    if x in ("", None):
        return "–"
    v = float(x)
    s = f"{v:+.{d}f}" if signo else f"{v:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def porcentaje(x):
    if x in ("", None):
        return "–"
    v = 100 * float(x)
    return (f"{v:.1f}" if v < 10 or 99 < v < 100 else f"{v:.0f}").replace(".", ",") + " %"


filas = list(csv.DictReader(open(RES / "tabla_metodos.csv", encoding="utf-8")))
html = []
for i, r in enumerate(filas):
    esc = r["escenario"]
    primera = i == 0 or filas[i - 1]["escenario"] != esc
    pf = r["metodo"].startswith("PF")
    N = int(r["metodo"].split("/")[1]) if pf else None
    neff = f"{float(r['neff_medio']) / N:.2f} · {float(r['remuestreos']):.0f}".replace(".", ",") if pf else ""
    clase = ' class="esc' + (' sel' if r["metodo"] == "KF-6" else '') + '"' if primera else (
        ' class="sel"' if r["metodo"] == "KF-6" else "")
    html.append(f'<tr{clase}><td>{NOMBRES[esc] if primera else ""}</td><td>{METODOS[r["metodo"]]}</td>'
                f'<td>{num(r["rmse"])}</td><td>{num(r["sesgo"], signo=True)}</td><td>{num(r["ancho"])}</td>'
                f'<td>{num(r["ancho_ultima_hora"], 3)}</td><td>{porcentaje(r["cobertura"])}</td></tr>')

t = {}
for r in csv.DictReader(open(RES / "tiempos.csv", encoding="utf-8")):
    t.setdefault(r["metodo"], []).append(float(r["us_por_muestra"]))
media = lambda m: f"{sum(t[m]) / len(t[m]):.0f}"
kf = f"{(sum(t['KF-3']) + sum(t['KF-6'])) / (len(t['KF-3']) + len(t['KF-6'])):.0f}"

sens = json.load(open(RES / "sensibilidad_alarmas.json", encoding="utf-8"))
corr = [v for k, v in sens["por_corrida"].items() if k.startswith("falla")]


def resumen(m):
    r = [c[m] for c in corr]
    conf = [x["demora_min"] for x in r if x["demora_min"] is not None]
    aviso = [x["demora_aviso_min"] for x in r if x["demora_aviso_min"] is not None]
    return {"n": len(r), "exc": sum(x["excursion_real"] for x in r), "conf": conf, "aviso": aviso,
            "falsas": sum(x["falsas"] for x in r), "muestras": sum(x["muestras_excursion"] for x in r)}


k6, p6 = resumen("KF-6"), resumen("PF-6/1000")
rango_dem = lambda v: f"{num(min(v), 0)}–{num(max(v), 0)} min" if v else "–"
alarmas = ("<ul>"
           f"<li>T<sub>p</sub> supera el límite en las {k6['exc']} corridas, por menos de 1 °C.</li>"
           f"<li><b>KF-6</b>: aviso (intervalo indeterminado) en las {len(k6['aviso'])} corridas, sin demora; alarma "
           f"confirmada (intervalo completamente fuera) en {len(k6['conf'])} de {k6['n']}, con demora de {rango_dem(k6['conf'])}. "
           f"En las otras la excursión es menor que el semiancho del intervalo. {k6['falsas']} muestras de alarma falsa.</li>"
           f"<li><b>PF-6</b>: confirma en {len(p6['conf'])} de {p6['n']} corridas y antes, pero con {p6['falsas']} muestras "
           f"de alarma falsa por sus intervalos angostos.</li>"
           "<li>Un intervalo bien calibrado se traduce en alarmas confiables.</li></ul>")

plantilla = (AQUI / "plantilla_informe_E3.html").read_text(encoding="utf-8")
salida = (plantilla.replace("@@FILAS@@", "\n".join(html)).replace("@@T_KF@@", kf)
          .replace("@@T_PF200@@", media("PF-3/200")).replace("@@T_PF1000@@", media("PF-3/1000"))
          .replace("@@T_PF6@@", media("PF-6/1000")).replace("@@ALARMAS@@", alarmas))
assert "@@" not in salida, "quedó un marcador sin llenar"
(AQUI / "informe_E3.html").write_text(salida, encoding="utf-8")
pdf = AQUI / "Informe_E3_JuanDiegoGarcia.pdf"
subprocess.run([str(CHROME), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", (AQUI / "informe_E3.html").as_uri()], check=True,
               capture_output=True)
print("PDF:", pdf)
