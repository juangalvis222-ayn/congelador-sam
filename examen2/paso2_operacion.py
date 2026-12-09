"""Paso 2 · Operación: termostato, fuga por sello, apertura manual de 60 s a la hora 2 frente a
puerta cerrada desde el mismo estado, y aperturas aleatorias (separata)."""
import numpy as np

import config
import gemelo as g
from modelo import NOMINAL

plt = config.estilo()


def main():
    p = g.params_arrays(NOMINAL)
    Te = np.array([NOMINAL.Te])
    r = {}

    # --- apertura manual 60 s en t = 2 h vs cerrada (mismo estado a las 2 h: simulación determinista)
    t0 = 2 * 3600.0
    Pm = g.mascara_puerta([[(t0, t0 + 60.0)]])
    oc = g.simular(p, Te)
    oa = g.simular(p, Te, puerta=Pm)
    i0 = int(t0 / config.TS)
    assert np.allclose(oa["Ta"][:i0 + 1], oc["Ta"][:i0 + 1])      # mismo estado inicial
    t = oc["t"]
    v1 = (t >= t0) & (t < t0 + 3600)
    dTa = oa["Ta"][:, 0] - oc["Ta"][:, 0]
    dTp = oa["Tp"][:, 0] - oc["Tp"][:, 0]
    r["manual"] = {
        "Ta_pico_abierta_C": oa["Ta"][v1, 0].max(),
        "Ta_pico_cerrada_C": oc["Ta"][v1, 0].max(),
        "Ta_sube_durante_apertura_C": oa["Ta"][i0 + 6, 0] - oa["Ta"][i0, 0],
        "dTp_max_C": dTp.max(),
        "t_dTp_max_h": t[np.argmax(dTp)] / 3600,
        "energia_extra_1h_Wh": (oa["q"][v1, 0].sum() - oc["q"][v1, 0].sum()) * config.TS / 3600,
        # calor ADICIONAL por la apertura: solo el término Gd·(Te − Ta); el de Gs entra siempre
        # (también con la puerta cerrada) y no es atribuible a la apertura
        "calor_adicional_apertura_J": float(np.sum(NOMINAL.Gd * (NOMINAL.Te - oa["Ta"][i0:i0 + 6, 0]) * config.TS)),
        "t_vuelta_banda_min": (t[i0 + np.argmax(oa["Ta"][i0 + 6:, 0] <= -24.0) + 6] - (t0 + 60)) / 60,
    }

    # --- fuga por el sello: Gs ×0, ×1, ×2, ×4 (12 h, puerta cerrada)
    filas = []
    for f in (0.0, 1.0, 2.0, 4.0):
        pf = g.params_arrays(NOMINAL.escalar(Gs=f) if f > 0 else NOMINAL.escalar(Gs=1e-12))
        o = g.simular(pf, Te)
        on = o["q"][:, 0] > 0
        filas.append([f, NOMINAL.Gs * f, on.mean(), o["energia"][0] / 3.6e6,
                      int(np.sum(np.diff(on.astype(int)) == 1)), o["Ta"][:, 0].mean(), o["Tp"][-1, 0]])
    config.guardar_csv("paso2_fuga_sello.csv", filas,
                       ["factor_Gs", "Gs_W_K", "ciclo_trabajo", "energia_12h_kWh", "encendidos",
                        "Ta_media_C", "Tp_final_C"])
    r["fuga"] = {f"x{int(fi[0])}": dict(ciclo=fi[2], energia_kWh=fi[3]) for fi in filas}
    assert filas[2][2] > filas[1][2] > filas[0][2]          # más fuga -> más trabajo del compresor

    # --- aperturas aleatorias (semilla 101, parámetros nominales)
    rng = np.random.default_rng(101)
    puertas = g.generar_puertas(rng)
    Pr = g.mascara_puerta([puertas])
    orr = g.simular(p, Te, puerta=Pr)
    r["aleatoria"] = {
        "n_aperturas": len(puertas),
        "duracion_total_s": sum(b - a for a, b in puertas),
        "Ta_max_C": orr["Ta"].max(), "Tp_max_C": orr["Tp"].max(), "Tp_min_C": orr["Tp"].min(),
        "ciclo_trabajo": (orr["q"][:, 0] > 0).mean(),
        "energia_kWh": orr["energia"][0] / 3.6e6,
        "aperturas_h": [[a / 3600, (b - a)] for a, b in puertas],
    }
    config.guardar_json("paso2_operacion.json", r)

    # --- figura (una columna, 2 paneles)
    th = t / 3600
    fig, ax = plt.subplots(2, 1, figsize=(config.COLUMNA, 3.3))
    z = (th >= 1.9) & (th <= 2.6)
    ax[0].plot(th[z] * 60 - 120, oc["Ta"][z, 0], label="Puerta cerrada")
    ax[0].plot(th[z] * 60 - 120, oa["Ta"][z, 0], label="Apertura de 60 s")
    ax[0].axvspan(0, 1, color="tab:red", alpha=.15)
    ax[0].set(title="(a) Aire desde el mismo estado (hora 2)", xlabel="Minutos desde la hora 2", ylabel="$T_a$ [°C]")
    ax[0].legend(loc="upper right")
    ax[1].plot(th, dTp * 1000, color="tab:purple", lw=.8)
    ax[1].axvline(2, color="tab:red", lw=.8, ls="--")
    ax[1].set(title="(b) Producto: $T_p$(apertura) − $T_p$(cerrada)", xlabel="Tiempo [h]", ylabel="Δ$T_p$ [m°C]")
    config.guardar_fig(fig, "fig3_puerta.png")
    print("Paso 2 OK:", r["manual"], filas, {k: v for k, v in r["aleatoria"].items() if k != "aperturas_h"})
    return r


if __name__ == "__main__":
    main()
