"""Paso 1 · Gemelo sin sensores ni ruido: 12 h con termostato y pruebas físicas (con asserts)."""
import numpy as np

import config
import gemelo as g
from modelo import NOMINAL, X0

plt = config.estilo()


def main():
    p = g.params_arrays(NOMINAL)
    Te = np.array([NOMINAL.Te])
    chequeos = {}

    # (1) Equilibrio: todo a Te y qc = 0 -> no debe moverse
    o = g.simular(p, Te, x0=np.full(3, NOMINAL.Te), q_fijo=0.0, horizonte=12 * 3600)
    dev = max(np.abs(o[k] - NOMINAL.Te).max() for k in ("Ta", "Tp", "Tw"))
    chequeos["equilibrio_desviacion_max_C"] = dev
    assert dev < 1e-9, dev

    # (2) Calentamiento sin refrigeración desde X0 (q = 0 durante 12 h)
    oc = g.simular(p, Te, q_fijo=0.0)
    for k in ("Ta", "Tp", "Tw"):
        assert np.all(np.diff(oc[k][:, 0]) >= -1e-12), k   # monótono creciente
        assert oc[k][-1, 0] < NOMINAL.Te                     # acotado por Te
    chequeos["calentamiento_12h_Ta_Tp_Tw_final_C"] = [oc[k][-1, 0] for k in ("Ta", "Tp", "Tw")]

    # (3) Más extracción -> más enfriamiento (q constante 250 vs 300 W, 1 h)
    o250 = g.simular(p, Te, q_fijo=250.0, horizonte=3600)
    o300 = g.simular(p, Te, q_fijo=300.0, horizonte=3600)
    assert np.all(o300["Ta"][1:] < o250["Ta"][1:]) and o300["Tp"][-1, 0] < o250["Tp"][-1, 0]
    chequeos["Ta_1h_q250_vs_q300_C"] = [o250["Ta"][-1, 0], o300["Ta"][-1, 0]]

    # (4) Abrir la puerta añade calor (q = 250 W constante, puerta abierta 10 min vs cerrada)
    P = g.mascara_puerta([[(0.0, 600.0)]], horizonte=600)
    oa = g.simular(p, Te, q_fijo=250.0, horizonte=600, puerta=P)
    occ = g.simular(p, Te, q_fijo=250.0, horizonte=600)
    assert np.all(oa["Ta"][1:] > occ["Ta"][1:])
    chequeos["Ta_10min_puerta_abierta_vs_cerrada_C"] = [oa["Ta"][-1, 0], occ["Ta"][-1, 0]]

    # (5) Retraso del producto: en el calentamiento, Tp sube mucho menos que Ta en la 1.ª hora;
    #     constante de tiempo Cp/Gap y amplitud del ciclo del termostato
    i1h = int(3600 / config.TS)
    dTa, dTp = oc["Ta"][i1h, 0] - X0[0], oc["Tp"][i1h, 0] - X0[1]
    assert dTp < 0.2 * dTa
    chequeos["calentamiento_1h_dTa_dTp_C"] = [dTa, dTp]
    chequeos["tau_producto_h"] = NOMINAL.Cp / NOMINAL.Gap / 3600

    # Operación nominal 12 h con termostato (RK4 1 s)
    o1 = g.simular(p, Te)
    o05 = g.simular(p, Te, dt=0.5)
    oe1 = g.simular(p, Te, metodo="euler")
    xex = g.simular_exacta(NOMINAL)
    amp_a = np.ptp(o1["Ta"][len(o1["t"]) // 2:, 0])
    amp_p = np.ptp(o1["Tp"][len(o1["t"]) // 2:, 0])
    assert amp_p < 0.1 * amp_a
    chequeos["amplitud_ciclo_Ta_Tp_C"] = [amp_a, amp_p]

    # (6) Convergencia temporal: 1 s vs 0.5 s (RK4), Euler 1 s y exacta por modo
    est = np.stack([o1[k][:, 0] for k in ("Ta", "Tp", "Tw")], 1)
    est05 = np.stack([o05[k][:, 0] for k in ("Ta", "Tp", "Tw")], 1)
    este = np.stack([oe1[k][:, 0] for k in ("Ta", "Tp", "Tw")], 1)
    # En lazo cerrado la diferencia punto a punto de Ta NO es buena medida: el instante de
    # conmutación se cuantiza al paso y la fase del ciclo límite deriva (ver BITACORA.md).
    dif = np.abs(est - est05).max(0)
    chequeos["lazo_cerrado_max_dif_puntual_1s_vs_0p5s_Ta_Tp_Tw_C"] = dif
    chequeos["max_dif_rk4_vs_exacta_C"] = np.abs(est - xex).max(0)
    chequeos["max_dif_euler_vs_exacta_C"] = np.abs(este - xex).max(0)
    # (6a) Lazo abierto (misma entrada): 12 h sin refrigeración y 1 h con q = 250 W
    for nombre, kw in (("q0_12h", dict(q_fijo=0.0)), ("q250_1h", dict(q_fijo=250.0, horizonte=3600))):
        a1, a05 = g.simular(p, Te, **kw), g.simular(p, Te, dt=0.5, **kw)
        d = max(np.abs(a1[k] - a05[k]).max() for k in ("Ta", "Tp", "Tw"))
        chequeos[f"lazo_abierto_{nombre}_max_dif_1s_vs_0p5s_C"] = d
        assert d < 1e-6, d
    # (6b) Lazo cerrado: estadísticos del ciclo y del producto deben coincidir
    def estad(o):
        on = o["q"][:, 0] > 0
        sub = np.flatnonzero(np.diff(on.astype(int)) == 1) * config.TS
        return np.array([on.mean(), np.diff(sub).mean() / 60, o["Ta"][:, 0].mean(),
                         o["Tp"][:, 0].mean(), o["Tp"][-1, 0]])
    e1, e05 = estad(o1), estad(o05)
    chequeos["lazo_cerrado_estadisticos_[ciclo,periodo_min,Ta_media,Tp_media,Tp_final]_1s"] = e1
    chequeos["lazo_cerrado_estadisticos_0p5s"] = e05
    assert abs(e1[0] - e05[0]) < 0.01 and abs(e1[1] - e05[1]) < 0.2 and np.abs(e1[2:] - e05[2:]).max() < 0.05
    assert dif[1] < 0.05 and dif[2] < 0.05      # producto y pared convergen punto a punto
    on = o1["q"][:, 0] > 0
    chequeos["ciclo_trabajo"] = on.mean()
    chequeos["n_encendidos"] = int(np.sum(np.diff(on.astype(int)) == 1))
    chequeos["energia_12h_kWh"] = o1["energia"][0] / 3.6e6
    chequeos["Ta_rango_C"] = [o1["Ta"].min(), o1["Ta"].max()]
    chequeos["Tp_rango_C"] = [o1["Tp"].min(), o1["Tp"].max()]
    config.guardar_json("paso1_chequeos.json", chequeos)

    # Figura (ancho de página, 3 paneles)
    th = o1["t"] / 3600
    fig, ax = plt.subplots(1, 3, figsize=(config.ANCHO, 2.35))
    ax[0].plot(th, oc["Ta"][:, 0], label="Aire $T_a$")
    ax[0].plot(th, oc["Tp"][:, 0], label="Producto $T_p$")
    ax[0].plot(th, oc["Tw"][:, 0], label="Pared $T_w$")
    ax[0].set(title="(a) Sin refrigeración ($q_c$ = 0)", xlabel="Tiempo [h]", ylabel="Temperatura [°C]")
    ax[0].legend()
    sel = th <= 1
    ax[1].plot(th[sel] * 60, o1["Ta"][sel, 0], label="$T_a$")
    ax[1].plot(th[sel] * 60, o1["Tp"][sel, 0], lw=1.6, label="$T_p$")
    ax[1].step(th[sel] * 60, -27.3 + o1["q"][sel, 0] / 250 * 0.6, where="post", color="0.4", lw=.7,
               label="Compresor")
    ax[1].set(title="(b) Ciclo del termostato (1 h)", xlabel="Tiempo [min]", ylabel="Temperatura [°C]",
              ylim=(-27.6, -23.2))
    ax[1].legend(ncol=3, loc="upper center", handlelength=1.2, columnspacing=0.8)
    ax[2].semilogy(th, np.abs(est[:, 0] - est05[:, 0]) + 1e-13, lw=.8, label="RK4 1 s frente a 0,5 s")
    ax[2].semilogy(th, np.abs(este[:, 0] - xex[:, 0]) + 1e-13, lw=.8, alpha=.8, label="Euler 1 s frente a exacta")
    ax[2].semilogy(th, np.abs(est[:, 0] - xex[:, 0]) + 1e-13, lw=.8, label="RK4 1 s frente a exacta")
    ax[2].set(title="(c) Convergencia temporal de $T_a$", xlabel="Tiempo [h]", ylabel="|Δ$T_a$| [°C]",
              ylim=(1e-13, 30))
    ax[2].legend(loc="center right", fontsize=7)
    config.guardar_fig(fig, "fig2_gemelo.png")
    print("Paso 1 OK:", {k: np.round(v, 4) for k, v in chequeos.items()})
    return chequeos


if __name__ == "__main__":
    main()
