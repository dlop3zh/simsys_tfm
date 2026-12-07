"""
Experimento (revisión de la Entrega 2): ¿cuánto varía la Precision@10 con la muestra?

- Para cada conjunto de datos, 30 muestras distintas de 300 consultas (semillas 0–29).
- Para la prueba de dificultad (clientes), 5 conjuntos regenerados por cada λ
  (semillas de generación 42–46) y 30 muestras de 300 consultas en cada uno.

Se guarda el resultado de cada muestra y un resumen con la media, el intervalo del 95 %
(percentiles 2,5 y 97,5 de las muestras), el mínimo y el % de muestras que llega a 3 veces el azar.

Uso: python experimentos/variabilidad_precision.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comparar_medidas as cm  # noqa: E402
import config  # noqa: E402

N_MUESTRAS, SEMILLAS_DATOS = 30, [42, 43, 44, 45, 46]
OUT = config.OUTPUT_DIR / "fase2"


def evaluar_muestras(df, id_col, seg_col, excluir, etiqueta):
    ids, Xs, Xc = cm.preparar(df, id_col, excluir, "StandardScaler")
    _, Xraw, _ = cm.preparar(df, id_col, excluir, None)
    _, Xmm, _ = cm.preparar(df, id_col, excluir, "MinMaxScaler")
    y = df.set_index(id_col).loc[ids, seg_col].to_numpy()
    medidas = {
        "Híbrida estandarizada (propuesta)": lambda q: cm.sim_hybrid(Xs, Xc, q),
        "Híbrida sin normalizar (producción)": lambda q: cm.sim_hybrid(Xraw, Xc, q),
        "Gower clásica": lambda q: cm.sim_gower(Xraw, Xc, q),
        "Euclídea (estandarizada + one-hot)": lambda q: cm.sim_euclid(Xs, Xc, q),
        "Coseno solo numéricas": lambda q: cm.sim_coseno(Xs, Xc, q),
        "Volumen (referencia)": lambda q: cm.sim_volume(Xmm, Xc, q),
    }
    filas = []
    for s in range(N_MUESTRAS):
        q = np.random.default_rng(s).choice(len(ids), cm.N_QUERIES, replace=False)
        for nombre, f in medidas.items():
            p, a = cm.precision_at_k(f(q), q, y)
            filas.append({**etiqueta, "MUESTRA": s, "MEDIDA": nombre, "PRECISION@10": p, "AZAR": a, "MEJORA": p / a})
    return filas


def resumir(det, claves):
    g = det.groupby(claves + ["MEDIDA"], sort=False)
    return g.agg(MEDIA=("PRECISION@10", "mean"), P2_5=("PRECISION@10", lambda x: np.percentile(x, 2.5)),
                 P97_5=("PRECISION@10", lambda x: np.percentile(x, 97.5)), MINIMO=("PRECISION@10", "min"),
                 DESV=("PRECISION@10", "std"), AZAR=("AZAR", "mean"), MEJORA_MEDIA=("MEJORA", "mean"),
                 MEJORA_MIN=("MEJORA", "min"),
                 PCT_MUESTRAS_3X=("MEJORA", lambda x: float((x >= 3).mean()))).round(4).reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    filas = []
    for proy in ("CLIENTES", "LOCALES"):
        c = config.PROYECTOS[proy]
        df = pd.read_excel(c["fichero"])
        filas += evaluar_muestras(df, c["id"], c["columna_validacion"], c["excluir"], {"PROYECTO": proy})
        print(proy, "ok")
    det = pd.DataFrame(filas)
    det.to_csv(OUT / "variabilidad_muestras.csv", index=False)
    res = resumir(det, ["PROYECTO"])
    res.to_csv(OUT / "variabilidad_resumen.csv", index=False)
    print(res.to_string(index=False))

    c = config.PROYECTOS["CLIENTES"]
    filas = []
    for lam in (0.0, 0.5, 0.75):
        for sd in SEMILLAS_DATOS:
            df = cm.clientes_con_dificultad(lam, seed=sd)
            filas += evaluar_muestras(df, c["id"], c["columna_validacion"], c["excluir"],
                                      {"LAMBDA": lam, "SEMILLA_DATOS": sd})
            print("lambda", lam, "datos", sd, "ok")
    det = pd.DataFrame(filas)
    det.to_csv(OUT / "dificultad_muestras.csv", index=False)
    res = resumir(det, ["LAMBDA"])
    res.to_csv(OUT / "dificultad_resumen.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
