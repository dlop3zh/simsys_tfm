"""
Experimento (revisión de la Entrega 2): ¿cambia la fase 2 si el grafo se construye con otra
medida? Se repite el grafo de 15 vecinos + Leiden con la euclídea estandarizada (+ one-hot / √2)
y con el coseno solo de las numéricas, y se compara con la híbrida estandarizada.

Uso: python experimentos/sensibilidad_grafo_medida.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comparar_medidas as cm  # noqa: E402
import config  # noqa: E402
from simsys.communities import evaluate_graph  # noqa: E402
from simsys.graph_manager import knn_graph  # noqa: E402

K, SEEDS, MIN_SIZE = 15, [0, 1, 2, 3, 4], 20


def top_k(sim_fn, n, k=K, chunk=500):
    best_s = np.zeros((n, k)); best_j = np.zeros((n, k), int)
    for i in range(0, n, chunk):
        q = np.arange(i, min(n, i + chunk))
        S = sim_fn(q)
        S[np.arange(len(q)), q] = -np.inf
        j = np.argpartition(-S, k, axis=1)[:, :k]
        s = np.take_along_axis(S, j, 1)
        o = np.argsort(-s, axis=1)
        best_s[q], best_j[q] = np.take_along_axis(s, o, 1), np.take_along_axis(j, o, 1)
    return best_s, best_j


def main():
    filas = []
    for proy in ("CLIENTES", "LOCALES"):
        c = config.PROYECTOS[proy]
        df = pd.read_excel(c["fichero"])
        ids, Xs, Xc = cm.preparar(df, c["id"], c["excluir"], "StandardScaler")
        y = df.set_index(c["id"]).loc[ids, c["columna_validacion"]].to_numpy()
        medidas = {
            "Híbrida estandarizada": (lambda q: cm.sim_hybrid(Xs, Xc, q), lambda s: 100 * s),
            "Euclídea (estandarizada + one-hot)": (lambda q: cm.sim_euclid(Xs, Xc, q), lambda s: 100 / (1 + np.sqrt(-s))),
            "Coseno solo numéricas": (lambda q: cm.sim_coseno(Xs, Xc, q), lambda s: 100 * (1 + s) / 2),
        }
        for nombre, (f, peso) in medidas.items():
            s, j = top_k(f, len(ids))
            g = knn_graph(ids, peso(np.clip(s, -1e12, None)), j, K)
            r = evaluate_graph(g, "knn", K, y, SEEDS, MIN_SIZE)
            filas.append({"PROYECTO": proy, "MEDIDA": nombre, **{k: r[k] for k in
                          ("aristas", "comunidades", "cobertura", "modularidad", "estabilidad", "ARI", "NMI")}})
            print(filas[-1])
    out = pd.DataFrame(filas)
    out.to_csv(config.OUTPUT_DIR / "fase2" / "sensibilidad_grafo_medida.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
