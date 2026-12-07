"""
Experimento (revisión de la Entrega 2): sensibilidad de la estabilidad al número de semillas.

El criterio de la fase 2 mide la estabilidad con 5 semillas. Aquí se repite con 20 semillas
(190 comparaciones ARI por configuración) y se calcula también la estabilidad de cada bloque
de 5 semillas consecutivas, para ver cuánto varía el valor y si cambia la configuración elegida.

Uso: python experimentos/estabilidad_semillas.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from simsys import LocalStage  # noqa: E402
from simsys.communities import partition_summary  # noqa: E402
from simsys.graph_manager import detect_communities, knn_graph, threshold_graph, top_k_neighbors  # noqa: E402

SEMILLAS = list(range(20))


def estab(parts):
    return float(np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(parts, 2)]))


def main():
    p2 = config.FASE2
    st = LocalStage(config.STAGE_DIR)
    filas = []
    for proy in ("CLIENTES", "LOCALES"):
        c = config.PROYECTOS[proy]
        ids = np.sort(pd.read_excel(c["fichero"])[c["id"]].to_numpy())
        pares = st.load_latest(proy, "hybrid", "General", min_similarity=70)
        ks, kj = top_k_neighbors(st, proy, "hybrid", "General", ids, max(p2["ks"]))
        grafos = [("umbral", u, threshold_graph(pares, ids, u)) for u in (70, 72, 74, 76, 78)]
        grafos += [("knn", k, knn_graph(ids, ks, kj, k)) for k in p2["ks"]]
        for tipo, par, g in grafos:
            parts = [detect_communities(g, "leiden", s) for s in SEMILLAS]
            bloques = [estab(parts[i:i + 5]) for i in range(0, 20, 5)]
            s = partition_summary(g, parts[0], p2["tam_min_comunidad"])
            filas.append({"PROYECTO": proy, "GRAFO": tipo, "PARAMETRO": par, "COBERTURA": s["cobertura"],
                          "MODULARIDAD": s["modularidad"], "ESTAB_20": round(estab(parts), 4),
                          "ESTAB_5_MIN": round(min(bloques), 4), "ESTAB_5_MAX": round(max(bloques), 4),
                          "ESTAB_5_SEMILLAS_0_4": round(bloques[0], 4)})
            print(filas[-1])
    out = pd.DataFrame(filas)
    out.to_csv(config.OUTPUT_DIR / "fase2" / "estabilidad_semillas.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
