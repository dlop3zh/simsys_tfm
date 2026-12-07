"""
SimSys Local — FASE 3: recomendador de audiencias y evaluación con campañas simuladas.

Protocolo (fijado antes de ejecutar, ver config.FASE3):
  1. Clientes elegibles: contactables por email o SMS.
  2. Piloto: 2.000 elegibles al azar reciben la campaña; los que responden son la semilla.
  3. Cada método construye una audiencia de 1.000 clientes entre los elegibles que no
     estaban en el piloto. Dentro de cada audiencia, un 20 % al azar queda como control.
  4. La respuesta se simula SOLO con el perfil latente (simsys.recommender.CAMPANAS):
     tratados responden con probabilidad p(perfil, campaña); control con 0,2 · p.
     Para comparar métodos en igualdad se usan los mismos números aleatorios por cliente.
  5. Contraste de dos proporciones (unilateral) entre los tratados de cada método y los de
     la audiencia aleatoria. Se repite 30 veces con pilotos distintos.

Uso: python main_fase3.py
"""
import time

import numpy as np
import pandas as pd

import config
from simsys import DataPreprocessor, LocalStage
from simsys.graph_manager import build_graph, detect_communities, knn_graph, pairs_to_positions, top_k_neighbors
from simsys.recommender import (CAMPANAS, FACTOR_ORGANICO, METODOS, HybridRows, rec_aleatoria,
                                rec_comunidades, rec_partida, rec_vecinos, response_probabilities,
                                two_proportion_test)


def preparar(p3: dict):
    nombre = p3["proyecto"]
    cfg = config.PROYECTOS[nombre]
    df = pd.read_excel(cfg["fichero"])
    df = df.set_index(cfg["id"]).sort_index()
    ids = df.index.to_numpy()
    perfiles = df[cfg["columna_validacion"]].to_numpy()

    prep = DataPreprocessor("StandardScaler", ["hybrid"], cfg["id"], cfg["excluir"])
    prep.fit_transform(df.reset_index())
    hyb = HybridRows(prep.processed_data.loc[ids], prep.variable_types)

    stage = LocalStage(config.STAGE_DIR)
    t0 = time.time()
    ks, kj = top_k_neighbors(stage, nombre, "hybrid", "General", ids, p3["k"])
    gk = knn_graph(ids, ks, kj, p3["k"])
    membk = detect_communities(gk, "leiden", 0)
    t_knn = time.time() - t0

    t0 = time.time()
    pares = stage.load_latest(nombre, "hybrid", "General", min_similarity=p3["umbral_partida"])
    presentes = np.unique(np.concatenate([pares["ENTITY_A"].to_numpy(), pares["ENTITY_B"].to_numpy()]))
    a, b, s = pairs_to_positions(pares, presentes)
    g84 = build_graph(presentes, a, b, s)
    m84 = detect_communities(g84, "louvain", 0)
    memb84 = np.full(len(ids), -1)
    pos = np.searchsorted(ids, presentes)
    memb84[pos] = m84
    strength84 = np.zeros(len(ids))
    strength84[pos] = g84.strength(weights="weight")
    t_84 = time.time() - t0

    elegibles = ((df["CONTACTABLE_EMAIL"] == 1) | (df["CONTACTABLE_SMS"] == 1)).to_numpy()
    print(f"Clientes: {len(ids):,} | elegibles: {elegibles.sum():,} | comunidades kNN: {membk.max() + 1} "
          f"| comunidades umbral 84: {m84.max() + 1} | en grafo 84: {len(presentes):,}")
    print(f"Grafos preparados: kNN {t_knn:.1f}s, umbral 84 {t_84:.1f}s")
    return dict(ids=ids, perfiles=perfiles, hyb=hyb, gk=gk, membk=membk, memb84=memb84,
                strength84=strength84, elegibles=elegibles)


def audiencia(metodo, seeds, pool, m, ctx, p3, rng):
    if metodo == "aleatoria":
        return rec_aleatoria(pool, m, rng)
    if metodo == "partida":
        return rec_partida(seeds, ctx["memb84"], ctx["strength84"], ctx["hyb"], pool, m, p3["min_semillas_comunidad"])
    if metodo == "vecinos":
        return rec_vecinos(seeds, ctx["hyb"], pool, m)
    return rec_comunidades(seeds, ctx["membk"], ctx["gk"], pool, m, p3["prior"], rng)


def main():
    p3 = config.FASE3
    ctx = preparar(p3)
    n = len(ctx["ids"])
    filas, curva = [], []
    for rep in range(p3["replicas"]):
        for ci, camp in enumerate(CAMPANAS):
            rng = np.random.default_rng(10_000 + 100 * rep + ci)
            p = response_probabilities(ctx["perfiles"], camp)
            objetivo = p >= 0.05
            u = rng.random(n)
            resp_trat, resp_ctrl = u < p, u < FACTOR_ORGANICO * p
            piloto = rng.choice(np.where(ctx["elegibles"])[0], p3["tam_piloto"], replace=False)
            seeds = piloto[resp_trat[piloto]]
            pool = ctx["elegibles"].copy(); pool[piloto] = False

            res = {}
            for met in METODOS:
                t0 = time.time()
                aud = audiencia(met, seeds, pool, p3["tam_audiencia"], ctx, p3, rng)
                dt = time.time() - t0
                perm = rng.permutation(aud)
                n_ctrl = int(round(len(perm) * p3["pct_control"]))
                ctrl, trat = perm[:n_ctrl], perm[n_ctrl:]
                res[met] = dict(replica=rep, campana=camp, metodo=met, semillas=len(seeds), audiencia=len(aud),
                                n_trat=len(trat), resp_trat=int(resp_trat[trat].sum()),
                                n_ctrl=len(ctrl), resp_ctrl=int(resp_ctrl[ctrl].sum()),
                                tasa_esperada=float(p[aud].mean()) if len(aud) else np.nan,
                                pct_perfil_objetivo=float(objetivo[aud].mean()) if len(aud) else np.nan,
                                segundos=dt)
            base = res["aleatoria"]
            for met, r in res.items():
                r["tasa_trat"] = r["resp_trat"] / r["n_trat"] if r["n_trat"] else np.nan
                r["tasa_ctrl"] = r["resp_ctrl"] / r["n_ctrl"] if r["n_ctrl"] else np.nan
                r["p_valor_vs_aleatoria"] = (np.nan if met == "aleatoria" else
                                             two_proportion_test(r["resp_trat"], r["n_trat"], base["resp_trat"], base["n_trat"]))
                filas.append(r)

            if rep < 10:   # curva de tasa esperada según el tamaño de la audiencia
                for tam in p3["tamanos_curva"]:
                    for met in METODOS:
                        aud = audiencia(met, seeds, pool, tam, ctx, p3, np.random.default_rng(rep))
                        curva.append(dict(replica=rep, campana=camp, metodo=met, tam=tam, obtenidos=len(aud),
                                          tasa_esperada=float(p[aud].mean()) if len(aud) else np.nan))
        print(f"  réplica {rep + 1}/{p3['replicas']} completada")

    det = pd.DataFrame(filas)
    det["uplift"] = det["tasa_trat"] - det["tasa_ctrl"]
    q = lambda x: np.nanpercentile(x, 2.5)
    Q = lambda x: np.nanpercentile(x, 97.5)
    res = (det.groupby(["campana", "metodo"], sort=False)
           .agg(semillas_media=("semillas", "mean"), audiencia_media=("audiencia", "mean"),
                audiencias_incompletas=("audiencia", lambda x: int((x < p3["tam_audiencia"]).sum())),
                tasa_trat=("tasa_trat", "mean"), tasa_trat_p2_5=("tasa_trat", q), tasa_trat_p97_5=("tasa_trat", Q),
                tasa_ctrl=("tasa_ctrl", "mean"), uplift=("uplift", "mean"),
                tasa_esperada=("tasa_esperada", "mean"), pct_perfil_objetivo=("pct_perfil_objetivo", "mean"),
                p_valor_mediana=("p_valor_vs_aleatoria", "median"),
                pct_replicas_significativas=("p_valor_vs_aleatoria", lambda x: float((x < 0.05).mean()) if x.notna().any() else np.nan),
                segundos=("segundos", "mean"))
           .reset_index())
    base = res[res.metodo == "aleatoria"].set_index("campana")["tasa_trat"]
    res["mejora_vs_aleatoria"] = res["tasa_trat"] / res["campana"].map(base)
    # contraste con todas las réplicas juntas
    pooled = []
    for (camp, met), d in det.groupby(["campana", "metodo"], sort=False):
        b = det[(det.campana == camp) & (det.metodo == "aleatoria")]
        pooled.append(two_proportion_test(d.resp_trat.sum(), d.n_trat.sum(), b.resp_trat.sum(), b.n_trat.sum())
                      if met != "aleatoria" else np.nan)
    res["p_valor_agregado"] = pooled
    cur = pd.DataFrame(curva).groupby(["campana", "metodo", "tam"], sort=False)["tasa_esperada"].mean().reset_index()

    out = config.OUTPUT_DIR / "fase3"
    out.mkdir(parents=True, exist_ok=True)
    det.to_csv(out / "replicas.csv", index=False)
    res.to_csv(out / "resumen.csv", index=False)
    cur.to_csv(out / "curva_tamano.csv", index=False)
    perfiles = pd.DataFrame(CAMPANAS).rename_axis("PERFIL").reset_index()
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(config.REPORTS_DIR / "fase3_clientes.xlsx") as w:
        res.to_excel(w, "Resumen", index=False)
        cur.to_excel(w, "Curva_tamano", index=False)
        perfiles.to_excel(w, "Prob_respuesta", index=False)
        det.to_excel(w, "Replicas", index=False)
    pd.set_option("display.width", 250)
    print(res[["campana", "metodo", "semillas_media", "audiencia_media", "tasa_trat", "tasa_trat_p2_5", "tasa_trat_p97_5",
               "tasa_ctrl", "mejora_vs_aleatoria", "pct_perfil_objetivo", "pct_replicas_significativas",
               "p_valor_agregado", "segundos"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
