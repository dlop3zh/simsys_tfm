"""
Recomendador de audiencias y simulación de campañas — Fase 3.

Cuatro formas de construir la audiencia a partir de una lista semilla (los clientes
que respondieron a una campaña piloto):

  - aleatoria   : referencia; clientes al azar entre los elegibles.
  - partida     : réplica del recomendador original. Comunidades del grafo de umbral 84
                  con Louvain; en cada comunidad con suficientes semillas se toma la semilla
                  más central y se eligen sus vecinos más similares (cuota proporcional al
                  número de semillas de la comunidad).
  - vecinos     : lookalike directo. Cada candidato se puntúa con su similitud máxima a
                  alguna semilla (sin comunidades).
  - comunidades : la propuesta. Comunidades del grafo de 15 vecinos con Leiden; se ordenan
                  por la concentración de semillas (suavizada) y, dentro de cada comunidad,
                  por el peso de las aristas que unen al candidato con semillas.

La respuesta a la campaña se simula SOLO a partir del perfil latente de cada cliente
(tabla CAMPANAS, fijada antes de ejecutar), sin usar ninguna variable ni ninguna
similitud. Así el recomendador no puede acertar por construcción.
"""
from typing import Dict, Optional

import igraph as ig
import numpy as np
import pandas as pd
from scipy.stats import norm

# ----------------------------------------------------------------------------
# Probabilidad de respuesta por perfil y campaña (clientes tratados).
# El grupo de control responde de forma orgánica con un 20 % de esa probabilidad.
# ----------------------------------------------------------------------------
CAMPANAS: Dict[str, Dict[str, float]] = {
    "Reactivación con bono": {
        "Cliente dormido": 0.12, "Nuevo registro": 0.04, "Apostador deportivo casual": 0.03,
        "Jugador de slots": 0.02, "Multiproducto": 0.02, "Apostador deportivo intensivo": 0.01,
        "Casino live alto valor": 0.01, "Pokerista": 0.01},
    "Torneo de casino": {
        "Casino live alto valor": 0.10, "Jugador de slots": 0.08, "Pokerista": 0.06,
        "Multiproducto": 0.05, "Apostador deportivo intensivo": 0.015, "Apostador deportivo casual": 0.01,
        "Nuevo registro": 0.01, "Cliente dormido": 0.005},
    "Combinada de fútbol": {
        "Apostador deportivo intensivo": 0.10, "Multiproducto": 0.07, "Apostador deportivo casual": 0.06,
        "Nuevo registro": 0.05, "Pokerista": 0.015, "Jugador de slots": 0.01,
        "Casino live alto valor": 0.01, "Cliente dormido": 0.01},
}
FACTOR_ORGANICO = 0.2
METODOS = ("aleatoria", "partida", "vecinos", "comunidades")


# ============================================================================
# SIMILITUD DE UN CONJUNTO DE CLIENTES CONTRA TODOS
# ============================================================================
class HybridRows:
    """Calcula filas de la similitud híbrida (misma fórmula que AxisSimilarity) bajo demanda."""

    def __init__(self, processed: pd.DataFrame, variable_types: Dict[str, str]):
        num = [c for c in processed.columns if variable_types.get(c) == "numeric"]
        cat = [c for c in processed.columns if variable_types.get(c) in ("categorical", "boolean")]
        self.Xn = processed[num].to_numpy(np.float32)
        self.Xc = np.column_stack([pd.factorize(processed[c].astype(str))[0] for c in cat]).astype(np.int32)
        self.alpha = len(num) / (len(num) + len(cat))
        self.norms = np.linalg.norm(self.Xn, axis=1)

    def rows(self, pos: np.ndarray) -> np.ndarray:
        pos = np.asarray(pos)
        den = np.outer(self.norms[pos], self.norms)
        cos = np.divide(self.Xn[pos] @ self.Xn.T, den, out=np.zeros_like(den), where=den != 0)
        gow = np.zeros((len(pos), self.Xn.shape[0]), np.float32)
        for j in range(self.Xc.shape[1]):
            gow += self.Xc[pos, j][:, None] != self.Xc[None, :, j]
        gow /= self.Xc.shape[1]
        return 1 - (self.alpha * (1 - cos) + (1 - self.alpha) * gow)


# ============================================================================
# RECOMENDADORES (devuelven posiciones ordenadas, de más a menos recomendable)
# ============================================================================
def rec_aleatoria(pool: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    return rng.permutation(np.where(pool)[0])[:m]


def rec_partida(seeds: np.ndarray, memb84: np.ndarray, strength84: np.ndarray, hyb: HybridRows,
                pool: np.ndarray, m: int, min_seeds: int = 3) -> np.ndarray:
    """
    memb84: comunidad de cada cliente en el grafo de umbral 84 (−1 si no está en el grafo).
    Devuelve menos de m clientes (o ninguno) si las semillas no caen en comunidades válidas.
    """
    s_in = seeds[memb84[seeds] >= 0]
    comm, counts = np.unique(memb84[s_in], return_counts=True)
    ok = counts >= min_seeds
    comm, counts = comm[ok], counts[ok]
    if len(comm) == 0:
        return np.array([], dtype=int)
    # cuotas proporcionales al número de semillas (resto mayor)
    raw = m * counts / counts.sum()
    quota = np.floor(raw).astype(int)
    quota[np.argsort(-(raw - quota))[: m - quota.sum()]] += 1
    centrales = [s_in[memb84[s_in] == c][np.argmax(strength84[s_in[memb84[s_in] == c]])] for c in comm]
    S = hyb.rows(np.array(centrales))
    elegidos, usados = [], np.zeros(len(pool), bool)
    for fila, q in zip(S, quota):
        orden = np.argsort(-fila, kind="stable")
        orden = orden[pool[orden] & ~usados[orden]][:q]
        usados[orden] = True
        elegidos.append(orden)
    return np.concatenate(elegidos)


def rec_vecinos(seeds: np.ndarray, hyb: HybridRows, pool: np.ndarray, m: int) -> np.ndarray:
    score = hyb.rows(seeds).max(axis=0)
    cand = np.where(pool)[0]
    return cand[np.argsort(-score[cand], kind="stable")][:m]


def rec_comunidades(seeds: np.ndarray, membk: np.ndarray, gk: ig.Graph, pool: np.ndarray, m: int,
                    prior: float = 50.0, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Concentración suavizada de semillas por comunidad:
        r_c = (semillas_c + prior · r) / (n_c + prior),  r = semillas / N
    Se recorren las comunidades de mayor a menor r_c y, dentro de cada una, los clientes con
    más peso de aristas hacia semillas en el grafo de 15 vecinos.
    """
    n = len(membk)
    sizes = np.bincount(membk)
    sc = np.bincount(membk[seeds], minlength=len(sizes))
    r = len(seeds) / n
    rate = (sc + prior * r) / (sizes + prior)
    is_seed = np.zeros(n, bool); is_seed[seeds] = True
    # peso hacia semillas: suma de pesos de las aristas candidato–semilla
    el = np.array(gk.get_edgelist()); w = np.asarray(gk.es["weight"], float)
    local = np.zeros(n)
    np.add.at(local, el[:, 0], w * is_seed[el[:, 1]])
    np.add.at(local, el[:, 1], w * is_seed[el[:, 0]])
    tie = (rng or np.random.default_rng(0)).random(n)
    cand = np.where(pool)[0]
    order = np.lexsort((tie[cand], -local[cand], -rate[membk[cand]]))
    return cand[order][:m]


# ============================================================================
# EVALUACIÓN
# ============================================================================
def two_proportion_test(x1: int, n1: int, x2: int, n2: int) -> float:
    """Contraste unilateral H1: p1 > p2 (aproximación normal con varianza agrupada)."""
    if n1 == 0 or n2 == 0:
        return np.nan
    p = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return np.nan
    return float(1 - norm.cdf((x1 / n1 - x2 / n2) / se))


def response_probabilities(profiles: np.ndarray, campaign: str) -> np.ndarray:
    tabla = CAMPANAS[campaign]
    return np.array([tabla[p] for p in profiles])
