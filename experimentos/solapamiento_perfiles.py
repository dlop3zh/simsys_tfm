"""
Experimento (revisión de la Entrega 2): ¿cuánto se parecen los perfiles simulados?

1. Descripción de cada perfil con los datos generados (medianas y categorías más frecuentes).
2. Matriz de confusión de vecinos: para 2.000 entidades al azar, de qué perfil son sus 10
   vecinos más similares con la similitud híbrida estandarizada (filas suman 100).
3. Techo supervisado: exactitud de un bosque aleatorio que predice el perfil a partir de las
   variables (validación cruzada de 5 particiones). Indica cuánto se solapan los perfiles en
   el espacio de variables, sin depender de ninguna medida de similitud. Se repite en los
   datos de clientes regenerados con λ = 0,5 y 0,75.

El perfil se usa aquí solo para describir los datos y evaluar, nunca para ajustar el sistema.
Uso: python experimentos/solapamiento_perfiles.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comparar_medidas as cm  # noqa: E402
import config  # noqa: E402
from simsys import DataPreprocessor  # noqa: E402
from simsys.recommender import HybridRows  # noqa: E402

OUT = config.OUTPUT_DIR / "fase2"
DESCRIPCION = {
    "CLIENTES": ["EDAD", "NUM_ACCESOS_30D", "TOTAL_DEPOSITADO_30D", "DIAS_DESDE_ULTIMO_ACCESO",
                 "DIAS_DESDE_REGISTRO", "PCT_APUESTAS_LIVE", "PRODUCTO_FAVORITO"],
    "LOCALES": ["TIPO_LOCAL", "TIPO_ZONA", "SUPERFICIE_M2", "NUM_MAQUINAS_B", "RECAUDACION_POR_MAQUINA",
                "VISITAS_MES", "HORAS_APERTURA_SEMANA"],
}


def describir(df, seg, cols):
    filas = []
    for p, d in df.groupby(seg):
        f = {"PERFIL": p, "N": len(d), "PCT": round(100 * len(d) / len(df), 1)}
        for c in cols:
            if pd.api.types.is_numeric_dtype(d[c]):
                f[c] = round(float(d[c].median()), 2)
            else:
                vc = d[c].value_counts(normalize=True)
                f[c] = f"{vc.index[0]} ({vc.iloc[0]:.0%})"
        filas.append(f)
    return pd.DataFrame(filas).sort_values("N", ascending=False)


def confusion_vecinos(df, cfg, n_q=2000, k=10, seed=0):
    prep = DataPreprocessor("StandardScaler", ["hybrid"], cfg["id"], cfg["excluir"])
    prep.fit_transform(df)
    X = prep.processed_data
    y = df.set_index(cfg["id"]).loc[X.index, cfg["columna_validacion"]].to_numpy()
    hyb = HybridRows(X, prep.variable_types)
    q = np.random.default_rng(seed).choice(len(X), n_q, replace=False)
    filas = []
    for i in range(0, n_q, 250):
        qq = q[i:i + 250]
        S = hyb.rows(qq)
        S[np.arange(len(qq)), qq] = -np.inf
        top = np.argpartition(-S, k, axis=1)[:, :k]
        for a, fila in zip(qq, top):
            for b in fila:
                filas.append((y[a], y[b]))
    t = pd.crosstab(pd.Series([f[0] for f in filas], name="PERFIL"),
                    pd.Series([f[1] for f in filas], name="VECINO"), normalize="index") * 100
    return t.round(1)


def techo_supervisado(df, cfg, seed=0):
    prep = DataPreprocessor(None, ["hybrid"], cfg["id"], cfg["excluir"])
    prep.fit_transform(df)
    X = prep.processed_data
    num = prep.columns_of_type("numeric")
    cat = prep.columns_of_type("categorical", "boolean")
    Z = pd.concat([X[num], pd.get_dummies(X[cat].astype(str))], axis=1).to_numpy(float)
    y = df.set_index(cfg["id"]).loc[X.index, cfg["columna_validacion"]].to_numpy()
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    pred = cross_val_predict(rf, Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    por_perfil = pd.Series(pred == y).groupby(y).mean().round(3)
    return float((pred == y).mean()), por_perfil


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    techo = []
    with pd.ExcelWriter(OUT / "solapamiento_perfiles.xlsx") as w:
        for proy in ("CLIENTES", "LOCALES"):
            cfg = config.PROYECTOS[proy]
            df = pd.read_excel(cfg["fichero"])
            d = describir(df, cfg["columna_validacion"], DESCRIPCION[proy])
            d.to_excel(w, f"Perfiles_{proy}", index=False)
            print(d.to_string(index=False))
            cv = confusion_vecinos(df, cfg)
            cv.to_excel(w, f"Confusion_{proy}")
            print(cv.to_string())
            acc, pp = techo_supervisado(df, cfg)
            techo.append({"DATOS": proy, "LAMBDA": 0.0, "EXACTITUD": round(acc, 4)})
            pp.rename("RECALL").to_frame().to_excel(w, f"Techo_{proy}")
            print(proy, "exactitud RF", acc)
        cfg = config.PROYECTOS["CLIENTES"]
        for lam in (0.5, 0.75):
            df = cm.clientes_con_dificultad(lam)
            acc, _ = techo_supervisado(df, cfg)
            techo.append({"DATOS": "CLIENTES", "LAMBDA": lam, "EXACTITUD": round(acc, 4)})
            print("lambda", lam, "exactitud RF", acc)
        pd.DataFrame(techo).to_excel(w, "Techo_supervisado", index=False)


if __name__ == "__main__":
    main()
