from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd, numpy as np
from sklearn.neighbors import NearestNeighbors

app = FastAPI(title="Synthetic Data & Privacy", version="1.0.0")

class TableIn(BaseModel):
    rows: list[dict]
    epsilon: float = 1.0

def sanitize(df: pd.DataFrame) -> pd.DataFrame:
    for c in list(df.columns):
        if any(k in c.lower() for k in ["name","email","phone","ssn","id"]):
            df = df.drop(columns=[c])
    return df

def dp_noise(x: np.ndarray, eps: float):
    scale = 1.0 / max(eps, 1e-6)
    return x + np.random.laplace(0, scale, size=x.shape)

@app.post("/generate")
def generate(t: TableIn):
    df = sanitize(pd.DataFrame(t.rows))
    syn = df.copy()
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            syn[c] = dp_noise(df[c].astype(float).to_numpy(), t.epsilon)
        else:
            vals = df[c].dropna().unique()
            syn[c] = np.random.choice(vals, size=len(df)) if len(vals)>0 else df[c]
    util = {}
    try:
        real = df.select_dtypes('number').fillna(0)
        fake = syn.select_dtypes('number').fillna(0)
        if len(real) and len(fake):
            nbr = NearestNeighbors(n_neighbors=min(3, len(real))).fit(real)
            dists,_ = nbr.kneighbors(fake[:min(len(fake), 50)])
            util["avg_knn_distance"] = float(dists.mean())
    except Exception:
        util["avg_knn_distance"] = None
    return {"synthetic": syn.to_dict(orient="records"), "utility": util}
