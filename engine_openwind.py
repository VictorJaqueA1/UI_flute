# engine_openwind.py  — Backend FastAPI + SQLite + OpenWind (esquema en español)
# ======================================================================
# Requisitos (Windows/macOS/Linux, dentro de tu venv):
#   pip install fastapi "uvicorn[standard]" pydantic numpy
#   # además debes tener instalado openwind (tu build local)
# Ejecuta:
#   uvicorn engine_openwind:app --reload --host 0.0.0.0 --port 8000
# ======================================================================

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Literal, Optional, Tuple, Dict, Any
import sqlite3, hashlib, json, math
import numpy as np

# --- OpenWind ---
from openwind import ImpedanceComputation

# ---------------------- Constantes ----------------------
app = FastAPI(title="Flute Engine")
DB_PATH = "flute_data.db"

L_TOTAL = 570.0
DI = 18.0
TEMPERATURE = 25.0
HUMIDITY = 0.50
CHIMNEY = 3.0

# CORS (para permitir preflight OPTIONS desde la UI)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],   # incluye OPTIONS
    allow_headers=["*"],
)

# ---------------------- DB helpers ----------------------
def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    con = db(); cur = con.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode=WAL;

        -- =================== TABLAS ===================
        CREATE TABLE IF NOT EXISTS instrumentos(
            id INTEGER PRIMARY KEY,
            tipo TEXT CHECK(tipo IN ('base','inv')) NOT NULL,
            param_geometricos TEXT NOT NULL,
            hash TEXT UNIQUE NOT NULL,
            created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP)
        );

        CREATE TABLE IF NOT EXISTS curvas(
            instrumento_id INTEGER PRIMARY KEY
                REFERENCES instrumentos(id) ON DELETE CASCADE,
            inarmonicidad_por_corte TEXT NOT NULL,          -- JSON con 10 floats (precisos)
            inarmonicidad_por_corte_vista TEXT NOT NULL,    -- JSON con 10 floats (redondeados a 4)
            created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP)
        );

        CREATE TABLE IF NOT EXISTS pares_optimos(
            base_id INTEGER PRIMARY KEY
                REFERENCES instrumentos(id) ON DELETE CASCADE,
            inv_id  INTEGER NOT NULL
                REFERENCES instrumentos(id) ON DELETE CASCADE,
            RMSE    REAL NOT NULL,           -- valor preciso
            RMSE_vista REAL NOT NULL,        -- redondeado a 4
            created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP)
        );

        -- =================== ÍNDICES ÚTILES ===================
        CREATE INDEX IF NOT EXISTS idx_instrumentos_tipo ON instrumentos(tipo);
        CREATE INDEX IF NOT EXISTS idx_pares_optimos_inv ON pares_optimos(inv_id);
        """
    )
    con.commit(); con.close()

init_db()

# ---------------------- Utilidades de precisión/vista ----------------------
def round_list(values: List[float], ndigits: int = 4) -> List[float]:
    return [round(float(v), ndigits) for v in values]

def li_grid(n: int = 10) -> List[float]:
    """Reconstruye los 10 cortes entre L y L/2 (equiespaciados)."""
    return list(np.linspace(L_TOTAL, L_TOTAL / 2.0, n))

# ---------------------- Pydantic ----------------------
class Params(BaseModel):
    # Aceptamos ambos nombres para compatibilidad: 'tipo' (ES) o 'kind' (EN)
    tipo: Optional[Literal["base","inv"]] = Field(default=None)
    kind: Optional[Literal["base","inv"]] = Field(default=None)
    L: float = Field(default=L_TOTAL)
    Di: float = Field(default=DI)
    d: float
    x: float
    y: float
    a: float
    Dt: float

class PairResponse(BaseModel):
    Li: List[float]
    delta_base: List[float]
    delta_inv: List[float]

class ParamsReturn(BaseModel):
    id: int
    params: Dict[str, Any]

class BestPairForBase(BaseModel):
    base: ParamsReturn
    inv: Optional[ParamsReturn] = None
    Li: List[float]
    delta_base: List[float]
    delta_inv: List[float]

class BestPairForInv(BaseModel):
    inv: ParamsReturn
    base: Optional[ParamsReturn] = None
    Li: List[float]
    delta_base: List[float]
    delta_inv: List[float]

# ---------------------- Helpers Params ----------------------
def effective_kind(p: Params) -> str:
    """Devuelve 'base'/'inv' priorizando 'tipo' (ES) y luego 'kind' (EN)."""
    k = p.tipo or p.kind
    if k not in ("base", "inv"):
        raise HTTPException(status_code=422, detail="tipo/kind inválido o ausente (use 'base' o 'inv').")
    return k

def params_to_json_es(p: Params) -> Dict[str, Any]:
    """Convierte Params a JSON en español (clave 'tipo' y demás parámetros)."""
    return {
        "tipo": effective_kind(p),
        "L": float(p.L),
        "Di": float(p.Di),
        "d": float(p.d),
        "x": float(p.x),
        "y": float(p.y),
        "a": float(p.a),
        "Dt": float(p.Dt),
    }

# ---------------------- Geometría ----------------------
def D_base_at(x, a, Dt):
    if a >= L_TOTAL: return DI
    if x <= a: return DI
    b = max(L_TOTAL - a, 1e-9)
    slope = (Dt - DI) / b
    return DI + slope * (x - a)

def D_inv_at(x, a, Dt):
    if a <= 0: return DI
    if x <= a:
        slope = (DI - Dt) / max(a, 1e-9)
        return Dt + slope * x
    return DI

def cone_end_diameter_base(a, Dt):
    if a >= L_TOTAL: return DI
    b = L_TOTAL - a
    slope = (Dt - DI) / max(b, 1e-9)
    return DI + slope * (L_TOTAL - a)

def cone_end_diameter_inv(a, Dt):
    if a <= 0: return DI
    slope = (DI - Dt) / max(a, 1e-9)
    return Dt + slope * (a)

# ---------------------- OpenWind compute ----------------------
def compute_curve_openwind(p: Params) -> Tuple[np.ndarray, np.ndarray]:
    knd = effective_kind(p)

    # Validaciones mínimas
    D_at_x = D_base_at(p.x, p.a, p.Dt) if knd == "base" else D_inv_at(p.x, p.a, p.Dt)
    if p.d > D_at_x + 1e-9:
        raise ValueError("d excede D(x) en la posición de embocadura.")

    Df = cone_end_diameter_base(p.a, p.Dt) if knd == "base" else cone_end_diameter_inv(p.a, p.Dt)
    if Df <= 0:
        raise ValueError("Diámetro final del cono no positivo.")

    Li = np.linspace(L_TOTAL, L_TOTAL / 2.0, 10)  # 10 cortes
    deltas: List[float] = []

    c = 331.0 + 0.6 * TEMPERATURE
    f1_max_est = c / (2.0 * ((L_TOTAL / 2.0) / 1000.0))
    f_hi = min(6000.0, max(2200.0, 2.0 * f1_max_est * 1.2))
    freqs_hz = np.arange(20.0, f_hi, 2.0, dtype=float)

    def bore_for(Li_i: float):
        if knd == "base":
            if p.a >= Li_i:
                return [[0.0, Li_i, DI, DI, "linear"]]
            else:
                frac = (Li_i - p.a) / max(L_TOTAL - p.a, 1e-9)
                Dt_here = DI + (p.Dt - DI) * frac
                return [
                    [0.0, p.a, DI, DI, "linear"],
                    [p.a, Li_i, DI, Dt_here, "linear"],
                ]
        else:  # inv
            if p.a <= 0.0:
                return [[0.0, Li_i, DI, DI, "linear"]]
            else:
                if Li_i <= p.a:
                    frac = Li_i / max(p.a, 1e-9)
                    Dt_here = p.Dt + (DI - p.Dt) * frac
                    return [[0.0, Li_i, p.Dt, Dt_here, "linear"]]
                else:
                    return [
                        [0.0, p.a, p.Dt, DI, "linear"],
                        [p.a, Li_i, DI, DI, "linear"],
                    ]

    def find_min_in_window(freqs, Zabs, f_low, f_high):
        mask = (freqs >= f_low) & (freqs <= f_high)
        if not np.any(mask):
            return np.nan
        local = np.argmin(Zabs[mask])
        return float(freqs[mask][local])

    for Li_i in Li:
        bore = bore_for(Li_i)

        holes = [["label", "location", "diameter", "chimney"],
                 ["embouchure", float(p.x), float(p.d), float(p.y)]]
        chart = [["label", "N"]]

        options = {"unit": "mm", "diameter": True, "temperature": TEMPERATURE, "humidity": HUMIDITY}
        result = ImpedanceComputation(freqs_hz, bore, holes, chart, source_location="embouchure", **options)
        result.set_frequencies(freqs_hz)
        result.recompute_impedance_at(freqs_hz)

        freqs = result.frequencies
        Zabs = np.abs(result._ImpedanceComputation__freq_model.impedance)

        f1_hint = (331.0 + 0.6 * TEMPERATURE) / (2.0) / (Li_i / 1000.0)
        f1 = find_min_in_window(freqs, Zabs, 0.65 * f1_hint, 1.35 * f1_hint)
        if not np.isfinite(f1):
            f1 = float(freqs[np.argmin(Zabs)])
        f2 = find_min_in_window(freqs, Zabs, 0.8 * 2.0 * f1, 1.2 * 2.0 * f1)
        if not np.isfinite(f2):
            mask = freqs > 1.2 * f1
            f2 = float(freqs[mask][np.argmin(Zabs[mask])]) if np.any(mask) else 2.0 * f1

        delta = 1200.0 * math.log2(f2 / (2.0 * f1))
        deltas.append(delta)

    return Li, np.array(deltas, dtype=float)

# ---------------------- Utils ----------------------
def hash_params(p: Params) -> str:
    knd = effective_kind(p)
    key = f"{knd}|{p.L:.12f}|{p.Di:.12f}|{p.d:.12f}|{p.x:.12f}|{p.y:.12f}|{p.a:.12f}|{p.Dt:.12f}"
    return hashlib.sha1(key.encode()).hexdigest()

def get_or_create_instrument(p: Params) -> Tuple[int, bool]:
    h = hash_params(p)
    con = db(); cur = con.cursor()
    row = cur.execute("SELECT id FROM instrumentos WHERE hash=?", (h,)).fetchone()
    if row:
        con.close()
        return row["id"], False

    params_es = params_to_json_es(p)
    cur.execute(
        "INSERT INTO instrumentos(tipo, param_geometricos, hash) VALUES(?,?,?)",
        (params_es["tipo"], json.dumps(params_es), h)
    )
    con.commit()
    iid = cur.lastrowid
    con.close()
    return iid, True

def upsert_curve(iid: int, delta: np.ndarray):
    """Guarda curva con precisión completa + versión 'vista' a 4 decimales."""
    delta_list = list(map(float, delta))
    delta_vista = round_list(delta_list, ndigits=4)

    con = db(); cur = con.cursor()
    cur.execute(
        """
        INSERT INTO curvas(instrumento_id, inarmonicidad_por_corte, inarmonicidad_por_corte_vista)
        VALUES(?,?,?)
        ON CONFLICT(instrumento_id) DO UPDATE SET
            inarmonicidad_por_corte=excluded.inarmonicidad_por_corte,
            inarmonicidad_por_corte_vista=excluded.inarmonicidad_por_corte_vista
        """,
        (iid, json.dumps(delta_list), json.dumps(delta_vista))
    )
    con.commit(); con.close()

def get_curve_precise(iid: int) -> Optional[List[float]]:
    con = db(); cur = con.cursor()
    row = cur.execute(
        "SELECT inarmonicidad_por_corte FROM curvas WHERE instrumento_id=?",
        (iid,)
    ).fetchone()
    con.close()
    if not row:
        return None
    return list(map(float, json.loads(row["inarmonicidad_por_corte"])))

def get_params(iid: int) -> Dict[str, Any]:
    con = db(); cur = con.cursor()
    row = cur.execute("SELECT param_geometricos FROM instrumentos WHERE id=?", (iid,)).fetchone()
    con.close()
    if not row:
        raise HTTPException(status_code=404, detail="instrumento-no-encontrado")
    return json.loads(row["param_geometricos"])

# ---------------------- API ----------------------
@app.post("/compute_curve")
def compute_curve_endpoint(p: Params):
    # Asegurar que 'kind' exista para los cálculos, aceptando 'tipo'
    if p.kind is None and p.tipo is not None:
        p.kind = p.tipo  # compat: UI actual envía 'kind'; DB guarda 'tipo'

    iid, is_new = get_or_create_instrument(p)
    if (not is_new) and (get_curve_precise(iid) is not None):
        raise HTTPException(status_code=409, detail="already-computed")

    try:
        Li, delta = compute_curve_openwind(p)
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

    upsert_curve(iid, delta)
    return {"instrument_id": iid, "n": len(Li)}

@app.post("/pair_optimals")
def pair_optimals():
    con = db(); cur = con.cursor()

    bases = cur.execute(
        "SELECT i.id AS id FROM instrumentos i JOIN curvas c ON c.instrumento_id=i.id WHERE i.tipo='base'"
    ).fetchall()
    invers = cur.execute(
        "SELECT i.id AS id FROM instrumentos i JOIN curvas c ON c.instrumento_id=i.id WHERE i.tipo='inv'"
    ).fetchall()
    inv_ids = [r["id"] for r in invers]

    def load_curve(cid):
        row = cur.execute(
            "SELECT inarmonicidad_por_corte FROM curvas WHERE instrumento_id=?",
            (cid,)
        ).fetchone()
        return np.array(json.loads(row["inarmonicidad_por_corte"]), dtype=float)

    cache = {iid: load_curve(iid) for iid in inv_ids}
    updated = 0

    for b in bases:
        b_id = b["id"]
        rowb = cur.execute(
            "SELECT inarmonicidad_por_corte FROM curvas WHERE instrumento_id=?",
            (b_id,)
        ).fetchone()
        if not rowb:
            continue
        delta_b = np.array(json.loads(rowb["inarmonicidad_por_corte"]), dtype=float)

        best_rmse = None
        best_inv = None
        cur_best = cur.execute("SELECT inv_id, RMSE FROM pares_optimos WHERE base_id=?", (b_id,)).fetchone()
        if cur_best:
            best_rmse = float(cur_best["RMSE"])
            best_inv = int(cur_best["inv_id"])

        for i_id in inv_ids:
            delta_i = cache[i_id]
            rmse = float(np.sqrt(np.mean((delta_b - delta_i) ** 2)))
            if (best_rmse is None) or (rmse < best_rmse - 1e-12):
                best_rmse, best_inv = rmse, i_id

        if best_inv is not None:
            cur.execute(
                """
                INSERT INTO pares_optimos(base_id, inv_id, RMSE, RMSE_vista)
                VALUES(?,?,?,?)
                ON CONFLICT(base_id) DO UPDATE SET
                    inv_id=excluded.inv_id,
                    RMSE=excluded.RMSE,
                    RMSE_vista=excluded.RMSE_vista
                """,
                (b_id, best_inv, best_rmse, round(best_rmse, 4)),
            )
            updated += 1

    con.commit(); con.close()
    return {"updated": updated}

# ---------------------- Endpoints para VISUALIZACIÓN ----------------------
@app.get("/list_snapshots")
def list_snapshots():
    """
    Devuelve instrumentos que tienen curva almacenada, agrupados por tipo ('base'/'inv').
    Incluye parámetros geométricos en español (clave 'tipo').
    """
    con = db(); cur = con.cursor()
    rows = cur.execute(
        """
        SELECT i.id, i.tipo, i.param_geometricos
        FROM instrumentos i
        JOIN curvas c ON c.instrumento_id = i.id
        ORDER BY i.id ASC
        """
    ).fetchall()
    con.close()
    out: Dict[str, List[Dict[str, Any]]] = {"base": [], "inv": []}
    for r in rows:
        params = json.loads(r["param_geometricos"])
        out[r["tipo"]].append({"id": r["id"], "params": params})
    return out

@app.get("/curve/{instrument_id}")
def get_curve_endpoint(instrument_id: int):
    """
    Devuelve la curva precisa (delta) y reconstruye Li (no se almacena en BBDD).
    """
    delta = get_curve_precise(instrument_id)
    if delta is None:
        raise HTTPException(status_code=404, detail="curve-not-found")
    return {"Li": li_grid(), "delta": list(map(float, delta))}

@app.get("/best_for_base/{instrument_id}", response_model=PairResponse)
def best_for_base(instrument_id: int):
    con = db(); cur = con.cursor()
    cb = cur.execute(
        "SELECT inarmonicidad_por_corte FROM curvas WHERE instrumento_id=?",
        (instrument_id,)
    ).fetchone()
    if not cb:
        con.close()
        raise HTTPException(status_code=404, detail="curve-base-not-found")
    bm = cur.execute(
        "SELECT inv_id FROM pares_optimos WHERE base_id=?",
        (instrument_id,)
    ).fetchone()
    delta_base = json.loads(cb["inarmonicidad_por_corte"])
    delta_inv: List[float] = []
    if bm:
        ci = cur.execute(
            "SELECT inarmonicidad_por_corte FROM curvas WHERE instrumento_id=?",
            (bm["inv_id"],)
        ).fetchone()
        if ci:
            delta_inv = json.loads(ci["inarmonicidad_por_corte"])
    con.close()
    return PairResponse(Li=li_grid(),
                        delta_base=delta_base,
                        delta_inv=delta_inv)

@app.get("/best_for_inv/{instrument_id}", response_model=PairResponse)
def best_for_inv(instrument_id: int):
    con = db(); cur = con.cursor()
    ci = cur.execute(
        "SELECT inarmonicidad_por_corte FROM curvas WHERE instrumento_id=?",
        (instrument_id,)
    ).fetchone()
    if not ci:
        con.close()
        raise HTTPException(status_code=404, detail="curve-inv-not-found")
    bm = cur.execute(
        "SELECT base_id FROM pares_optimos WHERE inv_id=?",
        (instrument_id,)
    ).fetchone()
    delta_inv = json.loads(ci["inarmonicidad_por_corte"])
    delta_base: List[float] = []
    if bm:
        cb = cur.execute(
            "SELECT inarmonicidad_por_corte FROM curvas WHERE instrumento_id=?",
            (bm["base_id"],)
        ).fetchone()
        if cb:
            delta_base = json.loads(cb["inarmonicidad_por_corte"])
    con.close()
    return PairResponse(Li=li_grid(),
                        delta_base=delta_base,
                        delta_inv=delta_inv)

@app.get("/best_pair_for_base/{instrument_id}", response_model=BestPairForBase)
def best_pair_for_base(instrument_id: int):
    con = db(); cur = con.cursor()
    base_row = cur.execute(
        "SELECT i.param_geometricos, c.inarmonicidad_por_corte "
        "FROM instrumentos i JOIN curvas c ON c.instrumento_id=i.id "
        "WHERE i.id=? AND i.tipo='base'", (instrument_id,)
    ).fetchone()
    if not base_row:
        con.close()
        raise HTTPException(status_code=404, detail="base-not-found")
    bm = cur.execute(
        "SELECT inv_id FROM pares_optimos WHERE base_id=?",
        (instrument_id,)
    ).fetchone()

    inv_block = None
    delta_inv: List[float] = []
    if bm:
        inv_id = int(bm["inv_id"])
        inv_row = cur.execute(
            "SELECT param_geometricos FROM instrumentos WHERE id=? AND tipo='inv'",
            (inv_id,)
        ).fetchone()
        inv_curve = cur.execute(
            "SELECT inarmonicidad_por_corte FROM curvas WHERE instrumento_id=?",
            (inv_id,)
        ).fetchone()
        if inv_row and inv_curve:
            inv_block = {"id": inv_id, "params": json.loads(inv_row["param_geometricos"])}
            delta_inv = json.loads(inv_curve["inarmonicidad_por_corte"])

    out = BestPairForBase(
        base={"id": int(instrument_id), "params": json.loads(base_row["param_geometricos"])},
        inv=inv_block,
        Li=li_grid(),
        delta_base=json.loads(base_row["inarmonicidad_por_corte"]),
        delta_inv=delta_inv,
    )
    con.close()
    return out

@app.get("/best_pair_for_inv/{instrument_id}", response_model=BestPairForInv)
def best_pair_for_inv(instrument_id: int):
    con = db(); cur = con.cursor()
    inv_row = cur.execute(
        "SELECT i.param_geometricos, c.inarmonicidad_por_corte "
        "FROM instrumentos i JOIN curvas c ON c.instrumento_id=i.id "
        "WHERE i.id=? AND i.tipo='inv'", (instrument_id,)
    ).fetchone()
    if not inv_row:
        con.close()
        raise HTTPException(status_code=404, detail="inv-not-found")
    bm = cur.execute(
        "SELECT base_id FROM pares_optimos WHERE inv_id=?",
        (instrument_id,)
    ).fetchone()

    base_block = None
    delta_base: List[float] = []
    if bm:
        base_id = int(bm["base_id"])
        base_row2 = cur.execute(
            "SELECT param_geometricos FROM instrumentos WHERE id=? AND tipo='base'",
            (base_id,)
        ).fetchone()
        base_curve = cur.execute(
            "SELECT inarmonicidad_por_corte FROM curvas WHERE instrumento_id=?",
            (base_id,)
        ).fetchone()
        if base_row2 and base_curve:
            base_block = {"id": base_id, "params": json.loads(base_row2["param_geometricos"])}
            delta_base = json.loads(base_curve["inarmonicidad_por_corte"])

    out = BestPairForInv(
        inv={"id": int(instrument_id), "params": json.loads(inv_row["param_geometricos"])},
        base=base_block,
        Li=li_grid(),
        delta_base=delta_base,
        delta_inv=json.loads(inv_row["inarmonicidad_por_corte"]),
    )
    con.close()
    return out


