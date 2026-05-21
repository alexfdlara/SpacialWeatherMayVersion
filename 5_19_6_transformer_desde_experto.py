"""
5_19_6_transformer_desde_experto.py — Transformer Dst con Experto Solar v7.

Adapta 5_19_3 para usar el Experto Solar v7 (tendencia Dst) en lugar del v5 (P_dyn).

Cambios principales respecto a 5_19_3:
  - Experto v7 (Modelo4_19_7/experto_mejor.pth): 72 tokens SDO past + trend_embedding.
  - Señal solar: softmax([p_baja, p_estable, p_sube]) 3-dim (vs 2-dim sigmoid en v5).
  - Dataset retorna trend_horizons [H+1, 12] — bloques de tendencia Dst para T..T+H.
  - sec_sdo_wide: [B, 72+H+12, 1280] = [B, 96, 1280] (vs [B, 36, 1280] anterior).
  - Modelo: TransformerExpertoSolarV3 (modelo_transformer_experto_solar_v3.py).

El experto se carga parcheado (clasificador 3-clases + trend_embedding + type_ids 84)
antes de load_state_dict para que las claves coincidan con el checkpoint guardado.
"""

import os
import gc
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

from modelo_transformer_experto_solar_v3 import TransformerExpertoSolarV3


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================
RUTA_EXPERTO         = "Modelo4_19_7/experto_mejor.pth"
CARPETA_SALIDA       = "Modelo5_19_8"
SEMILLA              = 0
UMBRAL_TENDENCIA_NT  = 15.0   # debe coincidir con el umbral usado en 4_19_7


# ==============================================================================
# DATASET
# ==============================================================================
class Dataset4_19(Dataset):
    WIN_OMNI  = 100
    HORIZONTE = 12
    COLS_OMNI = ['Bz_nT', 'Vel_Viento_km_s', 'Densidad_Protones_N_cm3',
                 'Temperatura_K', 'Dst_index',
                 'By_nT', 'Ratio_Alfa_Proton', 'F107_solar']

    # Ventana SDO: 72 tokens past (T-71..T) + H+12 tokens future (T+1..T+H+12)
    # → sec_sdo_wide = sdo_array[t-71 : t+H+13]  longitud = 72+H+12 = 96 para H=12
    SDO_PAST_LEN = 72
    N_TREND_BLOQUES = 12   # 12 bloques de 6h sobre la ventana de 72h

    CLASE_BAJANDO  = 0
    CLASE_ESTABLE  = 1
    CLASE_SUBIENDO = 2

    def __init__(self, df, features_surya):
        self.N = len(df)

        self.dst_all  = df['Dst_index'].values.astype(np.float32)
        n_col  = df['Densidad_Protones_N_cm3'].values.astype(np.float64)
        v_col  = df['Vel_Viento_km_s'].values.astype(np.float64)
        bz_col = df['Bz_nT'].values.astype(np.float64)
        self.pdyn_all = (1.6726e-6 * n_col * v_col**2).astype(np.float32)

        # Features OMNI (15)
        ey   = -bz_col * v_col / 1000.0
        pdyn =  1.6726e-6 * n_col * v_col**2
        ddst = np.concatenate([[0.0], np.diff(self.dst_all)])

        ey_t   = np.sign(ey) * np.log1p(np.abs(ey))
        pdyn_t = np.log1p(pdyn)
        b_total_t = np.log1p(df['B_total_nT'].values.astype(np.float64))
        ae_t      = np.log1p(df['AE_index'].values.astype(np.float64))
        beta_t    = np.log1p(df['Plasma_Beta'].values.astype(np.float64))
        mach_t    = np.log1p(df['Mach_Alfven'].values.astype(np.float64))

        base   = df[self.COLS_OMNI].values.astype(np.float32)
        extras = np.stack([ey_t, pdyn_t, ddst,
                           b_total_t, ae_t, beta_t, mach_t], axis=1).astype(np.float32)
        self._data_omni_raw = np.concatenate([base, extras], axis=1)   # [N, 15]

        self.scaler_omni  = StandardScaler()
        self.data_omni_sc = self.scaler_omni.fit_transform(
            self._data_omni_raw
        ).astype(np.float32)

        # Índices válidos: offset_hist por OMNI (99), offset_fut = H+12
        offset_hist = self.WIN_OMNI - 1           # 99 (cubre también SDO_PAST_LEN=72)
        offset_fut  = self.HORIZONTE + 12         # 24
        self.indices = list(range(offset_hist, self.N - offset_fut))

        # Precomputar array SDO plano [N, 1280]
        print("Precalculando array SDO en RAM...", end=" ", flush=True)
        _t0 = time.time()
        sdo_array = np.zeros((self.N, 1280), dtype=np.float32)
        if isinstance(features_surya, dict):
            años_zarr = df['Año_Zarr'].values
            idxs_zarr = df['Indice_Zarr_AIA'].values
            for row_idx in range(self.N):
                try:
                    key = (int(años_zarr[row_idx]), int(idxs_zarr[row_idx]))
                    t = features_surya.get(key)
                    if t is not None:
                        sdo_array[row_idx] = t.numpy()
                except (ValueError, TypeError):
                    pass
        else:
            n = min(self.N, len(features_surya))
            for row_idx in range(n):
                sdo_array[row_idx] = features_surya[row_idx].numpy()
        self.sdo_array = sdo_array
        print(f"listo en {time.time() - _t0:.1f}s")

        # Precomputar bloques de tendencia Dst [N, 12]
        # Bloque i (de 6h) en posición t: ΔDst = dst_all[t-66+6i] - dst_all[t-71+6i]
        print("Precalculando bloques de tendencia Dst...", end=" ", flush=True)
        _t1 = time.time()
        self.trend_blocks = np.full((self.N, self.N_TREND_BLOQUES),
                                    self.CLASE_ESTABLE, dtype=np.int64)
        t_arr = np.arange(self.SDO_PAST_LEN - 1, self.N)  # [N-71,] posiciones válidas
        for i in range(self.N_TREND_BLOQUES):
            s = t_arr - 71 + 6 * i
            e = s + 5
            valid = (s >= 0) & (e < self.N)
            d = self.dst_all[e[valid]] - self.dst_all[s[valid]]
            self.trend_blocks[t_arr[valid][d < -UMBRAL_TENDENCIA_NT], i] = self.CLASE_BAJANDO
            self.trend_blocks[t_arr[valid][d >  UMBRAL_TENDENCIA_NT], i] = self.CLASE_SUBIENDO
        print(f"listo en {time.time() - _t1:.1f}s")

    def refit_scaler(self, idx_train_samples):
        row_set = set()
        for i in idx_train_samples:
            t = self.indices[i]
            row_set.update(range(t - self.WIN_OMNI + 1, t + 1))
        train_rows = sorted(row_set)
        self.scaler_omni.fit(self._data_omni_raw[train_rows])
        self.data_omni_sc = self.scaler_omni.transform(
            self._data_omni_raw
        ).astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]

        # OMNI: 100 pasos (T-99..T)
        start_omni = t - self.WIN_OMNI + 1
        sec_omni   = torch.from_numpy(self.data_omni_sc[start_omni:t + 1].copy())

        # SDO: 72+H+12 = 96 tokens (T-71..T+H+12)
        sec_sdo_wide = torch.from_numpy(
            self.sdo_array[t - self.SDO_PAST_LEN + 1 : t + self.HORIZONTE + 13].copy()
        )

        # Target Dst
        target_dst = torch.tensor(
            self.dst_all[t + 1 : t + self.HORIZONTE + 1], dtype=torch.float32
        )

        # Etiqueta pdyn (para compatibilidad estructural, no usada por el modelo v3)
        pdyn = self.pdyn_all[t]
        if pdyn > 5.0:
            etiqueta_pdyn = torch.tensor([1.0, 1.0])
        elif pdyn >= 2.0:
            etiqueta_pdyn = torch.tensor([1.0, 0.0])
        else:
            etiqueta_pdyn = torch.tensor([0.0, 0.0])

        # Bloques de tendencia Dst para T, T+1, ..., T+H → [H+1, 12]
        trend_horizons = torch.from_numpy(
            np.stack([self.trend_blocks[t + k] for k in range(self.HORIZONTE + 1)])
        )

        return sec_sdo_wide, sec_omni, target_dst, etiqueta_pdyn, trend_horizons


# ==============================================================================
# EVALUACIÓN
# ==============================================================================
DST_IDX_EN_OMNI = 4
IDX_T6          = 5   # índice 0-based de T+6h en el tensor de salida [H=12]


def evaluar_dst(modelo, dataloader, dispositivo):
    modelo.eval()
    preds, reales = [], []
    _amp_device = dispositivo.type if hasattr(dispositivo, 'type') else str(dispositivo).split(':')[0]
    _use_amp    = (_amp_device == 'cuda')

    with torch.no_grad():
        for sec_sdo_wide, sec_omni, target_dst, _, trend_horizons in dataloader:
            sec_sdo_wide   = torch.nan_to_num(sec_sdo_wide.to(dispositivo),   nan=0.0)
            sec_omni       = torch.nan_to_num(sec_omni.to(dispositivo),       nan=0.0)
            trend_horizons = trend_horizons.to(dispositivo)

            with torch.amp.autocast(_amp_device, enabled=_use_amp):
                pred_dst, _, _ = modelo(sec_sdo_wide, sec_omni, trend_horizons)
            preds.extend(pred_dst[:, IDX_T6].cpu().numpy().tolist())
            reales.extend(target_dst[:, IDX_T6].numpy().tolist())

    reales = np.array(reales, dtype=np.float32)
    preds  = np.array(preds,  dtype=np.float32)
    mask   = np.isfinite(preds)
    if mask.sum() == 0:
        return float('nan'), float('nan')
    return (np.sqrt(mean_squared_error(reales[mask], preds[mask])),
            r2_score(reales[mask], preds[mask]))


# ==============================================================================
# LOSS PONDERADA
# ==============================================================================
def loss_ponderada(pred, target, beta=1.0):
    residuo   = target - pred
    severidad = torch.clamp(-target / 50.0, min=1.0)
    es_severa = target <= -100.0
    asimetria = torch.where(
        es_severa & (residuo < 0),
        torch.full_like(residuo, 4.0),
        torch.where(residuo < 0,
                    torch.full_like(residuo, 2.0),
                    torch.ones_like(residuo))
    )
    abs_res   = residuo.abs()
    loss_elem = torch.where(abs_res < beta,
                            0.5 * residuo.pow(2) / beta,
                            abs_res - 0.5 * beta)
    return (asimetria * severidad * loss_elem).mean()


# ==============================================================================
# CONFORMAL PREDICTION
# ==============================================================================
def calibrar_conformal(modelo, dl_cal, dispositivo, alpha=0.05):
    modelo.eval()
    scores = []
    _amp_device = dispositivo.type if hasattr(dispositivo, 'type') else str(dispositivo).split(':')[0]
    _use_amp    = (_amp_device == 'cuda')
    with torch.no_grad():
        for sec_sdo, sec_omni, target_dst, _, trend_horizons in dl_cal:
            sec_sdo        = torch.nan_to_num(sec_sdo.to(dispositivo),  nan=0.0)
            sec_omni       = torch.nan_to_num(sec_omni.to(dispositivo), nan=0.0)
            trend_horizons = trend_horizons.to(dispositivo)
            with torch.amp.autocast(_amp_device, enabled=_use_amp):
                pred_dst, _, _ = modelo(sec_sdo, sec_omni, trend_horizons)
            preds  = pred_dst[:, IDX_T6].cpu().numpy()
            reales = target_dst[:, IDX_T6].numpy()
            scores.extend(np.abs(reales - preds).tolist())

    scores  = np.array(scores, dtype=np.float32)
    n       = len(scores)
    q_level = min(np.ceil((1 - alpha) * (n + 1)) / n, 1.0)
    q_hat   = float(np.quantile(scores, q_level))
    return q_hat, scores


def evaluar_conformal(modelo, dl_test, scores_cal, dispositivo, alphas=(0.20, 0.10, 0.05, 0.01)):
    modelo.eval()
    preds_all, reales_all = [], []
    _amp_device = dispositivo.type if hasattr(dispositivo, 'type') else str(dispositivo).split(':')[0]
    _use_amp    = (_amp_device == 'cuda')
    with torch.no_grad():
        for sec_sdo, sec_omni, target_dst, _, trend_horizons in dl_test:
            sec_sdo        = torch.nan_to_num(sec_sdo.to(dispositivo),  nan=0.0)
            sec_omni       = torch.nan_to_num(sec_omni.to(dispositivo), nan=0.0)
            trend_horizons = trend_horizons.to(dispositivo)
            with torch.amp.autocast(_amp_device, enabled=_use_amp):
                pred_dst, _, _ = modelo(sec_sdo, sec_omni, trend_horizons)
            preds_all.extend(pred_dst[:, IDX_T6].cpu().numpy().tolist())
            reales_all.extend(target_dst[:, IDX_T6].numpy().tolist())

    preds_all  = np.array(preds_all,  dtype=np.float32)
    reales_all = np.array(reales_all, dtype=np.float32)
    residuos   = np.abs(reales_all - preds_all)
    n_cal      = len(scores_cal)

    print("\n" + "=" * 70)
    print("  CONFORMAL PREDICTION — Intervalos de Predicción Garantizados")
    print("=" * 70)
    print(f"\n  {'Nivel':>7} | {'q̂ (nT)':>9} | {'Ancho (nT)':>11} | {'Cobertura TEST':>14}")
    print("  " + "-" * 50)
    q_hats = {}
    for alpha in alphas:
        q_level = min(np.ceil((1 - alpha) * (n_cal + 1)) / n_cal, 1.0)
        q_i     = float(np.quantile(scores_cal, q_level))
        cob_i   = (residuos <= q_i).mean() * 100
        print(f"  {(1-alpha)*100:>6.0f}% | {q_i:>9.2f} | {2*q_i:>11.2f} | {cob_i:>13.1f}%")
        q_hats[alpha] = q_i

    alpha_ref = 0.05
    q_ref     = q_hats[alpha_ref]
    print(f"\n  Detalle para nivel {(1-alpha_ref)*100:.0f}%  (q̂ = {q_ref:.2f} nT):")
    print(f"  Ancho total del intervalo: {2*q_ref:.2f} nT")
    print(f"  Cobertura global en TEST:  {(residuos <= q_ref).mean()*100:.1f}%")

    print(f"\n  Cobertura por severidad (α=0.05):")
    print(f"  {'Clase':>25} | {'Muestras':>8} | {'Cobertura':>10} | {'RMSE':>8}")
    print("  " + "-" * 60)
    categorias = [
        ("Tranquilo (Dst > -30 nT)",      reales_all > -30),
        ("Tormenta Mod. (-30 a -100 nT)", (reales_all <= -30) & (reales_all > -100)),
        ("Tormenta Sev. (Dst < -100 nT)", reales_all <= -100),
    ]
    for nombre, mask in categorias:
        if mask.sum() == 0:
            continue
        cob_local  = (residuos[mask] <= q_ref).mean() * 100
        rmse_local = np.sqrt(np.mean(residuos[mask] ** 2))
        print(f"  {nombre:>25} | {mask.sum():>8} | {cob_local:>9.1f}% | {rmse_local:>7.2f} nT")

    idx_criticos = np.where(reales_all <= -80)[0]
    if len(idx_criticos) > 0:
        i = idx_criticos[0]
        p, r = preds_all[i], reales_all[i]
        dentro = "DENTRO ✓" if abs(r - p) <= q_ref else "FUERA  ✗"
        print(f"\n  Ejemplo alerta crítica (Dst ≤ -80 nT):")
        print(f"    Dst real             : {r:+.1f} nT")
        print(f"    Predicción puntual   : {p:+.1f} nT")
        print(f"    Intervalo 95%        : [{p-q_ref:+.1f},  {p+q_ref:+.1f}] nT")
        print(f"    ¿Contiene el real?   : {dentro}")

    print("=" * 70)
    return q_hats, preds_all, reales_all


# ==============================================================================
# MÉTRICAS DE USO DEL EXPERTO SOLAR
# ==============================================================================
def evaluar_solar_metrics(modelo, dataloader, dispositivo, n_batches=30):
    modelo.eval()
    enc_stds, gate_ratios = [], []
    _amp_device = dispositivo.type if hasattr(dispositivo, 'type') else str(dispositivo).split(':')[0]
    _use_amp    = (_amp_device == 'cuda')

    with torch.no_grad():
        for i, (sec_sdo, sec_omni, _, _, trend_horizons) in enumerate(dataloader):
            if i >= n_batches:
                break
            sec_sdo        = torch.nan_to_num(sec_sdo.to(dispositivo),  nan=0.0)
            sec_omni       = torch.nan_to_num(sec_omni.to(dispositivo), nan=0.0)
            trend_horizons = trend_horizons.to(dispositivo)
            with torch.amp.autocast(_amp_device, enabled=_use_amp):
                m = modelo.solar_metrics(sec_sdo, sec_omni, trend_horizons)
            enc_stds.append(m['enc_attn_std'])
            gate_ratios.append(m['gate_ratio'])

    return {
        'enc_attn_std': float(np.mean(enc_stds)),
        'gate_ratio':   float(np.mean(gate_ratios)),
    }


# ==============================================================================
# ENTRENAMIENTO PRINCIPAL
# ==============================================================================
def entrenar():
    N_EPOCHS      = 40
    BATCH_SIZE    = 32
    LEARNING_RATE = 5e-5
    PACIENCIA     = 8
    WARMUP_EPOCHS = 3
    SOLAR_METRICS_CADA = 3

    TEST_FRAC = 0.20
    VAL_FRAC  = 0.10
    GAP       = 106
    H_FUTURO  = 12

    # ── DISPOSITIVO ───────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        dispositivo = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
    elif torch.backends.mps.is_available():
        dispositivo = torch.device("mps")
    else:
        dispositivo = torch.device("cpu")
    print(f"Dispositivo: {dispositivo}")

    # ── VERIFICAR CHECKPOINT ──────────────────────────────────────────────────
    ruta_experto = RUTA_EXPERTO
    if not os.path.exists(ruta_experto):
        ruta_experto = os.path.join(os.path.dirname(__file__), RUTA_EXPERTO)
    if not os.path.exists(ruta_experto):
        raise FileNotFoundError(
            f"No se encontró el checkpoint del experto en: {RUTA_EXPERTO}\n"
            f"Edita la variable RUTA_EXPERTO al inicio del script."
        )
    print(f"Checkpoint experto v7: {ruta_experto}")

    # ── CARGA DE DATOS ────────────────────────────────────────────────────────
    csv_path = "Dataset_Masivo_Alineado_Mejorado_2010_2021.csv"
    if not os.path.exists(csv_path):
        csv_path = os.path.join(os.path.dirname(__file__), csv_path)
    df = pd.read_csv(csv_path)
    print(f"Dataset tabular: {len(df)} registros.")

    features_path = "features_surya_precalculadas.pt"
    if not os.path.exists(features_path):
        features_path = os.path.join(os.path.dirname(__file__), features_path)
    if os.path.exists(features_path):
        features_surya = torch.load(features_path, map_location="cpu", weights_only=False)
        print(f"Features Surya: {len(features_surya)} tensores.")
    else:
        print(f"AVISO: {features_path} no encontrado. Usando tensores sintéticos.")
        features_surya = torch.zeros(len(df), 1280)

    # ── DATASET Y SPLITS ──────────────────────────────────────────────────────
    dataset_completo = Dataset4_19(df, features_surya)
    del features_surya
    gc.collect()

    N      = len(dataset_completo)
    n_test = int(N * TEST_FRAC)
    n_val  = int(N * VAL_FRAC)

    dst_all = dataset_completo.dst_all
    rng = np.random.default_rng(42)

    def seleccionar_bloque(rng, valores, N, n_bloque, gap, umbral, n_cand=25):
        starts = rng.integers(gap, N - n_bloque - gap, size=n_cand)
        tasa_global = (valores < umbral).mean() if umbral < 0 else (valores > umbral).mean()
        def tasa(s):
            bloque = valores[s:s + n_bloque]
            return (bloque < umbral).mean() if umbral < 0 else (bloque > umbral).mean()
        return int(min(starts, key=lambda s: abs(tasa(s) - tasa_global)))

    test_start = seleccionar_bloque(rng, dst_all, N, n_test, GAP, umbral=-50)
    idx_test   = list(range(test_start, test_start + n_test))
    set_test   = set(idx_test)

    val_start = test_start - GAP - n_val
    if val_start < 0:
        val_start = test_start + n_test + GAP
    idx_val   = list(range(val_start, val_start + n_val))
    set_val   = set(idx_val)

    idx_train = [i for i in range(N) if i not in set_test and i not in set_val]

    print(f"TRAIN: {len(idx_train)} | VAL: {len(idx_val)} | TEST: {len(idx_test)}")

    # ── REAJUSTAR SCALER SOLO SOBRE TRAIN ─────────────────────────────────────
    dataset_completo.refit_scaler(idx_train)

    # ── DATALOADERS ───────────────────────────────────────────────────────────
    _pin = torch.cuda.is_available()
    dl_train = DataLoader(Subset(dataset_completo, idx_train),
                          batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=_pin)
    dl_val   = DataLoader(Subset(dataset_completo, idx_val),
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=_pin)
    dl_test  = DataLoader(Subset(dataset_completo, idx_test),
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=_pin)
    dl_train_eval = DataLoader(Subset(dataset_completo, idx_train),
                               batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=0, pin_memory=_pin)

    # ── BASELINE PERSISTENCIA ─────────────────────────────────────────────────
    dst_media  = dataset_completo.scaler_omni.mean_[DST_IDX_EN_OMNI]
    dst_escala = dataset_completo.scaler_omni.scale_[DST_IDX_EN_OMNI]

    def baseline_persistencia(dl):
        reales, persist = [], []
        for _, sec_omni, target_dst, _, _ in dl:
            dst_norm = sec_omni[:, -1, DST_IDX_EN_OMNI].numpy()
            persist.extend((dst_norm * dst_escala + dst_media).tolist())
            reales.extend(target_dst[:, IDX_T6].numpy().tolist())
        r = np.array(reales, dtype=np.float32)
        p = np.array(persist, dtype=np.float32)
        return np.sqrt(mean_squared_error(r, p)), r2_score(r, p)

    rmse_base_val, r2_base_val = baseline_persistencia(dl_val)
    rmse_base,     r2_base     = baseline_persistencia(dl_test)
    print(f"Persistencia VAL  -> RMSE: {rmse_base_val:.4f} nT | R2: {r2_base_val:.4f}")
    print(f"Persistencia TEST -> RMSE: {rmse_base:.4f} nT | R2: {r2_base:.4f}\n")

    # ── MODELO ────────────────────────────────────────────────────────────────
    modelo_kwargs = dict(
        dim_img=1280,
        num_omni_features=15,
        d_model_experto=512,
        d_model=256,
        nhead=4,
        num_encoder_layers=2,
        dim_feedforward=512,
        dropout=0.40,
        dropout_experto=0.25,
        H=H_FUTURO,
        dst_media=float(dst_media),
        dst_escala=float(dst_escala),
    )

    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    tiempo_inicio = time.time()

    torch.manual_seed(SEMILLA)
    np.random.seed(SEMILLA)

    modelo = TransformerExpertoSolarV3(**modelo_kwargs).to(dispositivo)

    # ── CARGAR EXPERTO v7 ─────────────────────────────────────────────────────
    # El modelo ya está parcheado en __init__ (clasificador 3-clases, trend_embedding,
    # type_ids 84). Cargamos state_dict directamente.
    ckpt = torch.load(ruta_experto, map_location=dispositivo, weights_only=False)
    state_dict_exp = (ckpt['modelo_state_dict']
                      if isinstance(ckpt, dict) and 'modelo_state_dict' in ckpt
                      else ckpt)
    modelo.experto_solar.load_state_dict(state_dict_exp)
    for p in modelo.experto_solar.parameters():
        p.requires_grad = False
    modelo.experto_solar.eval()
    print("Experto solar v7 cargado y congelado.\n")

    # ── VERIFICACIÓN RÁPIDA del forward ──────────────────────────────────────
    modelo.eval()
    with torch.no_grad():
        sdo_dummy    = torch.zeros(2, 72 + H_FUTURO + 12, 1280, device=dispositivo)
        omni_dummy   = torch.zeros(2, 100, 15, device=dispositivo)
        trend_dummy  = torch.zeros(2, H_FUTURO + 1, 12, dtype=torch.long, device=dispositivo)
        pred_dummy, logits_dummy, logit_cls_dummy = modelo(sdo_dummy, omni_dummy, trend_dummy)
        print(f"[DIAG] forward OK -> pred_dst {tuple(pred_dummy.shape)} (esperado [2,{H_FUTURO}])")
    modelo.train()

    scaler_amp   = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
    LAMBDA_CLS   = 0.3
    criterio_cls = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([20.0], device=dispositivo)
    )

    params_entrenables = [p for p in modelo.parameters() if p.requires_grad]
    print(f"  Parámetros entrenables: {sum(p.numel() for p in params_entrenables):,}")

    optimizador      = optim.AdamW(params_entrenables, lr=LEARNING_RATE, weight_decay=2e-2)
    scheduler_warmup = optim.lr_scheduler.LinearLR(
        optimizador, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS
    )
    scheduler_cos    = optim.lr_scheduler.CosineAnnealingLR(
        optimizador, T_max=max(N_EPOCHS - WARMUP_EPOCHS, 1), eta_min=1e-6
    )
    scheduler        = optim.lr_scheduler.SequentialLR(
        optimizador, schedulers=[scheduler_warmup, scheduler_cos], milestones=[WARMUP_EPOCHS]
    )

    mejor_r2_val      = -float('inf')
    epocas_sin_mejora = 0
    ruta_mejor = os.path.join(CARPETA_SALIDA, f"modelo_5_19_6_seed{SEMILLA}_mejor_val.pth")

    cab = (f"{'EPOCA':>6} | {'LOSS':>8} | {'RMSE_tr':>8} | {'R²_tr':>7} | "
           f"{'RMSE_val':>9} | {'R²_val':>7} | {'LR':>10} | "
           f"{'enc_std':>8} {'gate':>6}")
    print(cab)
    print("-" * len(cab))

    for epoch in range(N_EPOCHS):
        modelo.train()
        modelo.experto_solar.eval()
        loss_acc = 0.0

        for sec_sdo_wide, sec_omni, target_dst, _, trend_horizons in dl_train:
            sec_sdo_wide   = torch.nan_to_num(sec_sdo_wide.to(dispositivo, non_blocking=True), nan=0.0)
            sec_omni       = torch.nan_to_num(sec_omni.to(dispositivo,     non_blocking=True), nan=0.0)
            target         = target_dst.to(dispositivo, non_blocking=True)
            trend_horizons = trend_horizons.to(dispositivo, non_blocking=True)

            sec_omni = sec_omni + torch.randn_like(sec_omni) * 0.02

            optimizador.zero_grad()
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                pred_dst, _, logit_tormenta = modelo(sec_sdo_wide, sec_omni, trend_horizons)

                loss_reg = loss_ponderada(pred_dst, target)
                y_cls_all = (target <= -50.0).float()
                loss_cls  = criterio_cls(logit_tormenta, y_cls_all)
                loss = loss_reg + LAMBDA_CLS * loss_cls

            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizador)
            nn.utils.clip_grad_norm_(params_entrenables, 1.0)
            scaler_amp.step(optimizador)
            scaler_amp.update()
            loss_acc += loss.item()

        scheduler.step()
        loss_media = loss_acc / len(dl_train)
        lr_actual  = optimizador.param_groups[0]['lr']

        rmse_tr, r2_tr = evaluar_dst(modelo, dl_train_eval, dispositivo)
        rmse_v,  r2_v  = evaluar_dst(modelo, dl_val, dispositivo)

        solar_epoch = ((epoch + 1) % SOLAR_METRICS_CADA == 0) or (epoch == 0)
        if solar_epoch:
            m_solar = evaluar_solar_metrics(modelo, dl_val, dispositivo)
            solar_str = f"enc_std={m_solar['enc_attn_std']:.4f} gate={m_solar['gate_ratio']:.4f}"
        else:
            solar_str = ""

        print(f"{epoch+1:>6} | {loss_media:>8.4f} | {rmse_tr:>6.2f} nT | {r2_tr:>7.4f} | "
              f"{rmse_v:>7.2f} nT | {r2_v:>7.4f} | {lr_actual:>10.2e} | {solar_str}")

        if r2_v > mejor_r2_val:
            mejor_r2_val = r2_v
            torch.save(modelo.state_dict(), ruta_mejor)
            print(f"         >> Mejor R² VAL: {mejor_r2_val:.4f}  — guardado")
            epocas_sin_mejora = 0
        else:
            epocas_sin_mejora += 1
            if epocas_sin_mejora >= PACIENCIA:
                print(f"\n  Early stopping: {PACIENCIA} épocas sin mejora en R²_val.")
                break

    # ── EVALUACIÓN FINAL ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EVALUACIÓN FINAL EN TEST")
    print(f"Persistencia TEST: RMSE {rmse_base:.4f} nT | R² {r2_base:.4f}")
    print("-" * 70)

    modelo.load_state_dict(torch.load(ruta_mejor, map_location=dispositivo, weights_only=True))
    modelo.eval()
    rmse_test, r2_test = evaluar_dst(modelo, dl_test, dispositivo)
    mejora = 100 * (rmse_base - rmse_test) / rmse_base
    print(f"RMSE {rmse_test:.4f} nT | R² {r2_test:.4f} | {mejora:+.1f}% vs persistencia")

    # ── DESGLOSE POR SEVERIDAD ────────────────────────────────────────────────
    print("\n--- DESGLOSE DE ERROR POR SEVERIDAD (T+6h) ---")
    _amp_device = dispositivo.type if hasattr(dispositivo, 'type') else str(dispositivo).split(':')[0]
    _use_amp    = (_amp_device == 'cuda')
    preds_all, reales_all, logits_cls_all = [], [], []
    with torch.no_grad():
        for sec_sdo, sec_omni, target, _, trend_horizons in dl_test:
            sec_sdo        = torch.nan_to_num(sec_sdo.to(dispositivo),  nan=0.0)
            sec_omni       = torch.nan_to_num(sec_omni.to(dispositivo), nan=0.0)
            trend_horizons = trend_horizons.to(dispositivo)
            with torch.amp.autocast(_amp_device, enabled=_use_amp):
                pred, _, logit_cls = modelo(sec_sdo, sec_omni, trend_horizons)
            preds_all.extend(pred[:, IDX_T6].cpu().numpy().tolist())
            reales_all.extend(target[:, IDX_T6].numpy().tolist())
            logits_cls_all.extend(logit_cls[:, IDX_T6].cpu().numpy().tolist())

    reales_all = np.array(reales_all)
    preds_all  = np.array(preds_all)

    mask_calma    = reales_all > -30
    mask_moderada = (reales_all <= -30) & (reales_all > -100)
    mask_severa   = reales_all <= -100

    def calc_rmse_mask(mask):
        if mask.sum() == 0:
            return float('nan')
        return np.sqrt(mean_squared_error(reales_all[mask], preds_all[mask]))

    print(f"1. Días Tranquilos (Dst > -30 nT)  | Casos: {mask_calma.sum():>4} | RMSE: {calc_rmse_mask(mask_calma):.2f} nT")
    print(f"2. Tormentas Mod.  (-30 a -100 nT) | Casos: {mask_moderada.sum():>4} | RMSE: {calc_rmse_mask(mask_moderada):.2f} nT")
    print(f"3. Tormentas Sev.  (Dst < -100 nT) | Casos: {mask_severa.sum():>4} | RMSE: {calc_rmse_mask(mask_severa):.2f} nT")
    print("----------------------------------------------")

    # ── MÉTRICAS OPERATIVAS ───────────────────────────────────────────────────
    from sklearn.metrics import confusion_matrix, classification_report

    UMBRAL_TORMENTA = -50.0
    y_true_bin = (reales_all <= UMBRAL_TORMENTA).astype(int)
    y_pred_bin = (preds_all  <= UMBRAL_TORMENTA).astype(int)

    print("\n--- MÉTRICAS OPERATIVAS DE ALERTA (Umbral: Dst <= -50 nT) ---")
    if y_true_bin.sum() == 0:
        print("No hubo tormentas reales en este bloque de test.")
    else:
        tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin).ravel()
        pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        far = fp / (fp + tp) if (fp + tp) > 0 else 0.0
        print(f"Tormentas Reales: {tp + fn} | Tormentas Predichas: {tp + fp}")
        print(f"  - Aciertos Críticos (TP)   : {tp}")
        print(f"  - Tormentas Perdidas (FN)  : {fn}")
        print(f"  - Falsas Alarmas (FP)      : {fp}")
        print(f"  - Calma Acertada (TN)      : {tn}")
        print("-" * 46)
        print(f"POD (Recall) : {pod*100:.1f}%")
        print(f"FAR (Falsas) : {far*100:.1f}%")
        print("\nReporte estándar (F1-Score):")
        print(classification_report(y_true_bin, y_pred_bin,
                                    target_names=["Calma", "Tormenta"], zero_division=0))

    # ── HEAD AUXILIAR ─────────────────────────────────────────────────────────
    print("\n--- CLASIFICADOR AUXILIAR (head independiente) ---")
    probs_cls  = torch.sigmoid(torch.tensor(logits_cls_all)).numpy()
    y_true_bin = (reales_all <= -50.0).astype(int)
    umbrales   = np.arange(0.05, 0.96, 0.05)
    mejor_f1, mejor_umb = 0.0, 0.5
    for u in umbrales:
        y_pred_u = (probs_cls >= u).astype(int)
        if y_pred_u.sum() == 0:
            continue
        tp_u = ((y_pred_u == 1) & (y_true_bin == 1)).sum()
        fp_u = ((y_pred_u == 1) & (y_true_bin == 0)).sum()
        fn_u = ((y_pred_u == 0) & (y_true_bin == 1)).sum()
        f1_u = tp_u / (tp_u + 0.5 * (fp_u + fn_u) + 1e-9)
        if f1_u > mejor_f1:
            mejor_f1, mejor_umb = f1_u, u
    y_pred_cls = (probs_cls >= mejor_umb).astype(int)
    if y_true_bin.sum() > 0:
        tn_c, fp_c, fn_c, tp_c = confusion_matrix(y_true_bin, y_pred_cls).ravel()
        pod_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 0.0
        far_c = fp_c / (fp_c + tp_c) if (fp_c + tp_c) > 0 else 0.0
        print(f"  Umbral óptimo (F1-max): {mejor_umb:.2f}  |  F1: {mejor_f1:.3f}")
        print(f"  POD: {pod_c*100:.1f}%  |  FAR: {far_c*100:.1f}%  |  TP={tp_c}  FP={fp_c}  FN={fn_c}")
    print("----------------------------------------------")

    # ── CONFORMAL PREDICTION ──────────────────────────────────────────────────
    print("\nCalibrando Conformal Prediction sobre validación...")
    q_hat_95, scores_cal = calibrar_conformal(modelo, dl_val, dispositivo, alpha=0.05)
    print(f"  q̂ calibrado (95%): {q_hat_95:.2f} nT")
    evaluar_conformal(modelo, dl_test, scores_cal, dispositivo,
                      alphas=(0.20, 0.10, 0.05, 0.01))

    print(f"\nTiempo total: {(time.time()-tiempo_inicio)/3600:.2f} horas")
    print("=" * 70)


if __name__ == "__main__":
    entrenar()
