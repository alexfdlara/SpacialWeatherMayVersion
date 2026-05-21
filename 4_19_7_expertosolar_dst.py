"""
4_19_7_expertosolar_dst.py — Experto Solar Conformer (v7): etiqueta tendencia Dst.

Cambios respecto a 4_19_5 (v5):
  - Etiqueta: tendencia del Dst a horizonte T+9 en lugar de max P_dyn.
    ΔDst = Dst[T+9] − Dst[T]  (cambio neto en 9 horas)
    Bajando : ΔDst < −UMBRAL_TENDENCIA_NT  (onset de tormenta)
    Estable : |ΔDst| ≤ UMBRAL_TENDENCIA_NT
    Subiendo: ΔDst > +UMBRAL_TENDENCIA_NT  (recuperación post-tormenta)
  - Clasificación 3 clases mutuamente excluyentes (CrossEntropyLoss).
  - Misma arquitectura RamaSDOConformer v5 (d_model=512, 2 bloques Conformer).
  - Clasificador reemplazado por Linear(d_model→3) tras instanciar el modelo.

Rationale:
  El experto v5 aprendía P_dyn, que ya está en OMNI. La tendencia del Dst
  captura si las imágenes SDO en [T−12h, T+12h] preceden un descenso del
  índice geomagnético en las próximas horas: señal directamente útil para
  el programa 5 y no redundante con las features OMNI del instante T.

Salida:
  Modelo4_19_7/experto_mejor.pth   checkpoint completo (modelo + métricas)
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

from modelo_surya_mixto_v5 import RamaSDOConformer


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================
CARPETA_SALIDA      = "Modelo4_19_7"
UMBRAL_TENDENCIA_NT = 15.0   # |ΔDst| umbral para clasificar tendencia (nT)
HORIZONTE           = 9      # horizonte de comparación: ΔDst = Dst[T+9] − Dst[T]

CLASE_BAJANDO  = 0   # ΔDst < −UMBRAL  (onset de tormenta)
CLASE_ESTABLE  = 1   # |ΔDst| ≤ UMBRAL
CLASE_SUBIENDO = 2   # ΔDst > +UMBRAL  (recuperación)


# ==============================================================================
# DATASET
# ==============================================================================
class DatasetExpertoSolar(Dataset):
    def __init__(self, df, features_surya,
                 umbral_nt=UMBRAL_TENDENCIA_NT,
                 horizonte=HORIZONTE):
        self.df             = df
        self.features_surya = features_surya
        self.es_diccionario = isinstance(features_surya, dict)
        self.N              = len(df)
        self.umbral_nt      = umbral_nt
        self.horizonte      = horizonte

        self.dst_all = df['Dst_index'].values.astype(np.float32)

        t_min = 71   # necesita 72 tokens pasados (T-71..T)
        t_max = self.N - 13
        self.indices = list(range(t_min, t_max))

        # Precomputar etiquetas de tendencia sobre todo el array del df
        self.trend_labels = np.full(self.N, CLASE_ESTABLE, dtype=np.int64)
        for t in self.indices:
            t_fut = t + self.horizonte
            if t_fut >= self.N:
                continue
            delta = float(self.dst_all[t_fut]) - float(self.dst_all[t])
            if delta < -self.umbral_nt:
                self.trend_labels[t] = CLASE_BAJANDO
            elif delta > self.umbral_nt:
                self.trend_labels[t] = CLASE_SUBIENDO
            # else: CLASE_ESTABLE (ya inicializado)

    def _obtener_feature_surya(self, idx_df):
        fila = self.df.iloc[idx_df]
        try:
            anyo   = int(fila['Año_Zarr'])
            i_zarr = int(fila['Indice_Zarr_AIA'])
        except (ValueError, KeyError):
            return torch.zeros(1280, dtype=torch.float32)

        if self.es_diccionario:
            tensor = self.features_surya.get((anyo, i_zarr))
            return tensor if tensor is not None else torch.zeros(1280, dtype=torch.float32)
        else:
            return (self.features_surya[idx_df]
                    if idx_df < len(self.features_surya)
                    else torch.zeros(1280, dtype=torch.float32))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]

        sdo_past   = torch.stack([self._obtener_feature_surya(i) for i in range(t - 71, t + 1)])
        sdo_future = torch.stack([self._obtener_feature_surya(i) for i in range(t + 1, t + 13)])
        etiqueta_T = torch.tensor(self.trend_labels[t], dtype=torch.long)

        # Tendencia del Dst en 12 bloques de ~6h sobre 72h de ventana pasada
        _starts = [t-71, t-65, t-59, t-53, t-47, t-41, t-35, t-29, t-23, t-17, t-11, t-5]
        _ends   = [t-66, t-60, t-54, t-48, t-42, t-36, t-30, t-24, t-18, t-12, t-6,  t  ]
        clases = []
        for s, e in zip(_starts, _ends):
            d = float(self.dst_all[e]) - float(self.dst_all[s])
            clases.append(CLASE_BAJANDO  if d < -self.umbral_nt else
                         (CLASE_SUBIENDO if d >  self.umbral_nt else CLASE_ESTABLE))
        trend_pasado = torch.tensor(clases, dtype=torch.long)

        return {
            'sdo_past'   : sdo_past,
            'sdo_future' : sdo_future,
            'etiqueta_T' : etiqueta_T,
            'trend_pasado': trend_pasado,
        }


# ==============================================================================
# EVALUACIÓN
# ==============================================================================
def evaluar_experto(modelo, dataloader, dispositivo):
    modelo.eval()

    all_probs  = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            sdo_past     = torch.nan_to_num(batch['sdo_past'].to(dispositivo),   nan=0.0)
            sdo_future   = torch.nan_to_num(batch['sdo_future'].to(dispositivo), nan=0.0)
            trend_pasado = batch['trend_pasado'].to(dispositivo)   # [B, 12]
            etiqueta_T   = batch['etiqueta_T']   # (B,) long

            t_emb    = modelo.trend_embedding(trend_pasado)        # [B, 12, 1280]
            additive = torch.cat([t_emb[:, i:i+1].expand(-1, 6, -1) for i in range(12)], dim=1)
            sdo_past = sdo_past + additive                          # [B, 72, 1280]

            logits_T, _ = modelo(sdo_past, sdo_future)
            probs = torch.softmax(logits_T, dim=-1).cpu().numpy()

            all_probs.append(probs)
            all_labels.append(etiqueta_T.numpy())

    all_probs  = np.concatenate(all_probs,  axis=0)   # (N, 3)
    all_labels = np.concatenate(all_labels, axis=0)   # (N,) int
    all_preds  = np.argmax(all_probs, axis=1)

    acc      = float(accuracy_score(all_labels, all_preds))
    f1_macro = float(f1_score(all_labels, all_preds, average='macro', zero_division=0))
    f1_baja  = float(f1_score((all_labels == CLASE_BAJANDO).astype(int),
                               (all_preds  == CLASE_BAJANDO).astype(int), zero_division=0))

    try:
        auc_baja = float(roc_auc_score((all_labels == CLASE_BAJANDO).astype(int),
                                        all_probs[:, CLASE_BAJANDO]))
    except ValueError:
        auc_baja = float('nan')
    try:
        auc_sube = float(roc_auc_score((all_labels == CLASE_SUBIENDO).astype(int),
                                        all_probs[:, CLASE_SUBIENDO]))
    except ValueError:
        auc_sube = float('nan')

    return {
        'acc'     : acc,
        'f1_macro': f1_macro,
        'f1_baja' : f1_baja,
        'auc_baja': auc_baja,
        'auc_sube': auc_sube,
    }


# ==============================================================================
# ENTRENAMIENTO
# ==============================================================================
def entrenar_experto():
    BATCH_SIZE    = 32
    LEARNING_RATE = 1e-4
    EPOCHS        = 30
    PACIENCIA     = 40
    WARMUP_EPOCHS = 5

    PESO_BAJANDO  = 3.0
    PESO_ESTABLE  = 1.0
    PESO_SUBIENDO = 2.0

    TEST_FRAC = 0.20
    VAL_FRAC  = 0.10
    GAP       = 106

    # ── DISPOSITIVO ───────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        dispositivo = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
    elif torch.backends.mps.is_available():
        dispositivo = torch.device("mps")
    else:
        dispositivo = torch.device("cpu")
    print(f"Dispositivo: {dispositivo}")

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
    dataset_completo = DatasetExpertoSolar(df, features_surya)
    N      = len(dataset_completo)
    n_test = int(N * TEST_FRAC)
    n_val  = int(N * VAL_FRAC)

    trend_labels_arr = dataset_completo.trend_labels   # (len(df),)
    rng = np.random.default_rng(42)

    def seleccionar_bloque(rng, trend_arr, N, n_bloque, gap, n_cand=25):
        starts = rng.integers(gap, N - n_bloque - gap, size=n_cand)
        tasa_global = (trend_arr == CLASE_BAJANDO).mean()
        def tasa(s):
            return (trend_arr[s:s + n_bloque] == CLASE_BAJANDO).mean()
        return int(min(starts, key=lambda s: abs(tasa(s) - tasa_global)))

    test_start = seleccionar_bloque(rng, trend_labels_arr, N, n_test, GAP)
    idx_test   = list(range(test_start, test_start + n_test))
    set_test   = set(idx_test)

    val_start = test_start - GAP - n_val
    if val_start < 0:
        val_start = test_start + n_test + GAP
    idx_val   = list(range(val_start, val_start + n_val))
    set_val   = set(idx_val)

    idx_train = [i for i in range(N) if i not in set_test and i not in set_val]

    tasa_baja    = (trend_labels_arr == CLASE_BAJANDO).mean()
    tasa_estable = (trend_labels_arr == CLASE_ESTABLE).mean()
    tasa_sube    = (trend_labels_arr == CLASE_SUBIENDO).mean()
    print(f"Tendencia — Bajando: {100*tasa_baja:.1f}%  Estable: {100*tasa_estable:.1f}%  "
          f"Subiendo: {100*tasa_sube:.1f}%  (ΔDst=Dst[T+9]−Dst[T], umbral ±{UMBRAL_TENDENCIA_NT:.0f} nT)")
    print(f"TRAIN: {len(idx_train)} | VAL: {len(idx_val)} | TEST: {len(idx_test)}")

    # ── DATALOADERS ───────────────────────────────────────────────────────────
    dl_train      = DataLoader(Subset(dataset_completo, idx_train),
                               batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=2, pin_memory=True, prefetch_factor=2)
    dl_train_eval = DataLoader(Subset(dataset_completo, idx_train),
                               batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    dl_val        = DataLoader(Subset(dataset_completo, idx_val),
                               batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    dl_test       = DataLoader(Subset(dataset_completo, idx_test),
                               batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    # ── MODELO ────────────────────────────────────────────────────────────────
    modelo = RamaSDOConformer(
        dim_img=1280,
        d_model=512,
        num_layers=2,
        nhead=8,
        conv_kernel_size=9,
        ff_expansion=4,
        dropout=0.30,
    ).to(dispositivo)

    # Reemplazar clasificador 2-salidas → 3-salidas (bajando / estable / subiendo)
    d_model = 512
    modelo.clasificador = nn.Sequential(
        nn.Linear(d_model, d_model // 2),
        nn.LayerNorm(d_model // 2),
        nn.GELU(),
        nn.Dropout(0.30),
        nn.Linear(d_model // 2, 3),
    ).to(dispositivo)

    # Embedding de tendencia pasada: suma a los 72 tokens de sdo_past por bloques de 6 (12 bloques)
    modelo.trend_embedding = nn.Embedding(3, 1280).to(dispositivo)
    nn.init.normal_(modelo.trend_embedding.weight, std=0.01)
    # Sobreescribir type_ids: modelo base hardcodea [0]*12+[1]*12; ahora es [0]*72+[1]*12
    modelo.type_ids = torch.tensor([0]*72 + [1]*12, dtype=torch.long, device=dispositivo)

    n_params = sum(p.numel() for p in modelo.parameters())
    print(f"\nRamaSDOConformer v5 + clasificador 3-clases + trend_embedding: {n_params:,} parámetros")

    # ── BIAS INIT CALIBRADO A PREVALENCIA NATURAL ─────────────────────────────
    indices_df_train = [dataset_completo.indices[i] for i in idx_train]
    trend_train  = dataset_completo.trend_labels[indices_df_train]
    prev_baja    = float((trend_train == CLASE_BAJANDO).mean())
    prev_estable = float((trend_train == CLASE_ESTABLE).mean())
    prev_sube    = float((trend_train == CLASE_SUBIENDO).mean())

    log_prevs = np.log(np.array([prev_baja, prev_estable, prev_sube]) + 1e-8)
    with torch.no_grad():
        for k in range(3):
            modelo.clasificador[-1].bias[k] = float(log_prevs[k])

    print(f"Prevalencia train — Bajando: {100*prev_baja:.1f}%  Estable: {100*prev_estable:.1f}%  "
          f"Subiendo: {100*prev_sube:.1f}%")
    print(f"Bias inicial — {[f'{b:.3f}' for b in modelo.clasificador[-1].bias.tolist()]}")

    # ── LOSS ──────────────────────────────────────────────────────────────────
    pesos_clases = torch.tensor([PESO_BAJANDO, PESO_ESTABLE, PESO_SUBIENDO],
                                 dtype=torch.float32).to(dispositivo)
    criterio = nn.CrossEntropyLoss(weight=pesos_clases)

    opt = optim.AdamW(modelo.parameters(), lr=LEARNING_RATE, weight_decay=5e-3)
    scheduler_warmup = optim.lr_scheduler.LinearLR(
        opt, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS
    )
    scheduler_cos = optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(EPOCHS - WARMUP_EPOCHS, 1), eta_min=5e-7
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        opt, schedulers=[scheduler_warmup, scheduler_cos], milestones=[WARMUP_EPOCHS]
    )
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())

    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    ruta_mejor        = os.path.join(CARPETA_SALIDA, "experto_mejor.pth")
    mejor_auc_val     = -float('inf')
    mejor_auc_para_es = -float('inf')
    epocas_sin_mejora = 0

    print("\n" + "=" * 80)
    print("  Entrenando Experto Solar Conformer (v7) — tendencia Dst")
    print(f"  ΔDst = Dst[T+{HORIZONTE}h] − Dst[T]  umbral ±{UMBRAL_TENDENCIA_NT:.0f} nT  "
          f"d_model=512  2×ConformerBlock  conv_k=9  dropout=0.30  "
          f"LR={LEARNING_RATE:.0e}  pw=[{PESO_BAJANDO:.0f},{PESO_ESTABLE:.0f},{PESO_SUBIENDO:.0f}]  wd=5e-3")
    print("=" * 80)

    cab = (f"{'EP':>4} | {'LOSS':>7} | {'AUCb_tr':>7} | {'AUCb_v':>6} | {'AUCs_v':>6} | "
           f"{'F1b':>5} | {'F1m':>5} | {'ACC':>6} | {'LR':>8}")
    print(cab)
    print("-" * len(cab))

    tiempo_inicio = time.time()

    for epoch in range(EPOCHS):
        modelo.train()
        loss_acc  = 0.0
        n_batches = 0

        for batch in dl_train:
            sdo_past     = torch.nan_to_num(batch['sdo_past'].to(dispositivo,   non_blocking=True), nan=0.0)
            sdo_future   = torch.nan_to_num(batch['sdo_future'].to(dispositivo, non_blocking=True), nan=0.0)
            trend_pasado = batch['trend_pasado'].to(dispositivo, non_blocking=True)   # [B, 12]
            etiqueta_T   = batch['etiqueta_T'].to(dispositivo, non_blocking=True)     # (B,) long

            opt.zero_grad()
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                t_emb    = modelo.trend_embedding(trend_pasado)   # [B, 12, 1280]
                additive = torch.cat([t_emb[:, i:i+1].expand(-1, 6, -1) for i in range(12)], dim=1)
                sdo_past = sdo_past + additive                     # [B, 72, 1280]
                logits_T, _ = modelo(sdo_past, sdo_future)
                loss = criterio(logits_T, etiqueta_T)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            loss_acc  += loss.item()
            n_batches += 1

        scheduler.step()
        loss_media = loss_acc / max(n_batches, 1)
        lr_actual  = opt.param_groups[0]['lr']

        metricas_train = evaluar_experto(modelo, dl_train_eval, dispositivo)
        auc_b_train    = metricas_train['auc_baja']

        metricas = evaluar_experto(modelo, dl_val, dispositivo)
        auc_baja = metricas['auc_baja']
        auc_sube = metricas['auc_sube']
        f1_baja  = metricas['f1_baja']
        f1_macro = metricas['f1_macro']
        acc      = metricas['acc']

        print(f"{epoch+1:>4} | {loss_media:>7.3f} | {auc_b_train:>7.3f} | {auc_baja:>6.3f} | "
              f"{auc_sube:>6.3f} | {f1_baja:>5.3f} | {f1_macro:>5.3f} | {acc:>6.3f} | {lr_actual:>8.2e}")

        if auc_baja > mejor_auc_val:
            mejor_auc_val = auc_baja
            torch.save({
                'modelo_state_dict': modelo.state_dict(),
                'epoch'            : epoch + 1,
                'metricas_val'     : metricas,
            }, ruta_mejor)
            print(f"       >> Mejor AUC_baja val: {mejor_auc_val:.4f}  — guardado {ruta_mejor}")

        if auc_baja > mejor_auc_para_es - 0.005:
            epocas_sin_mejora = 0
            mejor_auc_para_es = max(mejor_auc_para_es, auc_baja)
        else:
            epocas_sin_mejora += 1
            if epocas_sin_mejora >= PACIENCIA:
                print(f"\n  Early stopping: {PACIENCIA} épocas sin mejora en AUC_baja.")
                break

    # ── EVALUACIÓN FINAL EN TEST ──────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("EVALUACIÓN FINAL EN TEST (cargando mejor modelo)")
    print("-" * 80)

    checkpoint = torch.load(ruta_mejor, map_location=dispositivo, weights_only=False)
    modelo.load_state_dict(checkpoint['modelo_state_dict'])

    metricas_test = evaluar_experto(modelo, dl_test, dispositivo)
    print(f"AUC_baja  : {metricas_test['auc_baja']:.4f}")
    print(f"AUC_sube  : {metricas_test['auc_sube']:.4f}")
    print(f"F1_baja   : {metricas_test['f1_baja']:.4f}")
    print(f"F1_macro  : {metricas_test['f1_macro']:.4f}")
    print(f"ACC       : {metricas_test['acc']:.4f}")
    print(f"\nCheckpoint: {ruta_mejor}")
    print(f"Tiempo total: {(time.time()-tiempo_inicio)/3600:.2f} horas")
    print("=" * 80)


if __name__ == "__main__":
    entrenar_experto()
