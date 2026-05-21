"""
3_23.1_precalcular_features_surya.py — Ejecutar UNA SOLA VEZ antes de entrenar.

Extrae features de 1280 dimensiones por imagen usando Surya-1.0 (HelioSpectFormer,
NASA-IBM AI4Science). Pipeline análogo a 13_precalcular_features_mejorado.py (MAE).

Diferencias clave respecto al MAE:
  - Modelo   : Surya-1.0 (HelioSpectFormer, 366M params) en vez de MAE NASA/SDO
  - Canales  : 13 (8 AIA + 5 HMI) en vez de 9 AIA
  - Inputs   : pares de timestamps (t-60min, t=0) en vez de imagen única
  - Feature  : average pooling espacial del encoder (1280-dim) en vez de token CLS
  - Resolución: 512×512 (zarr) con positional embeddings interpolados desde 4096×4096
  - Normaliz.: signum-log + StandardScaler (scalers.yaml de Surya)

Opción B de reescalado: los positional embeddings de Surya (entrenados para
256×256 patches con img_size=4096, patch_size=16) se interpolan bilinealmente
a 32×32 patches (img_size=512, patch_size=16). Práctica estándar en ViT
transfer learning a diferentes resoluciones (DINOv2, SAM, etc.).

Requisito: pip install git+https://github.com/NASA-IMPACT/Surya.git
           (o instalar desde la carpeta clonada)
           El paquete `surya` debe estar en el entorno Python.
"""

import os
import time
import queue
import threading
import math
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import s3fs
import zarr
import yaml


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================
CSV_ALINEADO     = "Dataset_Masivo_Alineado_Mejorado_2010_2021.csv"
RUTA_AIA         = "s3://gov-nasa-hdrl-data1/contrib/fdl-sdoml/fdl-sdoml-v2/sdomlv2.zarr/"
RUTA_HMI         = "s3://gov-nasa-hdrl-data1/contrib/fdl-sdoml/fdl-sdoml-v2/sdomlv2_hmi.zarr/"
RUTA_PESOS       = "Surya-1.0/surya.366m.v1.pt"
RUTA_SCALERS     = "Surya-1.0/scalers.yaml"
RUTA_CONFIG      = "Surya-1.0/config.yaml"
ARCHIVO_SALIDA   = "features_surya_precalculadas.pt"

BATCH_GPU        = 8     # Más bajo que MAE: Surya es más grande (366M) y recibe pares
N_WORKERS_S3     = 12    # Threads paralelos descargando desde S3
PREFETCH_LOTES   = 3     # Lotes en cola mientras GPU procesa

# Canales en el mismo orden que config.yaml — crítico para el alineamiento de pesos
SDO_CHANNELS_AIA = ["aia94", "aia131", "aia171", "aia193", "aia211", "aia304", "aia335", "aia1600"]
SDO_CHANNELS_HMI = ["hmi_m", "hmi_bx", "hmi_by", "hmi_bz", "hmi_v"]
SDO_CHANNELS_ALL = SDO_CHANNELS_AIA + SDO_CHANNELS_HMI  # 13 canales en total

# Nombres de canal tal como están en el zarr AIA (sin prefijo aia)
ZARR_CANAL_AIA = {
    "aia94":   "94A",
    "aia131":  "131A",
    "aia171":  "171A",
    "aia193":  "193A",
    "aia211":  "211A",
    "aia304":  "304A",
    "aia335":  "335A",
    "aia1600": "1600A",
}
# Nombres en el zarr HMI
ZARR_CANAL_HMI = {
    "hmi_m":  "magnetogram",
    "hmi_bx": "Bx",
    "hmi_by": "By",
    "hmi_bz": "Bz",
    "hmi_v":  "dopplergram",
}

# Parámetros de Surya (del config.yaml)
PATCH_SIZE       = 16
IMG_SIZE_TRAIN   = 4096   # resolución de preentrenamiento
IMG_SIZE_INFER   = 512    # resolución del zarr (opción B: interpolar pos_embed)
EMBED_DIM        = 1280


# ==============================================================================
# NORMALIZACIÓN SIGNUM-LOG + STANDARDSCALER (scalers.yaml de Surya)
# ==============================================================================

def cargar_scalers(ruta_scalers):
    """
    Devuelve un dict {canal_name: {'mean': float, 'std': float, 'sl_scale': float}}
    """
    with open(ruta_scalers, "r") as f:
        raw = yaml.safe_load(f)
    scalers = {}
    for canal, vals in raw.items():
        scalers[canal] = {
            "mean":     vals["mean"],
            "std":      vals["std"],
            "sl_scale": vals.get("sl_scale_factor", 1e-2),
        }
    return scalers


def normalizar_surya(img_np, canal_name, scalers):
    """
    Aplica la normalización de Surya (signum-log + StandardScaler) a un array 2D.

    Fórmula:
        x_sl = sign(x) * log(1 + |x| / sl_scale_factor)
        z    = (x_sl - mean) / std

    Donde mean y std son los estadísticos calculados por Surya sobre
    el dataset completo (2010-2019) DESPUÉS de aplicar signum-log.
    """
    sc = scalers.get(canal_name)
    if sc is None:
        # Fallback: normalización lineal simple para canales desconocidos
        img_np = img_np.astype(np.float32)
        mn, mx = img_np.min(), img_np.max()
        return (img_np - mn) / (mx - mn + 1e-8)

    x = img_np.astype(np.float64)
    sl = np.sign(x) * np.log1p(np.abs(x) / sc["sl_scale"])
    z  = (sl - sc["mean"]) / (sc["std"] + sc.get("epsilon", 1e-8))
    return z.astype(np.float32)


# ==============================================================================
# INTERPOLACIÓN DE POSITIONAL EMBEDDINGS (opción B)
# ==============================================================================

def interpolar_pos_embed(pos_embed, orig_size, new_size):
    """
    Interpola positional embeddings de orig_size×orig_size a new_size×new_size.

    pos_embed: (1, N+1, D) — primer token puede ser CLS u otro token especial
    orig_size: int — tamaño del grid en preentrenamiento (por ej. 256 para 4096/16)
    new_size : int — tamaño del grid en inferencia   (por ej.  32 para  512/16)

    Retorna: (1, new_size*new_size + 1, D)  o  (1, new_size*new_size, D)
             según si el primer token es especial o no.
    """
    if orig_size == new_size:
        return pos_embed

    # Separar token extra (CLS / learnable) si existe
    N_total = pos_embed.shape[1]
    N_spatial_orig = orig_size * orig_size
    has_cls = (N_total == N_spatial_orig + 1)

    if has_cls:
        cls_tok   = pos_embed[:, :1, :]          # (1, 1, D)
        patch_tok = pos_embed[:, 1:, :]          # (1, orig*orig, D)
    else:
        cls_tok   = None
        patch_tok = pos_embed                     # (1, orig*orig, D)

    D = patch_tok.shape[-1]
    # Reshape a cuadrícula espacial y aplicar interpolación bilineal
    patch_tok = patch_tok.reshape(1, orig_size, orig_size, D)
    patch_tok = patch_tok.permute(0, 3, 1, 2)    # (1, D, orig, orig)
    patch_tok = F.interpolate(
        patch_tok.float(), size=(new_size, new_size),
        mode="bilinear", align_corners=False
    )
    patch_tok = patch_tok.permute(0, 2, 3, 1)    # (1, new, new, D)
    patch_tok = patch_tok.reshape(1, new_size * new_size, D)

    if has_cls:
        pos_embed_new = torch.cat([cls_tok, patch_tok], dim=1)
    else:
        pos_embed_new = patch_tok

    return pos_embed_new


def adaptar_pos_embeddings(state_dict, orig_size, new_size):
    """
    Busca y adapta todos los tensores de positional embedding en state_dict
    que tengan la forma (1, orig_size^2 + {0,1}, embed_dim).
    """
    N_orig     = orig_size * orig_size
    modificados = []
    for key, tensor in state_dict.items():
        if tensor.ndim == 3 and tensor.shape[0] == 1:
            N = tensor.shape[1]
            if N in (N_orig, N_orig + 1):
                state_dict[key] = interpolar_pos_embed(tensor, orig_size, new_size)
                modificados.append(f"{key}: {list(tensor.shape)} → {list(state_dict[key].shape)}")
    if modificados:
        print(f"  Interpolados {len(modificados)} positional embeddings:")
        for m in modificados:
            print(f"    {m}")
    else:
        print("  AVISO: No se encontraron positional embeddings con forma esperada.")
        print("  El modelo puede usar RPE (Relative Position Encodings) — sin ajuste necesario.")
    return state_dict


def adaptar_pesos_espectrales(state_dict, orig_h, new_h):
    """
    Adapta los pesos del bloque de Spectral Gating de Surya (rfft2) a menor resolución
    conservando solo las bajas frecuencias. Asumiendo layout estándar de PyTorch:
    dim0 (H): [0 : new_h//2] y [-new_h//2 : ]
    dim1 (W): [0 : new_h//2 + 1]
    """
    if orig_h == new_h:
        return state_dict

    new_w_bin = new_h // 2 + 1
    half_h = new_h // 2
    modificados = []

    for key, tensor in list(state_dict.items()):
        if "complex_weight" in key and tensor.ndim == 4 and tensor.shape[0] == orig_h:
            # tensor: (orig_h, orig_w//2 + 1, C, 2)
            w_top = tensor[:half_h, :new_w_bin, ...]      # frecs positivas H
            w_bot = tensor[-half_h:, :new_w_bin, ...]     # frecs negativas H
            new_tensor = torch.cat([w_top, w_bot], dim=0) # (new_h, new_w_bin, ...)
            state_dict[key] = new_tensor
            modificados.append(f"{key}: {list(tensor.shape[:2])} → {list(new_tensor.shape[:2])}")
            
    if modificados:
        print(f"  Adaptados {len(modificados)} filtros de Spectral Gating (recorte a bajas frecuencias):")
        for m in modificados:
            print(f"    {m}")
    return state_dict


# ==============================================================================
# CARGA DEL MODELO
# ==============================================================================

def cargar_surya(ruta_pesos, dispositivo):
    """
    Intenta cargar HelioSpectFormer desde el paquete 'surya' instalado.
    Si no está disponible, lanza ImportError con instrucciones.
    Aplica opción B: interpolación de pos_embed y truncamiento espectral.
    """
    try:
        from surya.models.helio_spectformer import HelioSpectFormer
        print("  Paquete 'surya' encontrado. Cargando HelioSpectFormer...")
    except ImportError:
        raise ImportError(
            "El paquete 'surya' no está instalado.\n"
            "Instálalo con:\n"
            "  pip install git+https://github.com/NASA-IMPACT/Surya.git\n"
        )

    # Cargar config del modelo
    with open(RUTA_CONFIG, "r") as f:
        cfg_raw = yaml.safe_load(f)
    model_cfg = cfg_raw["model"]

    # Instanciar modelo con config de Surya-1.0 a resolución de INFERENCIA
    modelo = HelioSpectFormer(
        img_size=IMG_SIZE_INFER,
        patch_size=model_cfg.get("patch_size", PATCH_SIZE),
        in_chans=len(SDO_CHANNELS_ALL),
        embed_dim=model_cfg.get("embed_dim", EMBED_DIM),
        time_embedding={"type": "linear", "time_dim": 2},
        depth=model_cfg.get("depth", 10),
        n_spectral_blocks=model_cfg.get("n_spectral_blocks", 2),
        num_heads=model_cfg.get("num_heads", 16),
        mlp_ratio=model_cfg.get("mlp_ratio", 4.0),
        drop_rate=model_cfg.get("drop_rate", 0.0),
        dtype=torch.float32,
        window_size=model_cfg.get("window_size", 2),
        dp_rank=model_cfg.get("dp_rank", 4),
        learned_flow=model_cfg.get("learned_flow", False),
        use_latitude_in_learned_flow=model_cfg.get("use_latitude_in_learned_flow", False),
        init_weights=False,
        checkpoint_layers=None,
        rpe=model_cfg.get("rpe", False),
        ensemble=model_cfg.get("ensemble", None),
        finetune=False
    )

    # Cargar pesos con adaptación (opción B)
    print(f"  Cargando pesos: {ruta_pesos}")
    sd = torch.load(ruta_pesos, map_location="cpu", weights_only=True)

    orig_size = IMG_SIZE_TRAIN // PATCH_SIZE   # 256
    new_size  = IMG_SIZE_INFER // PATCH_SIZE   # 32
    
    sd = adaptar_pos_embeddings(sd, orig_size, new_size)
    sd = adaptar_pesos_espectrales(sd, orig_size, new_size)

    missing, unexpected = modelo.load_state_dict(sd, strict=False)
    if missing:
        print(f"  Pesos faltantes ({len(missing)}): {missing[:5]}{'...' if len(missing)>5 else ''}")
    if unexpected:
        print(f"  Pesos inesperados ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")

    modelo = modelo.eval().to(dispositivo)
    for p in modelo.parameters():
        p.requires_grad = False

    n_params = sum(p.numel() for p in modelo.parameters()) / 1e6
    print(f"  Surya cargado — {n_params:.2f}M parámetros en {dispositivo}")
    return modelo


# ==============================================================================
# EXTRACCIÓN DE FEATURES VÍA HOOK
# ==============================================================================

def _buscar_ultimo_bloque_encoder(modelo, depth=10):
    """
    Localiza el último bloque del ENCODER de Surya (antes del decoder).
    Estrategia en orden de preferencia:
      1. Atributo directo con nombre conocido (blocks, encoder_blocks, transformer_blocks)
      2. Último ModuleList con tantos elementos como `depth` (bloques del encoder)
      3. Último módulo cuyo nombre contenga 'block' y cuyo índice sea < depth
    Retorna el módulo a hookear, o None si no encuentra nada.
    """
    # 1. Atributo directo
    for attr_name in ("blocks", "encoder_blocks", "transformer_blocks", "encoder"):
        mod = getattr(modelo, attr_name, None)
        if mod is not None:
            if isinstance(mod, nn.ModuleList):
                return mod[-1]   # último bloque del encoder
            return mod

    # 2. Primer ModuleList con len == depth en el modelo raíz
    for name, module in modelo.named_children():
        if isinstance(module, nn.ModuleList) and len(module) == depth:
            return module[-1]

    # 3. Fallback: último módulo numerado < depth con 'block' en el nombre
    candidato = None
    for name, module in modelo.named_modules():
        partes = name.split(".")
        if "block" in name.lower():
            try:
                idx = int(partes[-1])
                if idx < depth:
                    candidato = module
            except ValueError:
                pass
    return candidato


def extraer_features_surya(modelo, batch_tensor, time_delta, dispositivo):
    """
    Extrae features de Surya mediante un forward hook en el ÚLTIMO BLOQUE
    del ENCODER (antes del decoder de predicción).

    batch_tensor : (B, 13, 2, H, W) — par de imágenes (t-60min, t=0) normalizadas
    time_delta   : (B, 2)           — deltas en minutos [-60, 0]

    Retorna: (B, 1280) — average pooling espacial del output del encoder.
    El output de predicción de Surya (imagen t+60min) se DESCARTA completamente.
    """
    captured = {}

    def hook_fn(module, input, output):
        if isinstance(output, torch.Tensor):
            captured["enc_out"] = output.detach()
        elif isinstance(output, (tuple, list)):
            captured["enc_out"] = output[0].detach()

    # Hookear el último bloque del encoder (no el decoder)
    target = _buscar_ultimo_bloque_encoder(modelo, depth=10)
    hook_handle = target.register_forward_hook(hook_fn) if target is not None else None
    if target is None:
        print("  AVISO: no se localizó el encoder. Hook no registrado.")

    ts = batch_tensor.to(dispositivo)
    td = time_delta.to(dispositivo)
    batch_in = {"ts": ts, "time_delta_input": td}

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
        resultado = modelo(batch_in)   # output = imagen predicha (t+60min) — se descarta

    if hook_handle is not None:
        hook_handle.remove()

    if "enc_out" in captured:
        feat = captured["enc_out"]           # (B, N, D)  o  (B, D, H, W)
        if feat.ndim == 4:
            feat = feat.mean(dim=[-2, -1])   # average pool espacial → (B, D)
        elif feat.ndim == 3:
            # Secuencia de tokens: excluir primer token si es tipo CLS
            feat = feat[:, 1:, :].mean(dim=1) if feat.shape[1] > 1 else feat[:, 0, :]
        return feat.cpu()                    # (B, 1280)

    # Fallback: usar el output del modelo (imagen predicha) aplanado — NO recomendado
    print("  AVISO: hook no capturó el encoder. Usando output del modelo como fallback.")
    print("  Esto SON las etiquetas de Surya (imagen predicha), NO features del encoder.")
    if isinstance(resultado, torch.Tensor):
        flat = resultado.mean(dim=[-2, -1])  # (B, C) — muy diferente a features
        if flat.shape[-1] != EMBED_DIM:
            flat = F.adaptive_avg_pool1d(flat.unsqueeze(1), EMBED_DIM).squeeze(1)
        return flat.cpu()
    return torch.zeros(ts.shape[0], EMBED_DIM)


# ==============================================================================
# FUNCIÓN PRINCIPAL
# ==============================================================================

def precalcular_features_surya():

    # ── 1. Dataset ────────────────────────────────────────────────────────────
    print(f"\n1. Leyendo {CSV_ALINEADO}...")
    if not os.path.exists(CSV_ALINEADO):
        raise FileNotFoundError(
            f"No se encontró '{CSV_ALINEADO}'. "
            "Ejecuta primero 2_12_alinear_dataset_mejorado.py."
        )
    df = pd.read_csv(CSV_ALINEADO).dropna(subset=["Indice_Zarr_AIA", "Año_Zarr"])
    df["Indice_Zarr_AIA"] = df["Indice_Zarr_AIA"].astype(int)
    df["Año_Zarr"]        = df["Año_Zarr"].astype(int)
    df["Fecha_Tierra"]    = pd.to_datetime(df["Fecha_Tierra"])

    pares = df[["Año_Zarr", "Indice_Zarr_AIA"]].drop_duplicates().reset_index(drop=True)
    print(f"   Imágenes únicas a procesar: {len(pares)}")

    # ── 2. Scalers ────────────────────────────────────────────────────────────
    print(f"\n2. Cargando scalers de normalización: {RUTA_SCALERS}...")
    scalers = cargar_scalers(RUTA_SCALERS)
    print(f"   {len(scalers)} canales con scaler cargado.")

    # ── 3. Dispositivo y modelo ───────────────────────────────────────────────
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n3. Cargando Surya-1.0 en {dispositivo}...")
    modelo = cargar_surya(RUTA_PESOS, dispositivo)

    # ── 4. Conexión S3 ────────────────────────────────────────────────────────
    print("\n4. Conectando a AWS S3 (AIA + HMI)...")
    fs       = s3fs.S3FileSystem(anon=True)
    cache_sz = 1024**2 * 1200   # 1.2 GB caché por zarr

    cubo_aia = zarr.open(
        zarr.LRUStoreCache(s3fs.S3Map(root=RUTA_AIA, s3=fs, check=False), max_size=cache_sz),
        mode="r"
    )
    cubo_hmi = zarr.open(
        zarr.LRUStoreCache(s3fs.S3Map(root=RUTA_HMI, s3=fs, check=False), max_size=cache_sz),
        mode="r"
    )

    # Verificar canales disponibles en el primer año
    primer_año = str(df["Año_Zarr"].min())
    ch_aia_disp = set(cubo_aia[primer_año].keys())
    try:
        ch_hmi_disp = set(cubo_hmi[primer_año].keys())
    except Exception:
        ch_hmi_disp = set()

    print(f"   AIA disponibles en zarr: {sorted(ch_aia_disp)}")
    print(f"   HMI disponibles en zarr: {sorted(ch_hmi_disp)}")

    # Resolución de imagen del zarr AIA
    primer_canal_aia = next(iter(ch_aia_disp))
    h_zarr, w_zarr = cubo_aia[primer_año][primer_canal_aia][0].shape
    print(f"   Resolución de imagen zarr: {h_zarr}×{w_zarr}")

    # time_delta estándar de Surya: [-60, 0] minutos → normalizado a horas
    TIME_DELTA = torch.tensor([[-60.0, 0.0]], dtype=torch.float32)   # (1, 2) → broadcast batch

    # ── 5. Pipeline paralelo ──────────────────────────────────────────────────
    print(f"\n5. Procesando {len(pares)} pares — "
          f"batch={BATCH_GPU}, workers_s3={N_WORKERS_S3}, prefetch={PREFETCH_LOTES}...\n")

    features_dict = {}
    errores_count = [0]
    t0 = time.time()
    cola = queue.Queue(maxsize=PREFETCH_LOTES)
    SENTINEL = object()

    def _cargar_canal(cubo, año_str, canal_zarr, idx):
        """Carga y devuelve un array 2D del zarr."""
        try:
            return cubo[año_str][canal_zarr][idx].astype(np.float32)
        except Exception:
            return None

    def _descargar_par(fila):
        """
        Descarga el par de imágenes (t-60min, t=0) para una entrada del CSV.
        Retorna ((año, idx), tensor(13, 2, H, W)) o None si falla.
        """
        año     = int(fila["Año_Zarr"])
        idx     = int(fila["Indice_Zarr_AIA"])
        año_str = str(año)

        # idx_prev: índice del frame de hace 1h (t-60min ≈ -1 posición en zarr,
        # asumiendo imágenes cada ~1h). Si idx==0 usamos el mismo frame.
        idx_prev = max(0, idx - 1)

        try:
            canales_t = []    # t=0   (13,)
            canales_p = []    # t-60  (13,)

            # — Canales AIA —
            for sdo_ch in SDO_CHANNELS_AIA:
                zarr_ch = ZARR_CANAL_AIA.get(sdo_ch)
                if zarr_ch and zarr_ch in ch_aia_disp:
                    t0_arr = _cargar_canal(cubo_aia, año_str, zarr_ch, idx)
                    tp_arr = _cargar_canal(cubo_aia, año_str, zarr_ch, idx_prev)
                else:
                    t0_arr = tp_arr = None

                if t0_arr is None:
                    t0_arr = np.zeros((h_zarr, w_zarr), dtype=np.float32)
                if tp_arr is None:
                    tp_arr = np.zeros((h_zarr, w_zarr), dtype=np.float32)

                canales_t.append(normalizar_surya(t0_arr, sdo_ch, scalers))
                canales_p.append(normalizar_surya(tp_arr, sdo_ch, scalers))

            # — Canales HMI —
            for sdo_ch in SDO_CHANNELS_HMI:
                zarr_ch = ZARR_CANAL_HMI.get(sdo_ch)
                if zarr_ch and zarr_ch in ch_hmi_disp:
                    t0_arr = _cargar_canal(cubo_hmi, año_str, zarr_ch, idx)
                    tp_arr = _cargar_canal(cubo_hmi, año_str, zarr_ch, idx_prev)
                else:
                    t0_arr = tp_arr = None

                if t0_arr is None:
                    t0_arr = np.zeros((h_zarr, w_zarr), dtype=np.float32)
                if tp_arr is None:
                    tp_arr = np.zeros((h_zarr, w_zarr), dtype=np.float32)

                canales_t.append(normalizar_surya(t0_arr, sdo_ch, scalers))
                canales_p.append(normalizar_surya(tp_arr, sdo_ch, scalers))

            # Stack: (13, H, W) por timestamp; stack en dim 1 → (13, 2, H, W)
            arr_t = np.stack(canales_t, axis=0)   # (13, H, W)
            arr_p = np.stack(canales_p, axis=0)   # (13, H, W)
            tensor = torch.from_numpy(
                np.stack([arr_p, arr_t], axis=1)   # (13, 2, H, W)
            )

            # Redimensionar a 512×512 si el zarr tiene otra resolución
            if h_zarr != IMG_SIZE_INFER or w_zarr != IMG_SIZE_INFER:
                tensor = tensor.view(13 * 2, h_zarr, w_zarr)
                tensor = F.interpolate(
                    tensor.unsqueeze(0), size=(IMG_SIZE_INFER, IMG_SIZE_INFER),
                    mode="bilinear", align_corners=False
                ).squeeze(0)
                tensor = tensor.view(13, 2, IMG_SIZE_INFER, IMG_SIZE_INFER)

            return (año, idx), tensor

        except Exception as e:
            errores_count[0] += 1
            if errores_count[0] <= 5:
                print(f"  ERROR ({año}, {idx}): {e}")
            return None

    def _productor():
        filas = [fila for _, fila in pares.iterrows()]
        
        # Colas con límite máximo estricto = BACKPRESSURE garantizada (adiós OOM)
        # Soportamos hasta 4 veces la cantidad de prefetches para tener un buen colchón
        max_q = max(100, PREFETCH_LOTES * BATCH_GPU * 2)
        in_q = queue.Queue(maxsize=max_q)
        out_q = queue.Queue(maxsize=max_q)

        def alimentador():
            for f in filas:
                in_q.put(f)
            # Mandamos píldoras venenosas para apagar los workers
            for _ in range(N_WORKERS_S3):
                in_q.put(None)

        threading.Thread(target=alimentador, daemon=True).start()

        def worker():
            while True:
                f = in_q.get()
                if f is None:
                    out_q.put(None)  # Avisar de que este hilo terminó
                    break
                res = _descargar_par(f)
                if res is not None:
                    out_q.put(res)

        for _ in range(N_WORKERS_S3):
            threading.Thread(target=worker, daemon=True).start()

        activos = N_WORKERS_S3
        while activos > 0:
            res = out_q.get()
            if res is None:
                activos -= 1
                continue
            
            key, tensor = res
            _productor.buf_keys.append(key)
            _productor.buf_tensors.append(tensor)
            
            if len(_productor.buf_tensors) >= BATCH_GPU:
                # Si 'cola' está llena (GPU lenta), aquí se bloquea.
                # Al bloquearse, se llenará 'out_q', bloqueando a los workers.
                # Al bloquearse los workers, se llenará 'in_q', bloqueando al alimentador.
                # Consumo de RAM total y absolutamente predecible.
                cola.put((_productor.buf_keys[:], _productor.buf_tensors[:]))
                _productor.buf_keys.clear()
                _productor.buf_tensors.clear()

        if _productor.buf_tensors:
            cola.put((_productor.buf_keys[:], _productor.buf_tensors[:]))
        cola.put(SENTINEL)

    _productor.buf_keys    = []
    _productor.buf_tensors = []

    hilo = threading.Thread(target=_productor, daemon=True)
    hilo.start()

    # — Consumidor GPU —
    n_procesadas = 0
    td_batch = TIME_DELTA   # se expande en batch en extraer_features_surya

    while True:
        item = cola.get()
        if item is SENTINEL:
            break
        keys, tensors = item
        B = len(tensors)
        batch = torch.stack(tensors)                          # (B, 13, 2, H, W)
        td    = TIME_DELTA.expand(B, -1)                      # (B, 2)
        feats = extraer_features_surya(modelo, batch, td, dispositivo)  # (B, 1280)
        for key, feat in zip(keys, feats):
            features_dict[key] = feat

        n_procesadas += B
        if n_procesadas % 500 == 0 or n_procesadas <= BATCH_GPU:
            elapsed   = time.time() - t0
            rate      = n_procesadas / elapsed
            remaining = (len(pares) - n_procesadas) / max(rate, 1e-9)
            print(f"  [{n_procesadas}/{len(pares)}]  {rate:.1f} img/s  "
                  f"ETA: {remaining/60:.1f} min  calculadas: {len(features_dict)}")

    hilo.join()

    # ── 6. Guardar ────────────────────────────────────────────────────────────
    errores = errores_count[0]
    print(f"\nCalculadas: {len(features_dict)}/{len(pares)}  (errores: {errores})")
    print(f"Tiempo total: {(time.time()-t0)/60:.1f} min")

    # Verificar dimensión de las features
    if features_dict:
        dim_feat = next(iter(features_dict.values())).shape
        print(f"Dimensión de features: {dim_feat}  (esperado: ({EMBED_DIM},))")

    size_mb = sum(v.numel() * 4 for v in features_dict.values()) / 1e6
    print(f"\n6. Guardando '{ARCHIVO_SALIDA}' ({size_mb:.0f} MB en RAM)...")
    torch.save(features_dict, ARCHIVO_SALIDA)
    print(f"   Tamaño en disco: {os.path.getsize(ARCHIVO_SALIDA)/1e6:.0f} MB")
    print(f"\n¡Listo! Usa '{ARCHIVO_SALIDA}' en el script de entrenamiento.")
    print(f"Verificación rápida:")
    if features_dict:
        k = next(iter(features_dict))
        print(f"  features_dict[{k}].shape = {features_dict[k].shape}")


if __name__ == "__main__":
    precalcular_features_surya()
