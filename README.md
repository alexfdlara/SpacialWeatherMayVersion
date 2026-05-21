# Geomagnetic Storm Prediction Pipeline (Dst T+6h)

End-to-end pipeline for predicting the Dst index 6 hours ahead, combining solar wind data (OMNI) and solar imagery from SDO processed by the Surya-1.0 vision model (NASA-IBM).

**Best result:** RMSE = **8.50 nT**, R² = **0.745** (+25.1% vs persistence) — `5_19_6` seed 0 with frozen Expert v7.

---

## Execution sequence

```
1_01  →  2_12  →  3_23.1  →  4_19_7  →  5_19_6
```

Each script produces the files required by the next one. Steps 1–3 need to be run only once. Steps 4 and 5 are the active experimental cycle.

---

## Script descriptions

### 1. `1_01_descargar_omni_masivo.py`
**Bulk historical download of OMNI data (2010–2021) from NASA CDAWeb.**

- Uses SunPy/Fido to query the `OMNI2_H0_MRG1HR` dataset (hourly resolution).
- Downloads in 6-month blocks to match CDAWeb CDF granularity and avoid timeouts.
- Cleans fill values per-column (e.g. velocity > 9000 km/s, B_total > 900 nT) and interpolates short gaps (≤ 5h).
- Progressive saving: if interrupted, resumes from the last saved date.
- Variables extracted: `Bz_nT`, `Vel_Viento_km_s`, `Densidad_Protones_N_cm3`, `Temperatura_K`, `Dst_index`, `Presion_Flujo_nPa`, `By_nT`, `B_total_nT`, `AE_index`, `Ratio_Alfa_Proton`, `Plasma_Beta`, `Mach_Alfven`, `F107_solar`.

**Output:** `OMNI_Historico_Masivo.csv` — 104,598 hourly rows (2010–2021), 14 columns.

---

### 2. `2_12_alinear_dataset_mejorado.py`
**Temporal alignment of OMNI ↔ SDO data with solar wind travel-time correction.**

- Computes the Sun-to-Earth transit time (≈ 148.5M km / V) with a dynamic pressure correction: denser plasma regions slow the solar wind, increasing the real arrival time.
- For each OMNI hour, finds the nearest SDO image (tolerance ≤ 6h) by reading the real timestamps from the AWS S3 zarr store (`sdomlv2.zarr`).
- Processes year by year (2010–2021) with a ±5-day margin at year boundaries to avoid data loss.

**Input:** `OMNI_Historico_Masivo.csv` + SDO zarr on AWS S3  
**Output:** `Dataset_Masivo_Alineado_Mejorado_2010_2021.csv` — 96,025 valid windows, 21 columns.

---

### 3. `3_23.1_precalcular_features_surya.py`
**Solar visual feature extraction using Surya-1.0 (HelioSpectFormer, 366M params). Run only once.**

- Loads the pretrained Surya-1.0 model (NASA-IMPACT) for multi-channel solar prediction (8 AIA + 5 HMI = 13 channels).
- For each dataset entry, feeds a frame pair (t-60min, t=0) to the encoder and extracts a 1280-dimensional feature vector via average pooling over the last encoder block (decoder discarded).
- Applies Surya's official normalization: signum-log + StandardScaler (parameters from `scalers.yaml`).
- Positional embeddings are bilinearly interpolated from 256×256 (pretraining resolution) to 32×32 (inference resolution over 512px zarr).
- Producer-consumer multithreaded pipeline: 12 parallel S3 workers feed the GPU to maximize throughput.

**Additional requirement:** `pip install git+https://github.com/NASA-IMPACT/Surya.git` + weights `Surya-1.0/surya.366m.v1.pt`  
**Input:** `Dataset_Masivo_Alineado_Mejorado_2010_2021.csv` + AIA and HMI zarr on AWS S3  
**Output:** `features_surya_precalculadas.pt` — dictionary `{(year, zarr_idx): tensor[1280]}`, ~4–6 GB.

---

### 4. `4_19_7_expertosolar_dst.py`
**Solar Expert training: Dst trend classifier from SDO imagery (v7 — active).**

Trains `RamaSDOConformer` (v5, Conformer architecture) to classify the Dst tendency at horizon T+9h:
- **ΔDst = Dst[T+9h] − Dst[T]** → 3 mutually exclusive classes: **Falling** (ΔDst < −15 nT) / **Stable** / **Rising** (ΔDst > +15 nT).

The expert classifies the **present solar state** from SDO images, not the future. The imagery window [T-71h..T+12h] implicitly carries information about upcoming OMNI conditions due to the solar wind travel-time alignment built into the dataset.

**Architecture** (`modelo_surya_mixto_v5.py`):
```
sdo_past [B, 72, 1280] + trend_embedding(trend_blocks [B, 12]) → additive [B, 72, 1280]
  → [B, 72, 1280] summed  (past context with Dst history)
sdo_future [B, 12, 1280]
  → cat → [B, 84, 1280]
  → Conv1D(1280→512, k=3) + BatchNorm1d + GELU + Dropout
  → Type Embedding (0=past, 1=future) + Sinusoidal PE
  → 2 × ConformerBlock: FF(½) → MHSA(nhead=8) → ConvModule(LN+depthwise k=9) → FF(½) → LN
  → mean pooling → LN → [B, 512]
  → classifier Linear(512→256) + LN + GELU + Dropout → Linear(256→3)
~14M parameters
```

**Training details:**
- Loss: CrossEntropyLoss with class weights [3, 1, 2] (Falling / Stable / Rising).
- No WeightedRandomSampler — natural class distribution.
- Bias init calibrated to train-set prevalence to avoid early ACC oscillation.
- Splits: train 70% / val 10% / test 20%, contiguous blocks, 106h gap between splits.
- Checkpoint metric: best AUC_falling (val). Early stopping patience = 40.
- LR: linear warmup 5 epochs + CosineAnnealing to η_min = 5e-7.
- Config: EPOCHS=30, BATCH=32, dropout=0.30, LR=1e-4, wd=5e-3.

**Best result (epoch 17):** AUC_falling = 0.7218, AUC_rising = 0.7519, F1_macro = 0.361, ACC = 0.886.

**Input:** `Dataset_Masivo_Alineado_Mejorado_2010_2021.csv` + `features_surya_precalculadas.pt`  
**Output:** `Modelo4_19_7/experto_mejor.pth` — dict `{modelo_state_dict, epoch, metricas_val}`.

---

### 5. `5_19_6_transformer_desde_experto.py`
**Dst T+1h..T+12h Transformer with frozen Solar Expert v7 (active).**

Loads the Expert v7 frozen and trains `TransformerExpertoSolarV3` to predict multi-horizon Dst.

**Architecture** (`modelo_transformer_experto_solar_v3.py`):
```
sec_sdo_wide [B, 96, 1280]  (T-71h..T+24h)
  → Expert Solar FROZEN (RamaSDOConformer v7, patched: 3-class classifier + trend_embedding)
      forward for T, T+1..T+12: → solar_probs [B, H+1, 3]  (softmax [p_falling, p_stable, p_rising])

sec_omni [B, 100, 15]  (15 features: 8 base + Ey, Pdyn, ΔDst, B_total, AE, Beta, Mach — all log/sign-log)
  → input_projection → [B, 100, d_model]
  → x_omni[:, -1, :] += solar_ctx_proj(solar_probs[:, 0, :])   (solar at T injected at position T)
  → Sinusoidal PE + TransformerEncoder ×2 → past_memory [B, 100, d_model]

solar_probs[:, 1:, :] [B, 12, 3] → future_projection → queries_future [B, 12, d_model]
  → CrossAttention(q=queries_future, kv=past_memory) → [B, 12, d_model]
  → + solar_future_gate(queries_future)   (additive residual)
  → Linear(d_model→1) → delta_dst [B, 12]
  → pred_dst = delta_dst + Dst_T   (skip residual anchored to real Dst at T)

Also returns logit_storm [B, 12] from an auxiliary classification head (Dst ≤ −50 nT).

d_model=256, nhead=4, FFN=512  |  ~1.66M trainable parameters
```

**Training details:**
- Loss: weighted SmoothL1 by severity (underestimation ×2, Dst ≤ -100 nT ×4) + 0.3 × BCEWithLogitsLoss(pos_weight=20) for auxiliary storm classifier.
- 15 OMNI features with StandardScaler fitted only on the train split.
- Input noise augmentation: Gaussian noise σ=0.02 on normalized OMNI features.
- Splits: identical to Expert v7 (same seed, same blocks).
- No WeightedRandomSampler.
- Checkpoint metric: best R²_val at T+6h. Early stopping patience = 8.
- LR: linear warmup 3 epochs + CosineAnnealing to η_min = 1e-6.
- Config: EPOCHS=40, BATCH=32, dropout=0.40, LR=5e-5, wd=2e-2.
- Final evaluation: RMSE and R² global + per-severity breakdown (Quiet/Moderate/Severe) + operational metrics (POD, FAR, F1 at Dst ≤ -50 nT) + Conformal Prediction (calibrated on VAL).

**Best result (seed 0, epoch 7):** RMSE = **8.50 nT**, R² = **0.745**, POD = 53.6%, FAR = 28.9%, F1 = 0.61. Conformal 95%: ±19.73 nT, coverage 97.2%.

**Input:** `Dataset_Masivo_Alineado_Mejorado_2010_2021.csv` + `features_surya_precalculadas.pt` + `Modelo4_19_7/experto_mejor.pth`  
**Output:** `Modelo5_19_8/modelo_5_19_6_seed{N}_mejor_val.pth`

---

## Architecture files

| File | Used by | Description |
|---|---|---|
| `modelo_surya_mixto_v5.py` | `4_19_7`, `5_19_6` | `RamaSDOConformer`: Conv1D + Type Emb + 2×Conformer, ~14M params |
| `modelo_transformer_experto_solar_v3.py` | `5_19_6` | `TransformerExpertoSolarV3`: OMNI encoder + cross-attention on solar queries |

---

## Generated data files (not included in the repository)

| File | Generated by | Approx. size |
|---|---|---|
| `OMNI_Historico_Masivo.csv` | Step 1 | ~50 MB |
| `Dataset_Masivo_Alineado_Mejorado_2010_2021.csv` | Step 2 | ~100 MB |
| `features_surya_precalculadas.pt` | Step 3 | ~4–6 GB |
| `Modelo4_19_7/experto_mejor.pth` | Step 4 | ~50 MB |
| `Modelo5_19_8/modelo_5_19_6_seed{N}_mejor_val.pth` | Step 5 | ~50 MB/ckpt |

---

## Main dependencies

```
torch, torchvision
numpy, pandas, scikit-learn
sunpy, s3fs, zarr, pyyaml
surya  # pip install git+https://github.com/NASA-IMPACT/Surya.git
```

---

## Temporal split design

All splits use the same strategy to prevent temporal leakage:
1. **Test** block: chosen among 25 candidates as the contiguous block whose storm rate is closest to the global rate.
2. **Val** block: placed immediately before test (or after if it doesn't fit), with a **106h gap** on both sides.
3. **Train**: everything else (non-contiguous).
4. Seed `np.random.default_rng(42)` — fully reproducible.

---

## Key implementation details

### OMNI features (15 total)
| Group | Columns |
|---|---|
| Base (8) | `Bz_nT`, `Vel_Viento_km_s`, `Densidad_Protones_N_cm3`, `Temperatura_K`, `Dst_index`, `By_nT`, `Ratio_Alfa_Proton`, `F107_solar` |
| Derived (7) | `Ey` (sign-log), `Pdyn` (log1p), `ΔDst`, `B_total_nT` (log1p), `AE_index` (log1p), `Plasma_Beta` (log1p), `Mach_Alfven` (log1p) |

All normalized with `StandardScaler` fitted exclusively on the train split.

### Surya-1.0 — feature extraction
- Input: frame pair (t-60min, t=0), 13 channels (8 AIA + 5 HMI), 512×512 resolution.
- Feature: average spatial pooling of the last encoder block (1280-dim). Prediction output discarded.
- Positional embeddings bilinearly interpolated from 256×256 (pretraining) to 32×32 (inference).
- Normalization: signum-log + StandardScaler from Surya's `scalers.yaml`.

### Solar wind travel-time correction (Script 2)
```
t_travel = (148.5e6 km / V) × (1 + 0.15 × (P − P_mean) / P_std)
```
Denser plasma decelerates the solar wind, increasing the real arrival time.

### Dynamic pressure label (Expert v7)
```
P_dyn = 1.6726e-6 × N × V²   (nPa, N in cm⁻³, V in km/s)
```
Used only for structural compatibility in Dataset4_19; the Expert v7 trains on ΔDst, not P_dyn.
