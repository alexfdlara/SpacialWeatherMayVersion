"""
modelo_surya_mixto_v5.py — Experto Solar Conformer puro.

Motivación del cambio respecto a v4:
  v4 usaba Conv1D → BiLSTM → Transformer. BiLSTM y Transformer modelan
  dependencias secuenciales de forma solapada, y el bottleneck BiLSTM
  comprimía la representación antes de que el Transformer pudiera explotarla.

  El Conformer integra el procesado local (conv) y global (atención) dentro
  del mismo bloque de forma más principiada:
      FF(½) → MHSA → ConvModule → FF(½) → LN
  La conv depthwise captura la localidad que hacía la BiLSTM sin crear un
  cuello de botella artificial previo a la atención.

Arquitectura:
  Linear(1280→d_model) + LN
  → prepend CLS + Type Embedding + PE sinusoidal
  → N × ConformerBlock
  → CLS token → LN → clasificador [B, 2]

Hiperparámetros por defecto (instancia de entrenamiento):
  d_model=512, nhead=8, num_layers=2, conv_kernel_size=9, dropout=0.15
  → ~13M parámetros (vs ~5M de v4)

Cambio respecto a versión anterior:
  BatchNorm1d → LayerNorm en ConvModule. BN con batch_size=16 y T=25
  solo tiene 400 muestras por canal para estimar estadísticas, lo que
  produce running stats ruidosas en las primeras épocas y puede matar
  el gradiente en combinación con AMP.
"""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class FeedForwardModule(nn.Module):
    """Módulo FF del Conformer con factor ½ (macaron style)."""
    def __init__(self, d_model, expansion=4, dropout=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + 0.5 * self.net(self.ln(x))


class ConvModule(nn.Module):
    """Módulo de convolución del Conformer: pointwise → GLU → depthwise → LN → GELU → pointwise."""
    def __init__(self, d_model, kernel_size, dropout=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        # Pointwise expand + GLU: (d_model → 2·d_model) → GLU → d_model
        self.pointwise_expand = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        # Depthwise conv: cada canal por separado, captura localidad temporal
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=kernel_size // 2, groups=d_model,
        )
        # LayerNorm en lugar de BatchNorm: más estable con batch pequeño y AMP
        self.ln_conv = nn.LayerNorm(d_model)
        self.act = nn.GELU()
        # Pointwise project back
        self.pointwise_proj = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, d_model)  — posición 0 es el CLS token
        residual = x
        x = self.ln(x).transpose(1, 2)            # (B, d_model, T)
        x = self.glu(self.pointwise_expand(x))     # (B, d_model, T)

        x = self.depthwise(x)                          # (B, d_model, T)

        x = x.transpose(1, 2)                     # (B, T, d_model)
        x = self.act(self.ln_conv(x)).transpose(1, 2)  # (B, d_model, T)
        x = self.dropout(self.pointwise_proj(x))  # (B, d_model, T)
        return residual + x.transpose(1, 2)       # (B, T, d_model)


class ConformerBlock(nn.Module):
    """Bloque Conformer completo: FF(½) → MHSA → Conv → FF(½) → LN."""
    def __init__(self, d_model, nhead, conv_kernel_size, ff_expansion=4, dropout=0.1):
        super().__init__()
        self.ff1     = FeedForwardModule(d_model, ff_expansion, dropout)
        self.attn_ln = nn.LayerNorm(d_model)
        # dropout interno de MHA ya cubre la regularización de la atención
        self.attn    = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.conv    = ConvModule(d_model, conv_kernel_size, dropout)
        self.ff2     = FeedForwardModule(d_model, ff_expansion, dropout)
        self.final_ln = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.ff1(x)
        # MHSA con pre-norm + residual (sin dropout extra — MHA lo aplica internamente)
        x_ln = self.attn_ln(x)
        attn_out, _ = self.attn(x_ln, x_ln, x_ln)
        x = x + attn_out
        x = self.conv(x)
        x = self.ff2(x)
        return self.final_ln(x)


class RamaSDOConformer(nn.Module):
    """
    Experto Solar basado en Conformer puro.

    Parámetros:
      dim_img         — dimensión de las features Surya por token (1280).
      d_model         — dimensión interna.
      num_layers      — número de bloques Conformer.
      nhead           — heads de atención.
      conv_kernel_size— kernel de la conv depthwise (cubre ±k//2 tokens).
      ff_expansion    — factor de expansión del FFN (default 4).
      dropout         — dropout compartido.
    """
    def __init__(self, dim_img=1280, d_model=256, num_layers=2,
                 nhead=4, conv_kernel_size=9, ff_expansion=4, dropout=0.1):
        super().__init__()

        # ── Proyección de entrada: Conv1D(k=3) integra localidad temporal ──
        # Linear(1280→d_model) mezcla solo dimensiones dentro de cada timestep;
        # Conv1D(k=3) mezcla también timesteps vecinos (t-1,t,t+1), creando
        # representaciones sensibles a la evolución local del estado solar.
        self.input_conv = nn.Conv1d(dim_img, d_model, kernel_size=3, padding=1)
        self.input_bn   = nn.BatchNorm1d(d_model)
        self.input_act  = nn.GELU()
        self.input_drop = nn.Dropout(dropout)

        # ── Type embedding (0=past, 1=future) ──
        self.type_embedding = nn.Embedding(2, d_model)
        nn.init.trunc_normal_(self.type_embedding.weight, std=0.02)
        type_ids = torch.tensor([0] * 12 + [1] * 12, dtype=torch.long)
        self.register_buffer('type_ids', type_ids)

        # ── PE sinusoidal ──
        self.pos_encoding = PositionalEncoding(d_model, max_len=201, dropout=dropout)

        # ── Bloques Conformer ──
        self.conformer = nn.ModuleList([
            ConformerBlock(d_model, nhead, conv_kernel_size, ff_expansion, dropout)
            for _ in range(num_layers)
        ])

        self.pool_norm = nn.LayerNorm(d_model)

        # ── Clasificador ordinal [trans, storm] ──
        self.clasificador = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

    def forward(self, sec_img, sec_futuro):
        """
        sec_img    : (B, 12, 1280)  SDO T-11..T
        sec_futuro : (B, 12, 1280)  SDO T+1..T+12

        Retorna:
          logits_T : (B, 2)       logits ordinales [trans, storm]
          pooled   : (B, d_model) representación del CLS token
        """
        B = sec_img.size(0)
        x = torch.cat([sec_img, sec_futuro], dim=1)              # (B, 24, 1280)
        x = self.input_conv(x.transpose(1, 2))                   # (B, d_model, 24)
        x = self.input_drop(self.input_act(self.input_bn(x))).transpose(1, 2)  # (B, 24, d_model)

        type_emb = self.type_embedding(self.type_ids)
        x = x + type_emb.unsqueeze(0)

        x = self.pos_encoding(x)

        for block in self.conformer:
            x = block(x)

        pooled   = self.pool_norm(x.mean(dim=1))       # (B, d_model) — mean sobre los 24 tokens SDO
        logits_T = self.clasificador(pooled)           # (B, 2)

        return logits_T, pooled


if __name__ == "__main__":
    modelo = RamaSDOConformer(dim_img=1280, d_model=256, num_layers=2,
                              nhead=4, conv_kernel_size=9, dropout=0.35)
    sec_past   = torch.randn(4, 12, 1280)
    sec_future = torch.randn(4, 12, 1280)
    logits, pooled = modelo(sec_past, sec_future)
    print(f"logits_T : {logits.shape}  (esperado [4, 2])")
    print(f"pooled   : {pooled.shape}  (esperado [4, 256])")

    n_total = sum(p.numel() for p in modelo.parameters())
    n_conf  = sum(p.numel() for n, p in modelo.named_parameters() if 'conformer' in n)
    print(f"\nParametros totales  : {n_total:,}")
    print(f"     Conformer blocks: {n_conf:,}")
