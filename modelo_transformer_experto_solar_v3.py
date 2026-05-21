"""
modelo_transformer_experto_solar_v3.py

Adapta el Transformer para el Experto Solar v7 (tendencia Dst).

Cambios respecto a v2:
  - Experto v7: input [B, 72, 1280] past + [B, 12, 1280] future.
    trend_embedding(3, 1280) aplicado sobre bloques de tendencia Dst pasada.
    Salida: softmax([p_baja, p_estable, p_sube]) 3-dim.
  - solar_ctx_proj  : Linear(3→d*n_kv)  en lugar de Linear(2→d*n_kv).
  - future_projection: Linear(3→d)       en lugar de Linear(2→d).
  - sec_sdo_wide    : [B, 72+H+12, 1280] en lugar de [B, H+24, 1280].
  - forward() recibe trend_horizons [B, H+1, 12] adicional.
"""

import math
import torch
import torch.nn as nn

from modelo_surya_mixto_v5 import RamaSDOConformer


# ==============================================================================
# CROSS-ATTENTION
# ==============================================================================
class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.attn    = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm    = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, kv, return_weights=False):
        attn_out, attn_w = self.attn(query, kv, kv,
                                     need_weights=return_weights,
                                     average_attn_weights=True)
        out = self.norm(query + self.dropout(attn_out))
        if return_weights:
            return out, attn_w
        return out


# ==============================================================================
# CODIFICACIÓN POSICIONAL
# ==============================================================================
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


# ==============================================================================
# MODELO PRINCIPAL
# ==============================================================================
class TransformerExpertoSolarV3(nn.Module):
    """
    Transformer que integra el Experto Solar v7 (tendencia Dst) con OMNI.

    El experto v7 procesa 72 tokens SDO pasados + trend_embedding + 12 tokens futuros.
    Aporta 3 probabilidades softmax([p_baja, p_estable, p_sube]) por instante.

    El checkpoint de Modelo4_19_7/experto_mejor.pth se carga con la estructura
    parcheada (clasificador 3-clases + trend_embedding + type_ids extendidos)
    antes de invocar load_state_dict.
    """

    def __init__(
        self,
        dim_img=1280,
        num_omni_features=15,
        d_model_experto=512,
        d_model=256,
        nhead=4,
        num_encoder_layers=2,
        dim_feedforward=512,
        dropout=0.40,
        dropout_experto=0.25,
        H=12,
        dst_media=0.0,
        dst_escala=1.0,
    ):
        super().__init__()
        self.H      = H
        self.dim_img = dim_img
        self.register_buffer('dst_media',  torch.tensor(float(dst_media)))
        self.register_buffer('dst_escala', torch.tensor(float(dst_escala)))

        # ── Experto Solar v7 ──────────────────────────────────────────────────
        # Base: RamaSDOConformer, luego parcheado igual que en 4_19_7
        self.experto_solar = RamaSDOConformer(
            dim_img=dim_img,
            d_model=d_model_experto,
            num_layers=2,
            nhead=8,
            conv_kernel_size=9,
            ff_expansion=4,
            dropout=dropout_experto,
        )
        # Patch clasificador: 2 clases → 3 clases
        self.experto_solar.clasificador = nn.Sequential(
            nn.Linear(d_model_experto, d_model_experto // 2),
            nn.LayerNorm(d_model_experto // 2),
            nn.GELU(),
            nn.Dropout(dropout_experto),
            nn.Linear(d_model_experto // 2, 3),
        )
        # Patch trend_embedding: embedding de tendencia (Bajando/Estable/Subiendo)
        self.experto_solar.trend_embedding = nn.Embedding(3, dim_img)
        nn.init.normal_(self.experto_solar.trend_embedding.weight, std=0.01)
        # Patch type_ids: 72 tokens past + 12 future (vs 12+12 del base)
        self.experto_solar.register_buffer(
            'type_ids',
            torch.tensor([0] * 72 + [1] * 12, dtype=torch.long)
        )

        # ── Proyección tokens OMNI pasados ────────────────────────────────────
        self.input_projection = nn.Linear(num_omni_features, d_model)

        # ── Proyección solar en T → 4 tokens K/V ─────────────────────────────
        # Entrada: 3 probs softmax (p_baja, p_estable, p_sube)
        self.n_solar_kv = 4
        self.solar_ctx_proj = nn.Sequential(
            nn.Linear(3, d_model * self.n_solar_kv),
            nn.LayerNorm(d_model * self.n_solar_kv),
            nn.GELU(),
        )

        # ── Cross-attention solar→OMNI ────────────────────────────────────────
        self.solar_cross_attn = CrossAttentionLayer(d_model, nhead, dropout=dropout)

        # ── Proyección tokens futuros: 3 probs → d_model ─────────────────────
        self.future_projection = nn.Sequential(
            nn.Linear(3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # ── Transformer Encoder ───────────────────────────────────────────────
        self.pos_encoding = PositionalEncoding(d_model, max_len=200, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu',
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )

        self.future_pos_embedding = nn.Parameter(torch.zeros(1, H, d_model))
        nn.init.trunc_normal_(self.future_pos_embedding, std=0.02)

        # ── Cross-attention: futuros (query) → memoria pasado (kv) ───────────
        self.cross_attention_future = CrossAttentionLayer(d_model, nhead, dropout=dropout)

        # ── Gate solar futuro ─────────────────────────────────────────────────
        self.solar_future_gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.regresor_final        = nn.Linear(d_model, 1)
        self.clasificador_tormenta = nn.Linear(d_model, 1)

        n_params      = sum(p.numel() for p in self.parameters())
        n_exp         = sum(p.numel() for p in self.experto_solar.parameters())
        n_transformer = n_params - n_exp
        print(f"TransformerExpertoSolarV3: {n_params:,} parámetros total")
        print(f"  Experto Solar v7    : {n_exp:,} params — RamaSDOConformer parcheado 3-clases d_model={d_model_experto}")
        print(f"  Transformer+XAttn   : {n_transformer:,} params — "
              f"omni_in={num_omni_features}, d_model={d_model}, "
              f"{num_encoder_layers} capas encoder, {nhead} heads, FFN={dim_feedforward}")
        print(f"  Señal solar         : 3 probs softmax([p_baja, p_estable, p_sube])")
        print(f"  Ventana SDO         : 72 tokens past + 12 future por horizonte")
        print(f"  Solar→OMNI XAttn    : Q=OMNI[100,d] × KV=solar[{self.n_solar_kv},d]")
        print(f"  Salida              : {H} horizontes (T+1..T+{H})")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _aplicar_trend(self, sdo_past_batch, trend_batch):
        """
        sdo_past_batch : [M, 72, 1280]
        trend_batch    : [M, 12]   — clases 0/1/2 por bloque de 6h
        Añade trend_embedding expandido a los 72 tokens.
        """
        t_emb    = self.experto_solar.trend_embedding(trend_batch)       # [M, 12, 1280]
        additive = torch.cat(
            [t_emb[:, i:i+1].expand(-1, 6, -1) for i in range(12)], dim=1
        )  # [M, 72, 1280]
        return sdo_past_batch + additive

    def _calcular_todas_probs(self, sec_sdo_wide, trend_horizons):
        """
        sec_sdo_wide  : [B, 72+H+12, 1280]  SDO T-71..T+H+12
        trend_horizons: [B, H+1, 12]  bloques de tendencia Dst para k=0..H

        Retorna:
          logits_global  [B, 3]
          probs_global   [B, 3]    softmax en T → K/V del encoder
          probs_futuras  [B, H, 3] softmax T+1..T+H → queries cross-attn
        """
        H = self.H
        B = sec_sdo_wide.size(0)

        # Slices de ventana SDO para cada horizonte k=0..H
        all_past   = [sec_sdo_wide[:, k    : k + 72, :] for k in range(H + 1)]
        all_future = [sec_sdo_wide[:, k+72 : k + 84, :] for k in range(H + 1)]

        # Aplicar trend_embedding a cada ventana pasada
        all_past_aug = []
        for k in range(H + 1):
            past_aug = self._aplicar_trend(all_past[k], trend_horizons[:, k, :])
            all_past_aug.append(past_aug)

        batch_past   = torch.cat(all_past_aug, dim=0)    # [B*(H+1), 72, 1280]
        batch_future = torch.cat(all_future,   dim=0)    # [B*(H+1), 12, 1280]

        logits_all, _ = self.experto_solar(batch_past, batch_future)  # [B*(H+1), 3]
        probs_all     = torch.softmax(logits_all, dim=-1)              # [B*(H+1), 3]

        logits_global = logits_all[:B]                                   # [B, 3]
        probs_global  = probs_all[:B]                                    # [B, 3]
        probs_futuras = probs_all[B:].view(H, B, 3).permute(1, 0, 2)   # [B, H, 3]

        return logits_global, probs_global, probs_futuras

    @torch.no_grad()
    def solar_metrics(self, sec_sdo_wide, sec_omni, trend_horizons):
        """Métricas de uso del experto solar (llamar en eval-mode)."""
        _, probs_global, probs_futuras = self._calcular_todas_probs(sec_sdo_wide, trend_horizons)
        B = sec_sdo_wide.size(0)

        x_omni   = self.input_projection(sec_omni)
        x_omni   = self.pos_encoding(x_omni)
        solar_kv = self.solar_ctx_proj(probs_global).view(B, self.n_solar_kv, -1)

        x_omni_after, attn_w = self.solar_cross_attn(x_omni, solar_kv, return_weights=True)
        enc_attn_std = float(attn_w.std(dim=-1).mean().item())

        memoria_pasado = self.transformer_encoder(x_omni_after)
        queries_futuro = self.future_projection(probs_futuras) + self.future_pos_embedding
        x_out          = self.cross_attention_future(queries_futuro, memoria_pasado)
        gate_out       = self.solar_future_gate(queries_futuro)
        gate_ratio     = float((gate_out.norm(dim=-1) /
                                (x_out.norm(dim=-1) + 1e-8)).mean().item())

        return {'enc_attn_std': enc_attn_std, 'gate_ratio': gate_ratio}

    def forward(self, sec_sdo_wide, sec_omni, trend_horizons):
        """
        sec_sdo_wide  : [B, 72+H+12, 1280]  SDO T-71..T+H+12
        sec_omni      : [B, 100, num_omni_features]
        trend_horizons: [B, H+1, 12]  clases de tendencia Dst (0=Bajando, 1=Estable, 2=Subiendo)

        Retorna:
          pred_dst       [B, H]
          logits_solar   [B, 3]
          logit_tormenta [B, H]
        """
        logits_solar, probs_global, probs_futuras = self._calcular_todas_probs(
            sec_sdo_wide, trend_horizons
        )

        x_omni   = self.input_projection(sec_omni)
        x_omni   = self.pos_encoding(x_omni)
        solar_kv = self.solar_ctx_proj(probs_global).view(
                       sec_omni.size(0), self.n_solar_kv, -1)
        x_omni   = self.solar_cross_attn(x_omni, solar_kv)
        memoria_pasado = self.transformer_encoder(x_omni)

        queries_futuro = self.future_projection(probs_futuras)
        queries_futuro = queries_futuro + self.future_pos_embedding

        x_out = self.cross_attention_future(queries_futuro, memoria_pasado)
        x_out = x_out + self.solar_future_gate(queries_futuro)

        delta_dst      = self.regresor_final(x_out).squeeze(-1)
        logit_tormenta = self.clasificador_tormenta(x_out).squeeze(-1)

        dst_t    = sec_omni[:, -1, 4] * self.dst_escala + self.dst_media
        pred_dst = delta_dst + dst_t.unsqueeze(1)

        return pred_dst, logits_solar, logit_tormenta


# ==============================================================================
# TEST RÁPIDO
# ==============================================================================
if __name__ == "__main__":
    H = 12
    modelo = TransformerExpertoSolarV3(H=H)
    B = 2
    sec_sdo_wide   = torch.randn(B, 72 + H + 12, 1280)
    sec_omni       = torch.randn(B, 100, 15)
    trend_horizons = torch.randint(0, 3, (B, H + 1, 12))

    pred, logits, logit_cls = modelo(sec_sdo_wide, sec_omni, trend_horizons)
    print(f"pred_dst       : {pred.shape}      (esperado [{B}, {H}])")
    print(f"logits_solar   : {logits.shape}    (esperado [{B}, 3])")
    print(f"logit_tormenta : {logit_cls.shape}  (esperado [{B}, {H}])")
    modelo.eval()
    m = modelo.solar_metrics(sec_sdo_wide, sec_omni, trend_horizons)
    print(f"solar_metrics  : enc_attn_std={m['enc_attn_std']:.4f}  gate_ratio={m['gate_ratio']:.4f}")
