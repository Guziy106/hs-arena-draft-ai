"""零 PyTorch 依赖的纯 NumPy Set-Transformer 前向推理引擎。

严格等价于 PyTorch 的 DraftPolicyValueNet (eval 模式)，单步推理约 1~2 ms，
与 PyTorch 数值误差 < 1e-5，彻底免去用户安装 PyTorch 的部署成本。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_SQRT_2 = math.sqrt(2.0)


def _gelu(x: np.ndarray) -> np.ndarray:
    """精确高斯误差函数 GELU（与 PyTorch nn.GELU(approximate='none') 一致）。"""
    # 使用快速高精度 erf 向量化实现（scipy 非必需，纯 numpy 精度 < 1.5e-7）
    z = x / _SQRT_2
    sign = np.sign(z)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    y = 1.0 - (
        (
            (((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
            - 0.284496736
        )
        * t
        + 0.254829592
    ) * t * np.exp(-az * az)
    erf_z = sign * y
    return (0.5 * x * (1.0 + erf_z)).astype(np.float32)


def _layer_norm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return x @ weight.T + bias


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class NumpyDraftPolicyNet:
    """纯 NumPy 实现的 DraftPolicyValueNet 推理器。"""

    def __init__(
        self,
        weights: dict[str, np.ndarray],
        config: dict[str, Any],
        text_embeddings: np.ndarray,
    ) -> None:
        self.w = weights
        self.cfg = config
        self.text_emb = np.asarray(text_embeddings, dtype=np.float32)
        self.d_model = int(config["d_model"])
        self.n_heads = int(config["n_heads"])
        self.n_layers = int(config["n_layers"])
        self.head_dim = self.d_model // self.n_heads

    @classmethod
    def load(
        cls,
        npz_path: str | Path,
        text_embeddings: np.ndarray,
    ) -> "NumpyDraftPolicyNet":
        data = np.load(str(npz_path), allow_pickle=False)
        cfg = json.loads(str(data["__model_config_json__"].item()))
        weights = {k: data[k].astype(np.float32) for k in data.files if k != "__model_config_json__"}
        return cls(weights=weights, config=cfg, text_embeddings=text_embeddings)

    def _encode_block_a(self, card_idx: np.ndarray, static_feats: np.ndarray) -> np.ndarray:
        t_emb = self.text_emb[card_idx]
        id_emb = self.w["card_id_embedding.weight"][card_idx]
        x = np.concatenate([t_emb, id_emb, static_feats], axis=-1)
        x = _linear(x, self.w["block_a_proj.0.weight"], self.w["block_a_proj.0.bias"])
        x = _layer_norm(x, self.w["block_a_proj.1.weight"], self.w["block_a_proj.1.bias"])
        return _gelu(x)

    def _proj_mlp(self, x: np.ndarray, prefix: str) -> np.ndarray:
        x = _linear(x, self.w[f"{prefix}.0.weight"], self.w[f"{prefix}.0.bias"])
        x = _layer_norm(x, self.w[f"{prefix}.1.weight"], self.w[f"{prefix}.1.bias"])
        x = _gelu(x)
        return _linear(x, self.w[f"{prefix}.3.weight"], self.w[f"{prefix}.3.bias"])

    def _self_attn(
        self,
        x: np.ndarray,  # [S, D]
        pad_mask: np.ndarray,  # [S] bool, True = ignore
        layer_idx: int,
    ) -> np.ndarray:
        p = f"encoder.layers.{layer_idx}.self_attn"
        qkv = _linear(x, self.w[f"{p}.in_proj_weight"], self.w[f"{p}.in_proj_bias"])
        q, k, v = np.split(qkv, 3, axis=-1)

        seq_len = x.shape[0]
        # [H, S, Hd]
        q = q.reshape(seq_len, self.n_heads, self.head_dim).transpose(1, 0, 2)
        k = k.reshape(seq_len, self.n_heads, self.head_dim).transpose(1, 0, 2)
        v = v.reshape(seq_len, self.n_heads, self.head_dim).transpose(1, 0, 2)

        scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(self.head_dim)
        if pad_mask is not None and np.any(pad_mask):
            scores = np.where(pad_mask[None, None, :], -1e9, scores)

        attn = _softmax(scores, axis=-1)
        out = (attn @ v).transpose(1, 0, 2).reshape(seq_len, self.d_model)
        return _linear(out, self.w[f"{p}.out_proj.weight"], self.w[f"{p}.out_proj.bias"])

    def _transformer_layer(
        self,
        x: np.ndarray,  # [S, D]
        pad_mask: np.ndarray,
        layer_idx: int,
    ) -> np.ndarray:
        p = f"encoder.layers.{layer_idx}"
        # Pre-Norm Multi-Head Self-Attention
        h = _layer_norm(x, self.w[f"{p}.norm1.weight"], self.w[f"{p}.norm1.bias"])
        x = x + self._self_attn(h, pad_mask, layer_idx)
        # Pre-Norm FFN
        h = _layer_norm(x, self.w[f"{p}.norm2.weight"], self.w[f"{p}.norm2.bias"])
        ff = _linear(h, self.w[f"{p}.linear1.weight"], self.w[f"{p}.linear1.bias"])
        ff = _gelu(ff)
        ff = _linear(ff, self.w[f"{p}.linear2.weight"], self.w[f"{p}.linear2.bias"])
        return x + ff

    def forward_single(
        self,
        *,
        global_ctx: np.ndarray,  # [31]
        drafted_card_idx: np.ndarray,  # [L]
        drafted_static: np.ndarray,  # [L, 62]
        drafted_block_b: np.ndarray,  # [L, 16]
        drafted_mask: np.ndarray,  # [L] bool
        cand_card_idx: np.ndarray,  # [3]
        cand_static: np.ndarray,  # [3, 62]
        cand_block_b: np.ndarray,  # [3, 16]
        cand_inter: np.ndarray,  # [3, 16]
        legal_mask: np.ndarray | None = None,  # [3] bool
        cand_pkg_card_idx: np.ndarray | None = None,  # [3, K]
        cand_pkg_static: np.ndarray | None = None,  # [3, K, 62]
        cand_pkg_block_b: np.ndarray | None = None,  # [3, K, 16]
        cand_pkg_mask: np.ndarray | None = None,  # [3, K] bool
    ) -> tuple[np.ndarray, float]:
        """单步抓牌前向推理，返回 (logits [3], value float)。"""
        role_w = self.w["role_embedding.weight"]
        tn_w = self.w["token_norm.weight"]
        tn_b = self.w["token_norm.bias"]

        # 1. [CLS]
        cls_h = _linear(
            global_ctx[None, :],
            self.w["global_cls_proj.0.weight"],
            self.w["global_cls_proj.0.bias"],
        )
        cls_h = _layer_norm(
            cls_h,
            self.w["global_cls_proj.1.weight"],
            self.w["global_cls_proj.1.bias"],
        )
        cls_h = _gelu(cls_h)
        cls_tok = _layer_norm(cls_h + role_w[0:1], tn_w, tn_b)

        # 2. 已选卡组 Tokens
        d_a = self._encode_block_a(drafted_card_idx, drafted_static)
        d_b = self._proj_mlp(drafted_block_b, "block_b_proj")
        d_tok = _layer_norm(d_a + d_b + role_w[1:2], tn_w, tn_b)

        # 3. 3 张候选卡 Tokens（含 Pick 1 传说首抓包配牌均值池化残差）
        c_a = self._encode_block_a(cand_card_idx, cand_static)
        c_b = self._proj_mlp(cand_block_b, "block_b_proj")
        c_i = self._proj_mlp(cand_inter, "cand_inter_proj")
        c_sum = c_a + c_b + c_i + role_w[2:3]
        if (
            cand_pkg_mask is not None
            and cand_pkg_card_idx is not None
            and cand_pkg_static is not None
            and cand_pkg_block_b is not None
            and "pkg_extra_proj.weight" in self.w
        ):
            p_a = self._encode_block_a(cand_pkg_card_idx, cand_pkg_static)
            p_tok = p_a + self._proj_mlp(cand_pkg_block_b, "block_b_proj")
            m = cand_pkg_mask.astype(bool)[..., None].astype(np.float32)
            denom = np.maximum(m.sum(axis=1), 1.0)
            pkg_pooled = (p_tok * m).sum(axis=1) / denom
            has_pkg = cand_pkg_mask.astype(bool).any(axis=-1, keepdims=True).astype(np.float32)
            c_sum = (
                c_sum
                + _linear(
                    pkg_pooled,
                    self.w["pkg_extra_proj.weight"],
                    self.w["pkg_extra_proj.bias"],
                )
                * has_pkg
            )
        c_tok = _layer_norm(c_sum, tn_w, tn_b)

        # 拼接序列：[CLS, drafted_0..L-1, cand_0..2]
        max_l = drafted_card_idx.shape[0]
        seq = np.concatenate([cls_tok, d_tok, c_tok], axis=0)
        pad_mask = np.concatenate(
            [
                np.zeros((1,), dtype=bool),
                ~drafted_mask.astype(bool),
                np.zeros((3,), dtype=bool),
            ],
            axis=0,
        )

        out = seq
        for layer_idx in range(self.n_layers):
            out = self._transformer_layer(out, pad_mask, layer_idx)

        cls_out = out[0]  # [D]
        cand_out = out[1 + max_l :]  # [3, D]

        cls_rep = np.broadcast_to(cls_out[None, :], (3, self.d_model))
        actor_in = np.concatenate([cand_out, cls_rep], axis=-1)
        ah = _linear(actor_in, self.w["actor_head.0.weight"], self.w["actor_head.0.bias"])
        ah = _gelu(ah)
        logits = _linear(ah, self.w["actor_head.3.weight"], self.w["actor_head.3.bias"]).squeeze(-1)

        if legal_mask is not None:
            logits = np.where(legal_mask.astype(bool), logits, -1e9)

        vh = _linear(cls_out[None, :], self.w["value_head.0.weight"], self.w["value_head.0.bias"])
        vh = _gelu(vh)
        val = float(_linear(vh, self.w["value_head.2.weight"], self.w["value_head.2.bias"]).item())
        return logits.astype(np.float32), val

    def encode_pool_tokens(
        self,
        *,
        global_ctx: np.ndarray,  # [31]
        card_idx: np.ndarray,  # [L]
        card_static: np.ndarray,  # [L, 62]
        card_block_b: np.ndarray,  # [L, 16]
        card_inter: np.ndarray,  # [L, 16]
        pool_mask: np.ndarray,  # [L] bool (True=有效)
    ) -> tuple[np.ndarray, np.ndarray]:
        """复用冻结 BC 主干将 [CLS, pool_0..L-1] 送入 Set-Transformer，返回 (cls_out [D], card_out [L, D])。"""
        role_w = self.w["role_embedding.weight"]
        tn_w = self.w["token_norm.weight"]
        tn_b = self.w["token_norm.bias"]

        cls_h = _linear(
            global_ctx[None, :],
            self.w["global_cls_proj.0.weight"],
            self.w["global_cls_proj.0.bias"],
        )
        cls_h = _layer_norm(
            cls_h,
            self.w["global_cls_proj.1.weight"],
            self.w["global_cls_proj.1.bias"],
        )
        cls_h = _gelu(cls_h)
        cls_tok = _layer_norm(cls_h + role_w[0:1], tn_w, tn_b)

        c_a = self._encode_block_a(card_idx, card_static)
        c_b = self._proj_mlp(card_block_b, "block_b_proj")
        c_i = self._proj_mlp(card_inter, "cand_inter_proj")
        c_tok = _layer_norm(c_a + c_b + c_i + role_w[2:3], tn_w, tn_b)

        seq = np.concatenate([cls_tok, c_tok], axis=0)  # [1 + L, D]
        pad_mask = np.concatenate(
            [np.zeros((1,), dtype=bool), ~pool_mask.astype(bool)],
            axis=0,
        )

        out = seq
        for layer_idx in range(self.n_layers):
            out = self._transformer_layer(out, pad_mask, layer_idx)

        return out[0].astype(np.float32), out[1:].astype(np.float32)


class NumpyCutHead:
    """纯 NumPy 实现的轻量逐卡删牌头（CutHead），复用冻结 BC 主干零额外内存。"""

    def __init__(self, weights: dict[str, np.ndarray], config: dict[str, Any]) -> None:
        self.w = weights
        self.cfg = config
        self.use_cls_context = bool(config.get("use_cls_context", True))
        self.use_extra_features = bool(config.get("use_extra_features", True))

    @classmethod
    def load(cls, npz_path: str | Path) -> "NumpyCutHead":
        data = np.load(str(npz_path), allow_pickle=False)
        cfg = json.loads(str(data["__head_config_json__"].item()))
        weights = {k: data[k].astype(np.float32) for k in data.files if k != "__head_config_json__"}
        return cls(weights=weights, config=cfg)

    def forward_single(
        self,
        backbone: NumpyDraftPolicyNet,
        *,
        global_ctx: np.ndarray,  # [31]
        card_idx: np.ndarray,  # [L]
        card_static: np.ndarray,  # [L, 62]
        card_block_b: np.ndarray,  # [L, 16]
        card_inter: np.ndarray,  # [L, 16]
        card_extra: np.ndarray,  # [L, 14]
        pool_mask: np.ndarray,  # [L] bool
    ) -> np.ndarray:
        """返回每张卡的 cut_logits [L]（值越大越建议删除，padding 位置为 -1e9）。"""
        cls_out, card_out = backbone.encode_pool_tokens(
            global_ctx=global_ctx,
            card_idx=card_idx,
            card_static=card_static,
            card_block_b=card_block_b,
            card_inter=card_inter,
            pool_mask=pool_mask,
        )
        parts = [card_out]
        if self.use_cls_context:
            cls_rep = np.broadcast_to(cls_out[None, :], card_out.shape)
            parts.append(cls_rep)
        if self.use_extra_features:
            parts.append(card_extra.astype(np.float32))
        feats = np.concatenate(parts, axis=-1)

        # Linear -> LayerNorm -> GELU -> (Dropout eval no-op) -> Linear
        h = _linear(feats, self.w["0.weight"], self.w["0.bias"])
        h = _layer_norm(h, self.w["1.weight"], self.w["1.bias"])
        h = _gelu(h)
        logits = _linear(h, self.w["4.weight"], self.w["4.bias"]).squeeze(-1)
        logits = np.where(pool_mask.astype(bool), logits, -1e9)
        return logits.astype(np.float32)
