# -*- coding: utf-8 -*-
"""
infer_mini.py
Quant-GPT 轻量级自回归模型 —— 四分类单模型推理 / 异构多模型融合 / 每日截面评估引擎
完全适配 train.py (SEP_ID=63, TARGET_OFFSET=0, NUM_CLASSES=4, 1=可买H>2%):
  - 自动从 Checkpoint 同步 vocab_cfg 与 model_cfg (同时兼容旧版二分类/新版四分类权重)
  - 自动识别验证模式 (290列含真实标签 0..3) 与实盘盲测模式 (289列末列为63, 或290列末列填-1)
  - 输出逐类 Precision/Recall 汇总 + Class 1 每日截面 Top3/5/10/20/1% + Top10 不可买漏入拆解
  - 严格对齐 id0, id1, id2，导出 p_cls_0~3、prob_pos、prob_cond_buyable、daily_rank
"""

import os
import sys
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm

# 开启 Ampere+ 架构 TF32 矩阵乘法加速
torch.set_float32_matmul_precision('high')


# ==============================================================================
# 1. 推理与融合配置
# ==============================================================================
class InferConfig:
    # === [A] 路径与模型权重配置 ===
    base_dir: str = r"../tmp"

    # 支持单模型或多模型加权融合，格式: (权重文件路径, 权重系数)
    ckpt_files: list = [
        ("ckpt_mini_4cls.pth", 1.0),
    ]
    val_parquet: str = "ds_16d_val.parquet"
    output_csv: str = "pred_mini_4cls.csv"

    # === [B] 融合与输出表配置 ===
    ensemble_mode: str = "prob"              # 'prob': 概率加权平均 (推荐) | 'logit': Logit加权平均后Softmax
    pos_class_idx: int = 1                   # 主目标类别: 1 = 可买 & H > 2%
    save_all_class_probs: bool = True        # True: 导出 p_cls_0 ~ p_cls_3 全部四类概率
    save_submodel_probs: bool = True         # 多模型融合时顺带保留各子模型 prob_m0, prob_m1, ...
    float_precision: int = 6

    # === [C] 推理硬件参数 ===
    batch_size: int = 512
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'


cfg = InferConfig()


# ==============================================================================
# 2. 模型骨干定义 (与 train.py 100% 对齐，按 ckpt 元数据自动重建)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.w1 = nn.Linear(in_features, hidden_features, bias=False)
        self.w2 = nn.Linear(in_features, hidden_features, bias=False)
        self.w3 = nn.Linear(hidden_features, in_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


def precompute_rope_1d(max_seq_len: int, head_dim: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)


def precompute_rope_table(max_pos: int, rot_dim: int, base: float):
    inv_freq = 1.0 / (base ** (torch.arange(0, rot_dim, 2).float() / rot_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def build_2d_positions(idx: torch.Tensor, sep_id: int, max_day: int, max_slots: int):
    B, T = idx.shape
    is_sep = (idx == sep_id)

    day = is_sep.long().cumsum(dim=1) - 1
    day = day.clamp(0, max_day)

    pos = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
    sep_pos = torch.where(is_sep, pos, torch.zeros_like(pos))
    last_sep_pos = torch.cummax(sep_pos, dim=1).values
    slot = (pos - last_sep_pos).clamp(0, max_slots - 1)

    return day, slot


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, split_dim: int = 0) -> torch.Tensor:
    T = x.shape[2]
    if split_dim > 0:
        x_rot = torch.cat(
            (_rotate_half(x[..., :split_dim]), _rotate_half(x[..., split_dim:])),
            dim=-1
        )
    else:
        x_rot = _rotate_half(x)
    cos_t = cos[:, :, :T, :].to(x.dtype)
    sin_t = sin[:, :, :T, :].to(x.dtype)
    return (x * cos_t) + (x_rot * sin_t)


class CausalSelfAttention(nn.Module):
    def __init__(self, mcfg: dict):
        super().__init__()
        self.n_head = mcfg['n_head']
        self.n_embd = mcfg['n_embd']
        self.head_dim = self.n_embd // self.n_head
        self.use_qk_norm = mcfg.get('use_qk_norm', True)
        self.rope_split = mcfg.get('rope_day_dims', 16) if mcfg.get('rope_mode', '2d') == '2d' else 0

        self.c_attn = nn.Linear(self.n_embd, 3 * self.n_embd, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin, self.rope_split)
        k = apply_rope(k, cos, sin, self.rope_split)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, mcfg: dict):
        super().__init__()
        n_embd = mcfg['n_embd']
        self.ln_1 = RMSNorm(n_embd)
        self.attn = CausalSelfAttention(mcfg)
        self.ln_2 = RMSNorm(n_embd)
        hidden_dim = int(n_embd * 8 / 3)
        hidden_dim = 32 * ((hidden_dim + 32 - 1) // 32)
        self.mlp = SwiGLU(n_embd, hidden_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), cos, sin)
        x = x + self.mlp(self.ln_2(x))
        return x


class MiniQuantGPTInfer(nn.Module):
    def __init__(self, vcfg: dict, mcfg: dict, has_feat_head: bool = False):
        super().__init__()
        self.vcfg = vcfg
        self.mcfg = mcfg

        self.sep_id = vcfg['SEP_ID']
        self.target_offset = vcfg['TARGET_OFFSET']
        self.num_classes = vcfg['NUM_CLASSES']
        self.feat_offset = vcfg['FEAT_OFFSET']
        self.feat_vocab_size = vcfg['FEAT_VOCAB_SIZE']
        self.vocab_size = vcfg['VOCAB_SIZE']
        self.day_len = vcfg['DAY_LEN']
        self.max_slots = vcfg['MAX_SLOTS']

        self.max_seq_len = mcfg['max_seq_len']
        self.n_embd = mcfg['n_embd']
        self.n_head = mcfg['n_head']
        self.rope_mode = mcfg.get('rope_mode', '2d')
        self.use_hilbert_2d_emb = mcfg.get('use_hilbert_2d_emb', False)
        self.hilbert_sub_bins = mcfg.get('hilbert_sub_bins', 16)
        self.mask_hist_target = mcfg.get('mask_hist_target', False)

        self.wte = nn.Embedding(self.vocab_size, self.n_embd)
        self.slot_emb = nn.Embedding(self.max_slots, self.n_embd) if mcfg.get('use_slot_emb', True) else None

        if self.use_hilbert_2d_emb:
            n_phase = self.feat_vocab_size // self.hilbert_sub_bins
            self.phase_emb = nn.Embedding(n_phase, self.n_embd)
            self.omega_emb = nn.Embedding(self.hilbert_sub_bins, self.n_embd)
        else:
            self.phase_emb = None
            self.omega_emb = None

        self.blocks = nn.ModuleList([Block(mcfg) for _ in range(mcfg['n_layer'])])
        self.ln_f = RMSNorm(self.n_embd)

        self.target_head = nn.Linear(self.n_embd, self.num_classes, bias=mcfg.get('use_target_bias', True))
        self.feat_head = nn.Linear(self.n_embd, self.feat_vocab_size, bias=False) if has_feat_head else None

        pos = torch.arange(self.max_seq_len, dtype=torch.long)
        fixed_day = (pos // self.day_len).clamp(0, self.max_seq_len - 1)
        fixed_slot = (pos % self.day_len).clamp(0, self.max_slots - 1)
        self.register_buffer("fixed_slot_ids", fixed_slot.unsqueeze(0), persistent=False)

        head_dim = self.n_embd // self.n_head
        if self.rope_mode == '2d':
            day_dims = mcfg.get('rope_day_dims', 16)
            slot_dims = head_dim - day_dims
            d_cos, d_sin = precompute_rope_table(self.max_seq_len, day_dims, mcfg.get('rope_day_base', 100.0))
            s_cos, s_sin = precompute_rope_table(self.max_slots, slot_dims, mcfg.get('rope_slot_base', 100.0))
            cos_2d = torch.cat([d_cos[fixed_day], s_cos[fixed_slot]], dim=-1).unsqueeze(0).unsqueeze(0)
            sin_2d = torch.cat([d_sin[fixed_day], s_sin[fixed_slot]], dim=-1).unsqueeze(0).unsqueeze(0)
            self.register_buffer("cos_fixed", cos_2d, persistent=False)
            self.register_buffer("sin_fixed", sin_2d, persistent=False)
            self.register_buffer("rope_day_cos", d_cos, persistent=False)
            self.register_buffer("rope_day_sin", d_sin, persistent=False)
            self.register_buffer("rope_slot_cos", s_cos, persistent=False)
            self.register_buffer("rope_slot_sin", s_sin, persistent=False)
        else:
            cos_1d, sin_1d = precompute_rope_1d(self.max_seq_len, head_dim)
            self.register_buffer("cos_fixed", cos_1d, persistent=False)
            self.register_buffer("sin_fixed", sin_1d, persistent=False)

    def forward_last_target(self, idx: torch.Tensor, is_fixed_layout: bool = True) -> torch.Tensor:
        """极速推理通道: 仅对最后一个 Token (<sep>) 过 ln_f 与 target_head，返回 [B, NUM_CLASSES]"""
        T = idx.size(1)

        if is_fixed_layout:
            slot = self.fixed_slot_ids[:, :T]
            cos, sin = self.cos_fixed, self.sin_fixed
        else:
            day, slot = build_2d_positions(idx, self.sep_id, self.max_seq_len - 1, self.max_slots)
            if self.rope_mode == '2d':
                cos = torch.cat([self.rope_day_cos[day], self.rope_slot_cos[slot]], dim=-1).unsqueeze(1)
                sin = torch.cat([self.rope_day_sin[day], self.rope_slot_sin[slot]], dim=-1).unsqueeze(1)
            else:
                cos, sin = self.cos_fixed, self.sin_fixed

        x = self.wte(idx)

        if self.use_hilbert_2d_emb:
            is_feat = (idx >= self.feat_offset)
            f_id = (idx - self.feat_offset).clamp(0, self.feat_vocab_size - 1)
            h_emb = self.phase_emb(f_id // self.hilbert_sub_bins) + self.omega_emb(f_id % self.hilbert_sub_bins)
            x = x + h_emb * is_feat.unsqueeze(-1).to(x.dtype)

        # 严格限定在 [target_offset, target_offset + num_classes)，不误伤 SEP_ID=63
        if self.mask_hist_target:
            is_hist_target = (idx >= self.target_offset) & (idx < self.target_offset + self.num_classes)
            x = x * (~is_hist_target).unsqueeze(-1).to(x.dtype)

        if self.slot_emb is not None:
            x = x + self.slot_emb(slot)

        for block in self.blocks:
            x = block(x, cos, sin)

        h_last = self.ln_f(x[:, -1, :])      # [B, n_embd]
        return self.target_head(h_last)      # [B, NUM_CLASSES]


# ==============================================================================
# 3. 客观评估与每日截面报告引擎 (支持多分类逐类体检 + 不可买漏入拆解)
# ==============================================================================
def _exact_roc_auc(probs_np: np.ndarray, trues_np: np.ndarray) -> float:
    n_pos = int(trues_np.sum())
    n_neg = len(trues_np) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = pd.Series(probs_np).rank(method='average').to_numpy(dtype=np.float64)
    return float((ranks[trues_np].sum() - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def compute_eval_metrics(
    probs_k: np.ndarray,
    true_labels: np.ndarray,
    pos_cls: int,
    dates: np.ndarray = None
) -> dict:
    n, K = probs_k.shape
    p_clipped = np.clip(probs_k, 1e-7, 1.0)
    nll = float(-np.log(p_clipped[np.arange(n), true_labels]).mean())
    preds = probs_k.argmax(axis=1)
    acc = float((preds == true_labels).mean())

    # 多分类理论盲猜熵 & 逐类精确率/召回率
    cls_stats = []
    blind_ce = 0.0
    for k in range(K):
        t_k = (true_labels == k)
        p_k = (preds == k)
        sup = int(t_k.sum())
        pred_cnt = int(p_k.sum())
        tp = int((t_k & p_k).sum())
        rate = sup / max(1, n)
        if rate > 0:
            blind_ce -= rate * math.log(rate)
        cls_stats.append({
            'k': k, 'rate': rate, 'support': sup, 'pred_cnt': pred_cnt,
            'prec': tp / max(1, pred_cnt), 'rec': tp / max(1, sup),
        })

    pos_probs = probs_k[:, pos_cls]
    pos_trues = (true_labels == pos_cls)
    pos_actual = int(pos_trues.sum())
    base_rate = pos_actual / max(1, n)

    g_auc = _exact_roc_auc(pos_probs, pos_trues)
    g_auc = 0.0 if math.isnan(g_auc) else g_auc

    th_stats = {}
    for th in [0.50, 0.60, 0.65, 0.70, 0.75, 0.80]:
        pred_pos = (pos_probs >= th)
        cnt = int(pred_pos.sum())
        tp = int((pred_pos & pos_trues).sum())
        th_stats[th] = (tp / max(1, cnt), cnt, tp / max(1, pos_actual))

    desc_ord = np.argsort(-pos_probs)
    topk_stats = {}
    for pct, name in [(0.01, 'Top1.0%'), (0.005, 'Top0.5%'), (0.001, 'Top0.1%')]:
        k = max(1, int(n * pct))
        topk_stats[name] = (float(pos_trues[desc_ord[:k]].mean()), k)

    cs = None
    if dates is not None and len(dates) == n:
        order = np.argsort(dates, kind='mergesort')
        sorted_dates = dates[order]
        uniq_dates, starts = np.unique(sorted_dates, return_index=True)
        ends = np.append(starts[1:], len(sorted_dates))

        d_aucs, d_t3, d_t5, d_t10, d_t20, d_t1p, d_bases = [], [], [], [], [], [], []
        d_t10_c0, d_t10_unbuy = [], []
        beat_base_days = 0
        for s, e in zip(starts, ends):
            idx = order[s:e]
            dp = pos_probs[idx]
            dy = pos_trues[idx]
            dt = true_labels[idx]

            auc = _exact_roc_auc(dp, dy)
            if not math.isnan(auc):
                d_aucs.append(auc)

            d_ord = np.argsort(-dp)
            b = float(dy.mean())
            k10 = min(10, len(idx))
            t3 = float(dy[d_ord[:min(3, len(idx))]].mean())
            t5 = float(dy[d_ord[:min(5, len(idx))]].mean())
            t10 = float(dy[d_ord[:k10]].mean())
            t20 = float(dy[d_ord[:min(20, len(idx))]].mean())
            t1p = float(dy[d_ord[:max(1, int(len(idx) * 0.01))]].mean())

            d_bases.append(b)
            d_t3.append(t3)
            d_t5.append(t5)
            d_t10.append(t10)
            d_t20.append(t20)
            d_t1p.append(t1p)
            if t10 > b:
                beat_base_days += 1

            if K == 4:
                top10_lbls = dt[d_ord[:k10]]
                d_t10_c0.append(float((top10_lbls == 0).mean()))
                d_t10_unbuy.append(float((top10_lbls >= 2).mean()))

        k_05 = max(1, int(n * 0.005))
        t05_dates = dates[desc_ord[:k_05]]
        u_t05, c_t05 = np.unique(t05_dates, return_counts=True)

        cs = {
            'n_days': len(uniq_dates),
            'daily_auc': float(np.mean(d_aucs)) if d_aucs else 0.0,
            'daily_base': float(np.mean(d_bases)) if d_bases else 0.0,
            'daily_top3': float(np.mean(d_t3)),
            'daily_top5': float(np.mean(d_t5)),
            'daily_top10': float(np.mean(d_t10)),
            'daily_top20': float(np.mean(d_t20)),
            'daily_top1p': float(np.mean(d_t1p)),
            'top10_min': float(np.min(d_t10)),
            'top10_median': float(np.median(d_t10)),
            'top10_max': float(np.max(d_t10)),
            'top10_beat_days': beat_base_days,
            'top10_c0_rate': float(np.mean(d_t10_c0)) if d_t10_c0 else None,
            'top10_unbuy_rate': float(np.mean(d_t10_unbuy)) if d_t10_unbuy else None,
            't05_active_days': len(u_t05),
            't05_max_day_share': float(c_t05.max() / k_05) if len(c_t05) > 0 else 0.0,
            't05_top_day': int(u_t05[np.argmax(c_t05)]) if len(c_t05) > 0 else 0,
        }

    return {
        'nll': nll, 'blind_ce': blind_ce, 'acc': acc, 'base_rate': base_rate,
        'pos_actual': pos_actual, 'n_total': n, 'num_classes': K,
        'cls_stats': cls_stats, 'global_auc': g_auc,
        'th_stats': th_stats, 'topk_stats': topk_stats, 'cs': cs,
    }


def print_full_report(title: str, m: dict, pos_cls: int):
    br = m['base_rate']
    print(f"\n>> [{title}] 评估报告 | 样本数: {m['n_total']} | 关注类 C{pos_cls} 基准率: {br:.4f} ({m['pos_actual']}条)")
    print(
        f"   ┌─ [核心指标] Last-Target CE: {m['nll']:.4f} "
        f"(盲猜熵:{m['blind_ce']:.4f}, 净降:{m['blind_ce'] - m['nll']:+.4f}) | "
        f"Acc({m['num_classes']}类): {m['acc']:.4f} | C{pos_cls} GlobalAUC: {m['global_auc']:.4f}"
    )

    # 逐类分布与识别质量 (直观检验 C2/C3 不可买分离度)
    cls_lines = [
        f"C{c['k']}(占{c['rate']*100:4.1f}%): P={c['prec']:.3f}/R={c['rec']:.3f}(预:{c['pred_cnt']})"
        for c in m['cls_stats']
    ]
    print("   ├─ [逐类识别] " + " | ".join(cls_lines))

    # 阈值行
    parts = [f"P@{th:.2f}: {p:.4f} (数:{cnt:5d}, R:{r:.3f})" for th, (p, cnt, r) in m['th_stats'].items()]
    print(f"   ├─ [C{pos_cls}阈值]   " + " | ".join(parts[:3]))
    print("   │             " + " | ".join(parts[3:]))

    # 全局 Top-K 行
    tk = m['topk_stats']
    print(
        f"   ├─ [全局排序] "
        f"Top1.0%: {tk['Top1.0%'][0]:.4f} (数:{tk['Top1.0%'][1]}, {tk['Top1.0%'][0]/max(br,1e-6):.2f}x) | "
        f"Top0.5%: {tk['Top0.5%'][0]:.4f} (数:{tk['Top0.5%'][1]}, {tk['Top0.5%'][0]/max(br,1e-6):.2f}x) | "
        f"Top0.1%: {tk['Top0.1%'][0]:.4f} (数:{tk['Top0.1%'][1]}, {tk['Top0.1%'][0]/max(br,1e-6):.2f}x)"
    )

    # 每日截面行
    cs = m['cs']
    if cs is not None:
        print(
            f"   ├─ [每日截面({cs['n_days']}天)] DailyAUC: {cs['daily_auc']:.4f} | "
            f"日均Top3: {cs['daily_top3']:.4f} | 日均Top5: {cs['daily_top5']:.4f} | "
            f"日均Top10: {cs['daily_top10']:.4f} | 日均Top20: {cs['daily_top20']:.4f} | "
            f"日均Top1%: {cs['daily_top1p']:.4f}"
        )
        decomp_str = ""
        if cs['top10_unbuy_rate'] is not None:
            decomp_str = (
                f" | Top10构成: 真C1={cs['daily_top10']*100:.1f}% / "
                f"C0未达标={cs['top10_c0_rate']*100:.1f}% / "
                f"不可买漏入(C2+C3)={cs['top10_unbuy_rate']*100:.1f}%"
            )
        print(
            f"   └─ [稳定性]   Top10跑赢基准: {cs['top10_beat_days']}/{cs['n_days']}天 "
            f"(最差:{cs['top10_min']:.2f} / 中位:{cs['top10_median']:.2f} / 最好:{cs['top10_max']:.2f}){decomp_str}\n"
            f"                 Top0.5%覆盖: {cs['t05_active_days']}/{cs['n_days']}天 "
            f"(单日峰值:{cs['t05_max_day_share']*100:.1f}% @{cs['t05_top_day']})"
        )


# ==============================================================================
# 4. 推理与融合主引擎
# ==============================================================================
def _resolve_ckpt_list(cfg: InferConfig):
    resolved = []
    for item in cfg.ckpt_files:
        if isinstance(item, (tuple, list)):
            fname, w = item[0], float(item[1])
        else:
            fname, w = str(item), 1.0
        fpath = fname if os.path.isabs(fname) else os.path.join(cfg.base_dir, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"未找到模型权重文件: {fpath}")
        resolved.append((fpath, w))
    w_sum = sum(w for _, w in resolved)
    assert w_sum > 0, "融合权重之和必须大于 0！"
    return [(p, w / w_sum) for p, w in resolved]


def _check_fixed_layout(x_seq: torch.Tensor, sep_id: int, day_len: int) -> bool:
    x_len = x_seq.size(1)
    if (x_len - 1) % day_len != 0:
        return False
    expected_sep = torch.zeros(x_len, dtype=torch.bool)
    expected_sep[0::day_len] = True
    return bool(torch.all((x_seq == sep_id) == expected_sep.unsqueeze(0)).item())


@torch.no_grad()
def _infer_single_model(
    model: MiniQuantGPTInfer,
    x_seq: torch.Tensor,
    is_fixed_layout: bool,
    batch_size: int,
    device: str,
    desc: str
) -> np.ndarray:
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    enable_amp = ('cuda' in device)
    num_samples = x_seq.size(0)
    all_logits = np.zeros((num_samples, model.num_classes), dtype=np.float32)

    for start in tqdm(range(0, num_samples, batch_size), desc=desc, leave=False):
        end = min(start + batch_size, num_samples)
        bx = x_seq[start:end].to(device, non_blocking=True).long()
        with torch.amp.autocast(
            device_type=('cuda' if 'cuda' in device else 'cpu'),
            dtype=amp_dtype,
            enabled=enable_amp
        ):
            logits = model.forward_last_target(bx, is_fixed_layout=is_fixed_layout).float()
        all_logits[start:end] = logits.cpu().numpy()

    return all_logits


@torch.no_grad()
def run_inference(cfg: InferConfig):
    t0 = time.time()
    ckpts = _resolve_ckpt_list(cfg)
    val_path = cfg.val_parquet if os.path.isabs(cfg.val_parquet) else os.path.join(cfg.base_dir, cfg.val_parquet)
    out_csv_path = cfg.output_csv if os.path.isabs(cfg.output_csv) else os.path.join(cfg.base_dir, cfg.output_csv)

    if not os.path.exists(val_path):
        raise FileNotFoundError(f"未找到待推理 Parquet 文件: {val_path}")

    print("\n" + "=" * 92)
    print(f">> 启动 Quant-GPT 轻量级推理引擎 | 模型数: {len(ckpts)} (模式:{cfg.ensemble_mode}) | Device: {cfg.device}")
    print("=" * 92)

    # 1. 读取第一个 Checkpoint 的词表规范
    first_ckpt = torch.load(ckpts[0][0], map_location='cpu', weights_only=False)
    vcfg = first_ckpt['vocab_cfg']
    sep_id = vcfg['SEP_ID']
    target_offset = vcfg['TARGET_OFFSET']
    num_classes = vcfg['NUM_CLASSES']
    day_len = vcfg['DAY_LEN']
    pos_cls = min(cfg.pos_class_idx, num_classes - 1)

    # 2. 读取 Parquet 并分离元数据与序列列
    df = pd.read_parquet(val_path, engine='pyarrow')
    seq_cols = sorted(
        [c for c in df.columns if c.startswith('t') and c[1:].isdigit()],
        key=lambda c: int(c[1:])
    )
    if not seq_cols:
        raise ValueError(f"在 {val_path} 中未找到 t0, t1, ... 序列列！")

    expected_meta = ['id0', 'id1', 'id2']
    meta_cols = [c for c in expected_meta if c in df.columns] + [
        c for c in df.columns if c not in seq_cols and c not in expected_meta
    ]
    meta_df = df[meta_cols].astype(np.int32).copy() if meta_cols else pd.DataFrame(index=df.index)
    dates = meta_df['id1'].to_numpy(dtype=np.int32) if 'id1' in meta_df.columns else None

    raw_seq = torch.tensor(df[seq_cols].values, dtype=torch.int16)
    num_samples, total_cols = raw_seq.shape

    # 自动识别验证模式 (290列, t288=63, t289∈0..3) vs 实盘盲测模式 (289列末列=63, 或290列末列=-1)
    if total_cols >= 2 and torch.all(raw_seq[:, -2] == sep_id):
        x_seq = raw_seq[:, :-1]
        raw_last = raw_seq[:, -1]
        valid_gt = (raw_last >= target_offset) & (raw_last < target_offset + num_classes)
        has_ground_truth = bool(torch.all(valid_gt).item())
        true_labels = (raw_last.numpy().astype(np.int32) - target_offset) if has_ground_truth else None
    elif torch.all(raw_seq[:, -1] == sep_id):
        x_seq = raw_seq
        has_ground_truth = False
        true_labels = None
    else:
        raise ValueError(
            f"序列末尾触发符校验失败！既不满足倒数第 2 列全为 <sep>={sep_id}，"
            f"也不满足最后 1 列全为 <sep>={sep_id}。"
        )

    is_fixed_layout = _check_fixed_layout(x_seq, sep_id=sep_id, day_len=day_len)
    mode_tag = f"验证/回测模式 (含真实标签 {num_classes}类)" if has_ground_truth else "实盘盲测模式 (无真实标签)"
    date_str = f" | 日期:{dates.min()}~{dates.max()} ({len(np.unique(dates))}天)" if dates is not None else ""
    print(
        f"   >> 数据集加载完毕: {val_path}\n"
        f"      ├─ 样本数: {num_samples} | 输入长度: {x_seq.size(1)} (总列:{total_cols}) | "
        f"SEP={sep_id}, Classes={num_classes}(off={target_offset}) | FixedLayout={is_fixed_layout}{date_str}\n"
        f"      └─ 运行模式: {mode_tag}"
    )

    # 3. 逐模型推理
    sub_probs_list = []
    sub_logits_list = []
    weights_list = []

    for m_idx, (ckpt_path, weight) in enumerate(ckpts):
        ckpt = first_ckpt if m_idx == 0 else torch.load(ckpt_path, map_location='cpu', weights_only=False)
        m_vcfg = ckpt['vocab_cfg']
        m_mcfg = ckpt['model_cfg']
        state_dict = ckpt['model_state_dict']

        assert (
            m_vcfg['NUM_CLASSES'] == num_classes
            and m_vcfg['VOCAB_SIZE'] == vcfg['VOCAB_SIZE']
            and m_vcfg['SEP_ID'] == sep_id
            and m_vcfg['TARGET_OFFSET'] == target_offset
        ), f"模型 {ckpt_path} 词表规范与首个模型不一致，无法融合！"

        has_feat_head = ('feat_head.weight' in state_dict)
        model = MiniQuantGPTInfer(m_vcfg, m_mcfg, has_feat_head=has_feat_head).to(cfg.device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        run_name = ckpt.get('run_name', os.path.basename(ckpt_path))
        loss_mode = m_mcfg.get('loss_mode', 'unknown')
        best_val = ckpt.get('best_metric', float('nan'))
        best_name = ckpt.get('best_metric_name', 'metric')

        logits_m = _infer_single_model(
            model, x_seq, is_fixed_layout, cfg.batch_size, cfg.device,
            desc=f"[Model {m_idx} | {loss_mode}]"
        )
        probs_m = F.softmax(torch.from_numpy(logits_m), dim=-1).numpy()

        sub_logits_list.append(logits_m)
        sub_probs_list.append(probs_m)
        weights_list.append(weight)

        summary = (
            f"   >> [Model {m_idx}] {os.path.basename(ckpt_path)} (w={weight:.3f}) | "
            f"{run_name} | Loss={loss_mode} | 训练期 {best_name}={best_val:.4f}"
        )
        if has_ground_truth:
            sm = compute_eval_metrics(probs_m, true_labels, pos_cls, dates=dates)
            cs_s = (
                f" | DailyAUC:{sm['cs']['daily_auc']:.4f} | 日均Top5:{sm['cs']['daily_top5']:.4f} | "
                f"日均Top10:{sm['cs']['daily_top10']:.4f} | 日均Top1%:{sm['cs']['daily_top1p']:.4f}"
                if sm['cs'] else ""
            )
            summary += f"\n      └─ 单模型实测: CE={sm['nll']:.4f} | GlobalAUC={sm['global_auc']:.4f} | Top0.1%={sm['topk_stats']['Top0.1%'][0]:.4f}{cs_s}"
        print(summary)

        del model
        if 'cuda' in cfg.device:
            torch.cuda.empty_cache()

    # 4. 融合预测结果
    if len(ckpts) == 1:
        final_logits = sub_logits_list[0]
        final_probs = sub_probs_list[0]
        report_title = f"单模型 ({os.path.basename(ckpts[0][0])})"
    elif cfg.ensemble_mode == 'logit':
        final_logits = sum(w * lg for w, lg in zip(weights_list, sub_logits_list))
        final_probs = F.softmax(torch.from_numpy(final_logits), dim=-1).numpy()
        report_title = f"{len(ckpts)} 模型 Logit 融合"
    elif cfg.ensemble_mode == 'prob':
        final_probs = sum(w * pr for w, pr in zip(weights_list, sub_probs_list))
        final_probs = final_probs / np.clip(final_probs.sum(axis=1, keepdims=True), 1e-12, None)
        final_logits = np.log(np.clip(final_probs, 1e-7, 1.0))
        report_title = f"{len(ckpts)} 模型概率融合"
    else:
        raise ValueError(f"未知的 ensemble_mode: {cfg.ensemble_mode}")

    # 5. 组装导出表 (严格对齐 id0, id1, id2)
    out_dict = {}
    for col in meta_df.columns:
        out_dict[col] = meta_df[col].values

    if has_ground_truth:
        out_dict['true_label'] = true_labels

    prob_pos = final_probs[:, pos_cls]
    out_dict['pred_label'] = final_probs.argmax(axis=1).astype(np.int32)
    out_dict['prob_pos'] = np.round(prob_pos, cfg.float_precision)

    # 四分类专属: 导出条件概率 P(C1 | 可买) = P(C1) / (P(C0) + P(C1))，便于实盘硬滤涨停后对比排序
    if num_classes == 4 and pos_cls == 1:
        buyable_sum = np.clip(final_probs[:, 0] + final_probs[:, 1], 1e-7, 1.0)
        out_dict['prob_cond_buyable'] = np.round(final_probs[:, 1] / buyable_sum, cfg.float_precision)

    if num_classes == 2:
        p_clip = np.clip(prob_pos, 1e-6, 1.0 - 1e-6)
        out_dict['logit_margin'] = np.round(np.log(p_clip / (1.0 - p_clip)), cfg.float_precision)
    else:
        out_dict['logit_pos'] = np.round(final_logits[:, pos_cls], cfg.float_precision)

    if cfg.save_all_class_probs:
        for c in range(num_classes):
            out_dict[f'p_cls_{c}'] = np.round(final_probs[:, c], cfg.float_precision)

    if len(ckpts) > 1 and cfg.save_submodel_probs:
        for m_idx, pr in enumerate(sub_probs_list):
            out_dict[f'prob_m{m_idx}'] = np.round(pr[:, pos_cls], cfg.float_precision)

    df_out = pd.DataFrame(out_dict)

    # 基于 id1 补充每日截面排名 (1 = 当日 C1 概率最高)
    if 'id1' in df_out.columns:
        df_out['daily_rank'] = df_out.groupby('id1')['prob_pos'].rank(ascending=False, method='first').astype(np.int32)
        daily_cnt = df_out.groupby('id1')['prob_pos'].transform('count')
        df_out['daily_pct'] = np.round(df_out['daily_rank'] / daily_cnt, 6)

    # 6. 打印完整评估报告并导出 CSV
    if has_ground_truth:
        final_m = compute_eval_metrics(final_probs, true_labels, pos_cls, dates=dates)
        print_full_report(report_title, final_m, pos_cls)

    os.makedirs(os.path.dirname(os.path.abspath(out_csv_path)), exist_ok=True)
    df_out.to_csv(out_csv_path, index=False)
    print(f"\n>> 推理完成 (总耗时: {time.time() - t0:.1f}s) | 结果已导出: {out_csv_path}")
    print(f"   └─ CSV 维度: {df_out.shape[0]} 行 x {df_out.shape[1]} 列 | 列名: {list(df_out.columns)}")

    return df_out


if __name__ == "__main__":
    # 命令行用法: python infer_mini.py [ckpt1,ckpt2,...] [val_parquet] [output_csv]
    if len(sys.argv) > 1:
        cfg.ckpt_files = [(p.strip(), 1.0) for p in sys.argv[1].split(',') if p.strip()]
    if len(sys.argv) > 2:
        cfg.val_parquet = sys.argv[2]
    if len(sys.argv) > 3:
        cfg.output_csv = sys.argv[3]

    run_inference(cfg)
