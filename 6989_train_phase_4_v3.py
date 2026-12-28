# -*- coding: utf-8 -*-
"""
train.py
Quant-GPT 轻量级单阶段自回归训练引擎 (四分类零偏移 + 5+3 bit 希尔伯特环形相位/角速度版)
适配格式:
  - Parquet 元数据列: id0 (股票代码), id1 (交易日期 yyyyMMdd), id2, ... (int32)
  - Parquet 序列列  : t0, t1, t2, ...                                    (int16)
  - 词表物理规范    :
      0 ~ 3    : <target_label> (0:可买H<=2%, 1:可买H>2%, 2:不可买H<=2%, 3:不可买H>2%)
      63       : <sep>          (日定界符 & 预测明日 <target_label> 触发符)
      64 ~ 319 : <f0> ~ <f15>   (16根15m K线的希尔伯特 5+3 bit 合成状态: (phi_bin << 3) | w_bin + 64)
  - 单日序列排布    : <sep> <target_label> <f0> <f1> ... <f15>           (18 tokens/天)
  - 序列末尾收尾    : ... <sep> <target_label>                           (2 tokens)
  - 典型长度        : 16天 = 290列
"""

import os
import sys
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from tqdm import tqdm

# 开启 Ampere+ 架构 TF32 矩阵乘法加速
torch.set_float32_matmul_precision('high')


# ==============================================================================
# 1. 全局词表规范与训练超参数配置 (零偏移四分类 + SEP_ID=63 + 5+3bit 希尔伯特)
# ==============================================================================
class VocabSpec:
    """
    320 词表物理分配规范 (64 对齐, 零偏移):
      0 ~ 62    : <target_label> (四分类直接写 0, 1, 2, 3; 最多预留 63 类)
      63        : <sep>          (日定界符 & 预测明日 <target_label> 触发符)
      64 ~ 319  : <f0> ~ <f15>   (共用 256 词表: (phi_bin << 3) | w_bin + 64)
    """
    TARGET_OFFSET: int = 0          # 零偏移: token 0,1,2,3 直接等于 class 0,1,2,3
    NUM_CLASSES: int = 4            # 0:可买H<=2% | 1:可买H>2% | 2:不可买H<=2% | 3:不可买H>2%
    SEP_ID: int = 63                # 挪至 63 号位，紧挨 FEAT_OFFSET=64

    FEAT_OFFSET: int = 64           # 特征词表起始 ID
    FEAT_VOCAB_SIZE: int = 256      # f0..f15 共用词表大小 (32 相位 x 8 角速度)
    VOCAB_SIZE: int = 320           # 64 + 256 = 320

    NUM_FEATS: int = 16             # 每天 16 根 15 分钟 K 线 f0..f15
    DAY_LEN: int = 18               # <sep>(1) + <target>(1) + f0..f15(16)
    MAX_SLOTS: int = 32             # 槽位嵌入与 2D RoPE 槽位表上限 (>= DAY_LEN)


class TrainConfig:
    # === [A] 任务与文件路径 ===
    run_name: str = "QuantGPT_PurePhase_16D_4Cls"
    base_dir: str = r"../tmp"
    train_parquet: str = "ds_16d_train.parquet"
    val_parquet: str = "ds_16d_val.parquet"
    save_ckpt_path: str = "ckpt_pure_phase_4cls.pth"
    save_val_preds: bool = True             # 保存最佳验证集 4 类预测概率，方便与 OHLC 模型做正交融合
    auto_generate_mock: bool = True         # 找不到训练文件时自动生成 16 天四分类仿真数据

    # === [B] 损失函数配置 ===
    #   'joint'         : all_target + aux_feat_weight * 下一根15m特征自回归辅助 Loss
    #   'last_k_target' : 仅计算最后 last_k_days 天的 <target_label>
    #   'all_target'    : 计算全序列每一天 <target_label> 的交叉熵
    #   'last_target'   : 仅计算最末尾明日 1 个 <target_label>
    loss_mode: str = "joint"
    last_k_days: int = 8                    # 仅 loss_mode == 'last_k_target' 时生效（8刚好对齐stride=8）
    aux_feat_weight: float = 0.15           # 初始特征自回归辅助权重
    aux_feat_min_ratio: float = 0.20        # 训练末期辅助权重余弦退火比例 (0.15 -> 0.03; 设 1.0 则恒定不退火)
    use_decoupled_feat_head: bool = True    # True: 拆为 32类相位 + 8类角速度解耦辅助头; False: 原 256 联合头
    context_warmup_days: int = 2            # all_target/joint 下跳过前 N 天缺乏上下文的目标
    label_smoothing: float = 0.03           # 仅作用于训练期目标交叉熵，抑制后半程高概率过自信；验证期自动归零
    ignore_index: int = -100

    # === [C] 轻量级模型架构 (L=6, D=128 ~1.28M) ===
    max_seq_len: int = 1024
    n_layer: int = 6
    n_head: int = 4                         # head_dim = 128 // 4 = 32
    n_embd: int = 128
    use_qk_norm: bool = True
    use_slot_emb: bool = True               # 捕捉日内 16 个 15m 时段偏置
    use_target_bias: bool = True            # 不平衡多分类头必须开偏置
    fixed_day_layout: bool = True           # 固定 18-slot 预计算 2D RoPE

    # 5+3 bit 希尔伯特 2D 解耦嵌入: (phi_bin << 3) | w_bin -> sub_bins 必须为 8!
    use_hilbert_2d_emb: bool = True
    hilbert_sub_bins: int = 8               # 低 3 bit = 8 档角速度; 高 5 bit = 32 档相位
    hilbert_phase_mode: str = "fourier"     # 'fourier': 1~K阶环形cos/sin消缠绕 | 'discrete': 离散查表
    hilbert_fourier_harmonics: int = 4      # 1~4 阶谐波 (8维)，覆盖整周期到 90° 平滑基

    # 纯调相正交 Alpha 开关:
    #   True  = 屏蔽所有历史 <target_label>，彻底切断历史波动率代理与特征剧透，提取纯相位择时 Alpha
    #   False = 保留历史 <target_label>（复现原基线）
    mask_hist_target: bool = True

    # 2D 层次化 RoPE
    rope_mode: str = '2d'                   # '2d' | '1d'
    rope_day_dims: int = 16                 # 天轴 16 维 + 槽位轴 16 维 = head_dim(32)
    rope_day_base: float = 100.0
    rope_slot_base: float = 100.0

    # === [D] 正则化与优化器 ===
    dropout: float = 0.20
    token_dropout: float = 0.10             # 随机置零特征 token (idx >= 64)，带反向缩放补偿
    drop_hist_target: bool = False          # mask_hist_target=False 时可设 True 降低历史标签依赖
    weight_decay: float = 0.10
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    warmup_ratio: float = 0.06
    epochs: int = 6
    batch_size: int = 128
    val_batch_size: int = 512

    # === [E] EMA 与编译加速 ===
    use_ema: bool = True
    ema_decay: float = 0.995
    use_compile: bool = True

    # === [F] 验证早停与保存标准 ===
    use_val: bool = True
    eval_interval_steps: int = 200          # 更细粒度捕捉截面头部峰值
    patience: int = 12
    # 可选: 'daily_combo' | 'daily_auc' | 'daily_top1p' | 'daily_top10' | 'global_auc' | 'val_last_target_loss' | 'val_stage_loss'
    anchor_metric: str = "daily_combo"      # 0.5 * DailyAUC + 0.5 * DailyTop1%
    pos_class_idx: int = 1                  # 重点监控类别: 1 = 可买 & H > 2%

    max_train_steps: int = 3600             # 纯相位模式收敛更慢更稳，3600步约覆盖 1.13 Epoch
    stop_at_step: int = 0

    seed: int = 42
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'


cfg = TrainConfig()


# ==============================================================================
# 2. 轻量级模型骨干 (RMSNorm + QK-Norm + SwiGLU + 预计算 2D RoPE + 环形希尔伯特嵌入)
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


def build_2d_positions(idx: torch.Tensor, max_day: int):
    """变长天排布回退方案：基于 <sep> (ID=63) 位置动态推导 2D 坐标"""
    B, T = idx.shape
    is_sep = (idx == VocabSpec.SEP_ID)

    day = is_sep.long().cumsum(dim=1) - 1
    day = day.clamp(0, max_day)

    pos = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
    sep_pos = torch.where(is_sep, pos, torch.zeros_like(pos))
    last_sep_pos = torch.cummax(sep_pos, dim=1).values
    slot = (pos - last_sep_pos).clamp(0, VocabSpec.MAX_SLOTS - 1)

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
    def __init__(self, config: TrainConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.use_qk_norm = config.use_qk_norm
        self.rope_split = config.rope_day_dims if config.rope_mode == '2d' else 0

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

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

        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0
        )
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, config: TrainConfig):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        hidden_dim = int(config.n_embd * 8 / 3)
        hidden_dim = 32 * ((hidden_dim + 32 - 1) // 32)
        self.mlp = SwiGLU(config.n_embd, hidden_dim)
        self.resid_drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.resid_drop(self.attn(self.ln_1(x), cos, sin))
        x = x + self.resid_drop(self.mlp(self.ln_2(x)))
        return x


class MiniQuantGPT(nn.Module):
    def __init__(self, config: TrainConfig):
        super().__init__()
        self.config = config
        self.fixed_day_layout = getattr(config, 'fixed_day_layout', True)
        self.use_hilbert_2d_emb = getattr(config, 'use_hilbert_2d_emb', True)
        self.hilbert_sub_bins = getattr(config, 'hilbert_sub_bins', 8)
        self.hilbert_phase_mode = getattr(config, 'hilbert_phase_mode', 'fourier')
        self.hilbert_fourier_harmonics = getattr(config, 'hilbert_fourier_harmonics', 4)
        self.mask_hist_target = getattr(config, 'mask_hist_target', True)
        self.use_decoupled_feat_head = getattr(config, 'use_decoupled_feat_head', True)

        assert VocabSpec.FEAT_VOCAB_SIZE % self.hilbert_sub_bins == 0, \
            f"hilbert_sub_bins={self.hilbert_sub_bins} 必须整除 FEAT_VOCAB_SIZE={VocabSpec.FEAT_VOCAB_SIZE}"
        self.n_phase_bins = VocabSpec.FEAT_VOCAB_SIZE // self.hilbert_sub_bins
        self.n_omega_bins = self.hilbert_sub_bins

        self.wte = nn.Embedding(VocabSpec.VOCAB_SIZE, config.n_embd)
        self.slot_emb = nn.Embedding(VocabSpec.MAX_SLOTS, config.n_embd) if config.use_slot_emb else None

        # 5+3 bit 希尔伯特 2D 解耦嵌入 (高 5 bit 相位 + 低 3 bit 角速度)
        if self.use_hilbert_2d_emb:
            self.omega_emb = nn.Embedding(self.n_omega_bins, config.n_embd)
            if self.hilbert_phase_mode == 'fourier':
                K_h = self.hilbert_fourier_harmonics
                assert 1 <= K_h < self.n_phase_bins // 2, \
                    f"hilbert_fourier_harmonics={K_h} 超出安全范围 [1, {self.n_phase_bins // 2 - 1}]"
                # 用 bin 中心角 (k + 0.5) * 2pi / N，天然保持 bin 31 <-> bin 0 无缝环形连续
                angles = (torch.arange(self.n_phase_bins, dtype=torch.float32) + 0.5) * (2.0 * math.pi / self.n_phase_bins)
                harmonics = [fn(k * angles) for k in range(1, K_h + 1) for fn in (torch.cos, torch.sin)]
                self.register_buffer("phase_fourier", torch.stack(harmonics, dim=-1), persistent=False)  # [32, 2*K_h]
                self.phase_proj = nn.Linear(2 * K_h, config.n_embd, bias=False)
                self.phase_emb = None
            elif self.hilbert_phase_mode == 'discrete':
                self.phase_emb = nn.Embedding(self.n_phase_bins, config.n_embd)
                self.phase_proj = None
            else:
                raise ValueError(f"未知的 hilbert_phase_mode: {self.hilbert_phase_mode}")
        else:
            self.phase_emb = None
            self.phase_proj = None
            self.omega_emb = None

        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = RMSNorm(config.n_embd)

        use_bias = getattr(config, 'use_target_bias', True)
        self.target_head = nn.Linear(config.n_embd, VocabSpec.NUM_CLASSES, bias=use_bias)

        self.use_feat_head = (config.loss_mode == 'joint' and config.aux_feat_weight > 0.0)
        if self.use_feat_head:
            if self.use_decoupled_feat_head:
                self.phase_head = nn.Linear(config.n_embd, self.n_phase_bins, bias=False)
                self.omega_head = nn.Linear(config.n_embd, self.n_omega_bins, bias=False)
                self.feat_head = None
            else:
                self.feat_head = nn.Linear(config.n_embd, VocabSpec.FEAT_VOCAB_SIZE, bias=False)
                self.phase_head = None
                self.omega_head = None
        else:
            self.feat_head = None
            self.phase_head = None
            self.omega_head = None

        pos = torch.arange(config.max_seq_len, dtype=torch.long)
        fixed_day = (pos // VocabSpec.DAY_LEN).clamp(0, config.max_seq_len - 1)
        fixed_slot = (pos % VocabSpec.DAY_LEN).clamp(0, VocabSpec.MAX_SLOTS - 1)
        self.register_buffer("fixed_slot_ids", fixed_slot.unsqueeze(0), persistent=False)

        head_dim = config.n_embd // config.n_head
        if config.rope_mode == '2d':
            day_dims = config.rope_day_dims
            slot_dims = head_dim - day_dims
            assert day_dims % 2 == 0 and slot_dims % 2 == 0 and 0 < day_dims < head_dim, \
                f"rope_day_dims={day_dims} 非法 (head_dim={head_dim}, 两轴维数都须为正偶数)"
            d_cos, d_sin = precompute_rope_table(config.max_seq_len, day_dims, config.rope_day_base)
            s_cos, s_sin = precompute_rope_table(VocabSpec.MAX_SLOTS, slot_dims, config.rope_slot_base)
            if self.fixed_day_layout:
                cos_2d = torch.cat([d_cos[fixed_day], s_cos[fixed_slot]], dim=-1).unsqueeze(0).unsqueeze(0)
                sin_2d = torch.cat([d_sin[fixed_day], s_sin[fixed_slot]], dim=-1).unsqueeze(0).unsqueeze(0)
                self.register_buffer("cos", cos_2d, persistent=False)
                self.register_buffer("sin", sin_2d, persistent=False)
            else:
                self.register_buffer("rope_day_cos", d_cos, persistent=False)
                self.register_buffer("rope_day_sin", d_sin, persistent=False)
                self.register_buffer("rope_slot_cos", s_cos, persistent=False)
                self.register_buffer("rope_slot_sin", s_sin, persistent=False)
        elif config.rope_mode == '1d':
            cos, sin = precompute_rope_1d(config.max_seq_len, head_dim)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
        else:
            raise ValueError(f"未知的 rope_mode: {config.rope_mode}")

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight') or pn.endswith('mlp.w3.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, mode: str = 'all_target'):
        T = idx.size(1)

        if self.fixed_day_layout:
            slot = self.fixed_slot_ids[:, :T]
            cos, sin = self.cos, self.sin
        else:
            need_2d = (self.config.rope_mode == '2d') or (self.slot_emb is not None)
            if need_2d:
                max_day = self.rope_day_cos.size(0) - 1 if self.config.rope_mode == '2d' else self.config.max_seq_len - 1
                day, slot = build_2d_positions(idx, max_day=max_day)
            if self.config.rope_mode == '2d':
                cos = torch.cat([self.rope_day_cos[day], self.rope_slot_cos[slot]], dim=-1).unsqueeze(1)
                sin = torch.cat([self.rope_day_sin[day], self.rope_slot_sin[slot]], dim=-1).unsqueeze(1)
            else:
                cos, sin = self.cos, self.sin

        x = self.wte(idx)

        # 5+3 bit 希尔伯特 2D 解耦嵌入 (残差叠加在 wte 之上)
        if self.use_hilbert_2d_emb:
            is_feat = (idx >= VocabSpec.FEAT_OFFSET)
            f_id = (idx - VocabSpec.FEAT_OFFSET).clamp(0, VocabSpec.FEAT_VOCAB_SIZE - 1)
            p_id = f_id // self.hilbert_sub_bins
            w_id = f_id % self.hilbert_sub_bins
            if self.phase_proj is not None:
                p_vec = self.phase_proj(self.phase_fourier[p_id].to(x.dtype))
            else:
                p_vec = self.phase_emb(p_id)
            h_emb = p_vec + self.omega_emb(w_id)
            x = x + h_emb * is_feat.unsqueeze(-1).to(x.dtype)

        # 纯调相正交开关: 严格按 [TARGET_OFFSET, TARGET_OFFSET + NUM_CLASSES) 屏蔽历史标签，不误伤 SEP_ID=63
        if self.mask_hist_target:
            is_hist_target = (idx >= VocabSpec.TARGET_OFFSET) & (idx < VocabSpec.TARGET_OFFSET + VocabSpec.NUM_CLASSES)
            x = x * (~is_hist_target).unsqueeze(-1).to(x.dtype)

        # Token Dropout (带反向缩放补偿)
        if self.training and 0.0 < self.config.token_dropout < 1.0:
            if self.config.drop_hist_target and not self.mask_hist_target:
                is_droppable = (idx != VocabSpec.SEP_ID)
            else:
                is_droppable = (idx >= VocabSpec.FEAT_OFFSET)
            drop_mask = is_droppable & (torch.rand_like(idx, dtype=x.dtype) < self.config.token_dropout)
            inv_keep = 1.0 / (1.0 - self.config.token_dropout)
            keep_scale = torch.where(
                is_droppable,
                (~drop_mask).to(x.dtype) * inv_keep,
                torch.ones_like(idx, dtype=x.dtype)
            )
            x = x * keep_scale.unsqueeze(-1)

        if self.slot_emb is not None:
            x = x + self.slot_emb(slot)

        x = self.drop(x)

        for block in self.blocks:
            x = block(x, cos, sin)

        if mode == 'last_target':
            h_last = self.ln_f(x[:, -1:, :])
            return self.target_head(h_last), None

        h = self.ln_f(x)
        target_logits = self.target_head(h)

        feat_out = None
        if mode == 'joint' and self.use_feat_head:
            if self.use_decoupled_feat_head:
                feat_out = (self.phase_head(h), self.omega_head(h))
            else:
                feat_out = self.feat_head(h)
        return target_logits, feat_out


# ==============================================================================
# 3. 融合算子 EMA 权重平滑器
# ==============================================================================
class ModelEMA:
    def __init__(self, raw_model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.num_updates = 0
        self.params = [p for p in raw_model.parameters() if p.requires_grad]
        self.shadow = [p.detach().clone() for p in self.params]
        self.backup = None
        self._use_foreach = hasattr(torch, '_foreach_lerp_')

    @torch.no_grad()
    def update(self):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        alpha = 1.0 - d
        if self._use_foreach:
            torch._foreach_lerp_(self.shadow, self.params, alpha)
        else:
            for s, p in zip(self.shadow, self.params):
                s.lerp_(p.detach(), alpha)

    @torch.no_grad()
    def apply_to_model(self):
        self.backup = [p.detach().clone() for p in self.params]
        for p, s in zip(self.params, self.shadow):
            p.copy_(s)

    @torch.no_grad()
    def restore_model(self):
        if self.backup is not None:
            for p, b in zip(self.params, self.backup):
                p.copy_(b)
            self.backup = None


# ==============================================================================
# 4. 数据集加载 (int32 元数据 + int16 序列显存驻留 + 词表合规自检)
# ==============================================================================
class SequenceDataset(Dataset):
    def __init__(self, parquet_file: str):
        df = pd.read_parquet(parquet_file, engine='pyarrow')
        self.seq_cols = sorted(
            [c for c in df.columns if c.startswith('t') and c[1:].isdigit()],
            key=lambda c: int(c[1:])
        )
        if not self.seq_cols:
            raise ValueError(f"在 {parquet_file} 中未找到 t0, t1, ... 序列列！")

        self.meta_cols = [c for c in df.columns if c not in self.seq_cols]
        self.meta_df = df[self.meta_cols].astype(np.int32).copy() if self.meta_cols else pd.DataFrame(index=df.index)
        self.seq_len = len(self.seq_cols)
        self.sequences = torch.tensor(df[self.seq_cols].values, dtype=torch.int16)

        self.is_fixed_layout = self._sanity_check(parquet_file)

    def _sanity_check(self, path: str) -> bool:
        seq = self.sequences
        min_v, max_v = int(seq.min().item()), int(seq.max().item())
        if min_v < 0 or max_v >= VocabSpec.VOCAB_SIZE:
            raise ValueError(f"[{path}] Token ID 越界: [{min_v}, {max_v}], 允许范围 [0, {VocabSpec.VOCAB_SIZE - 1}]")

        if not torch.all(seq[:, -2] == VocabSpec.SEP_ID):
            bad_cnt = int((seq[:, -2] != VocabSpec.SEP_ID).sum().item())
            sample_vals = torch.unique(seq[:, -2][seq[:, -2] != VocabSpec.SEP_ID])[:8].tolist()
            raise ValueError(
                f"[{path}] 倒数第 2 列应全为 <sep>={VocabSpec.SEP_ID}，"
                f"发现 {bad_cnt} 条异常样本 (示例值: {sample_vals})！"
            )

        last_t = seq[:, -1]
        valid_last = (last_t >= VocabSpec.TARGET_OFFSET) & (last_t < VocabSpec.TARGET_OFFSET + VocabSpec.NUM_CLASSES)
        if not torch.all(valid_last):
            bad_vals = torch.unique(last_t[~valid_last]).tolist()
            raise ValueError(
                f"[{path}] 最后一列 <target_label> 应落在 [{VocabSpec.TARGET_OFFSET}, "
                f"{VocabSpec.TARGET_OFFSET + VocabSpec.NUM_CLASSES - 1}]，发现非法值: {bad_vals}"
            )

        if (self.seq_len - 2) % VocabSpec.DAY_LEN == 0:
            sep_mask = (seq == VocabSpec.SEP_ID)
            expected_sep = torch.zeros(self.seq_len, dtype=torch.bool)
            expected_sep[0::VocabSpec.DAY_LEN] = True
            return bool(torch.all(sep_mask == expected_sep.unsqueeze(0)).item())
        return False

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx]


# ==============================================================================
# 5. 损失函数与高速评估引擎 (支持解耦 5+3bit 辅助头 + 复合截面锚点 + 概率导出)
# ==============================================================================
def compute_loss(
    target_logits: torch.Tensor,
    feat_out,
    y: torch.Tensor,
    cfg: TrainConfig,
    is_eval: bool = False,
    aux_weight_override: float | None = None,
) -> torch.Tensor:
    mode = cfg.loss_mode
    K = VocabSpec.NUM_CLASSES
    warmup_tokens = cfg.context_warmup_days * VocabSpec.DAY_LEN
    ls = 0.0 if is_eval else cfg.label_smoothing
    aux_w = cfg.aux_feat_weight if (is_eval or aux_weight_override is None) else aux_weight_override

    if mode == 'last_target':
        last_y = y[:, -1] - VocabSpec.TARGET_OFFSET
        return F.cross_entropy(
            target_logits.squeeze(1),
            last_y,
            label_smoothing=ls
        )

    if mode == 'last_k_target' and cfg.fixed_day_layout:
        T = y.size(1)
        k_eff = min(cfg.last_k_days, (T - 1) // VocabSpec.DAY_LEN + 1)
        start = (T - 1) - (k_eff - 1) * VocabSpec.DAY_LEN
        t_logits_k = target_logits[:, start::VocabSpec.DAY_LEN, :]
        t_y_k = y[:, start::VocabSpec.DAY_LEN] - VocabSpec.TARGET_OFFSET
        return F.cross_entropy(
            t_logits_k.reshape(-1, K),
            t_y_k.reshape(-1),
            label_smoothing=ls
        )

    is_target = (y >= VocabSpec.TARGET_OFFSET) & (y < VocabSpec.TARGET_OFFSET + K)

    if mode == 'last_k_target':
        rev_cnt = torch.flip(is_target.long(), dims=[1]).cumsum(dim=1)
        order_from_end = torch.flip(rev_cnt, dims=[1])
        valid_target = is_target & (order_from_end <= cfg.last_k_days)
    elif mode in ('all_target', 'joint'):
        valid_target = is_target.clone()
        if warmup_tokens > 0 and y.size(1) > warmup_tokens:
            valid_target[:, :warmup_tokens] = False
    else:
        raise ValueError(f"未知的 loss_mode: {mode}")

    target_y = torch.where(valid_target, y - VocabSpec.TARGET_OFFSET, cfg.ignore_index)
    loss_target = F.cross_entropy(
        target_logits.reshape(-1, K),
        target_y.reshape(-1),
        ignore_index=cfg.ignore_index,
        label_smoothing=ls
    )

    if mode == 'joint' and feat_out is not None and aux_w > 0.0:
        is_feat = (y >= VocabSpec.FEAT_OFFSET) & (y < VocabSpec.VOCAB_SIZE)
        if warmup_tokens > 0 and y.size(1) > warmup_tokens:
            is_feat[:, :warmup_tokens] = False

        if isinstance(feat_out, tuple):
            # 5+3 bit 解耦头: CE(phase 32类) + CE(omega 8类)，与 256 联合熵严格同量纲
            phase_logits, omega_logits = feat_out
            raw_f = (y - VocabSpec.FEAT_OFFSET).clamp(0, VocabSpec.FEAT_VOCAB_SIZE - 1)
            n_omega = cfg.hilbert_sub_bins
            n_phase = VocabSpec.FEAT_VOCAB_SIZE // n_omega
            phase_y = torch.where(is_feat, raw_f // n_omega, cfg.ignore_index)
            omega_y = torch.where(is_feat, raw_f % n_omega, cfg.ignore_index)
            loss_phase = F.cross_entropy(
                phase_logits.reshape(-1, n_phase),
                phase_y.reshape(-1),
                ignore_index=cfg.ignore_index
            )
            loss_omega = F.cross_entropy(
                omega_logits.reshape(-1, n_omega),
                omega_y.reshape(-1),
                ignore_index=cfg.ignore_index
            )
            loss_feat = loss_phase + loss_omega
        else:
            feat_y = torch.where(is_feat, y - VocabSpec.FEAT_OFFSET, cfg.ignore_index)
            loss_feat = F.cross_entropy(
                feat_out.reshape(-1, VocabSpec.FEAT_VOCAB_SIZE),
                feat_y.reshape(-1),
                ignore_index=cfg.ignore_index
            )
        return loss_target + aux_w * loss_feat

    return loss_target


def _exact_roc_auc(probs_np: np.ndarray, trues_np: np.ndarray) -> float:
    n_pos = int(trues_np.sum())
    n_neg = len(trues_np) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = pd.Series(probs_np).rank(method='average').to_numpy(dtype=np.float64)
    return float((ranks[trues_np].sum() - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def _compute_daily_cs_metrics(
    probs_np: np.ndarray,
    trues_np: np.ndarray,
    targets_np: np.ndarray,
    val_dates: np.ndarray,
    top05_indices: np.ndarray
) -> dict:
    """基于 id1 (yyyyMMdd) 计算每日截面选股能力、时间集中度及四分类不可买漏入率"""
    order = np.argsort(val_dates, kind='mergesort')
    sorted_dates = val_dates[order]
    uniq_dates, starts = np.unique(sorted_dates, return_index=True)
    ends = np.append(starts[1:], len(sorted_dates))

    daily_aucs, daily_top5, daily_top10, daily_top1p, daily_bases = [], [], [], [], []
    daily_top10_unbuyable = []
    for s, e in zip(starts, ends):
        idx = order[s:e]
        d_p = probs_np[idx]
        d_y = trues_np[idx]
        d_t = targets_np[idx]

        auc = _exact_roc_auc(d_p, d_y)
        if not math.isnan(auc):
            daily_aucs.append(auc)

        d_ord = np.argsort(-d_p)
        k5 = min(5, len(idx))
        k10 = min(10, len(idx))
        k1p = max(1, int(len(idx) * 0.01))

        daily_top5.append(float(d_y[d_ord[:k5]].mean()))
        daily_top10.append(float(d_y[d_ord[:k10]].mean()))
        daily_top1p.append(float(d_y[d_ord[:k1p]].mean()))
        daily_bases.append(float(d_y.mean()))
        if VocabSpec.NUM_CLASSES == 4:
            daily_top10_unbuyable.append(float((d_t[d_ord[:k10]] >= 2).mean()))

    t05_dates = val_dates[top05_indices]
    u_t05, c_t05 = np.unique(t05_dates, return_counts=True)
    active_days = len(u_t05)
    max_day_share = float(c_t05.max() / max(1, len(top05_indices))) if len(c_t05) > 0 else 0.0
    top_day_id = int(u_t05[np.argmax(c_t05)]) if len(c_t05) > 0 else 0

    daily_auc_mean = float(np.mean(daily_aucs)) if daily_aucs else 0.0
    daily_top1p_mean = float(np.mean(daily_top1p)) if daily_top1p else 0.0

    return {
        'n_days': len(uniq_dates),
        'daily_auc': daily_auc_mean,
        'daily_combo': 0.5 * daily_auc_mean + 0.5 * daily_top1p_mean,
        'daily_base': float(np.mean(daily_bases)) if daily_bases else 0.0,
        'daily_top5': float(np.mean(daily_top5)) if daily_top5 else 0.0,
        'daily_top10': float(np.mean(daily_top10)) if daily_top10 else 0.0,
        'daily_top1p': daily_top1p_mean,
        'daily_top10_unbuyable': float(np.mean(daily_top10_unbuyable)) if daily_top10_unbuyable else None,
        't05_active_days': active_days,
        't05_max_day_share': max_day_share,
        't05_top_day': top_day_id,
    }


@torch.no_grad()
def evaluate_objective(
    model: nn.Module,
    val_data_gpu: torch.Tensor,
    cfg: TrainConfig,
    autocast_ctx_fn,
    val_dates: np.ndarray = None,
    return_preds: bool = False,
) -> dict:
    t_start = time.time()
    model.eval()
    device = val_data_gpu.device
    bs = min(cfg.val_batch_size, len(val_data_gpu))
    pos_cls = min(cfg.pos_class_idx, VocabSpec.NUM_CLASSES - 1)

    stage_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    stage_cnt = torch.zeros((), device=device, dtype=torch.long)
    last_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    correct_top1 = torch.zeros((), device=device, dtype=torch.long)
    total_samples = len(val_data_gpu)

    probs_full_list = []
    trues_list = []
    targets_list = []

    for i in range(0, total_samples, bs):
        val_seq = val_data_gpu[i:i + bs].long()
        actual_b = len(val_seq)

        if actual_b < bs:
            pad_seq = torch.full(
                (bs - actual_b, val_seq.size(1)),
                VocabSpec.SEP_ID,
                dtype=val_seq.dtype,
                device=device
            )
            val_seq_in = torch.cat([val_seq, pad_seq], dim=0)
        else:
            val_seq_in = val_seq

        vx = val_seq_in[:, :-1]
        vy_full = val_seq_in[:, 1:]

        with autocast_ctx_fn():
            t_logits_full, f_out_full = model(vx, mode=cfg.loss_mode)
            t_logits = t_logits_full[:actual_b]
            if isinstance(f_out_full, tuple):
                f_out = (f_out_full[0][:actual_b], f_out_full[1][:actual_b])
            elif f_out_full is not None:
                f_out = f_out_full[:actual_b]
            else:
                f_out = None
            vy = vy_full[:actual_b]
            b_loss = compute_loss(t_logits, f_out, vy, cfg, is_eval=True)

        is_valid_loss = ~torch.isnan(b_loss)
        stage_loss_sum += torch.where(is_valid_loss, b_loss.detach().to(torch.float64) * actual_b, 0.0)
        stage_cnt += is_valid_loss.long() * actual_b

        last_logits = t_logits[:, -1, :].float()
        last_target = vy[:, -1] - VocabSpec.TARGET_OFFSET

        last_loss_sum += F.cross_entropy(last_logits, last_target, reduction='sum').to(torch.float64)

        probs = F.softmax(last_logits, dim=-1)
        preds = probs.argmax(dim=-1)
        correct_top1 += (preds == last_target).sum()

        probs_full_list.append(probs)
        trues_list.append(last_target == pos_cls)
        targets_list.append(last_target)

    model.train()

    res = {
        'val_stage_loss': (stage_loss_sum / stage_cnt.clamp_min(1)).item(),
        'val_last_target_loss': (last_loss_sum / max(1, total_samples)).item(),
        'top1_acc': (correct_top1.float() / max(1, total_samples)).item(),
        'base_rate': 0.0,
        'P@0.50': 0.0, 'R@0.50': 0.0,
        'P@0.65': 0.0, 'cnt@0.65': 0,
        'P@0.75': 0.0, 'cnt@0.75': 0,
        'Top0.5%': 0.0, 'k05': 0,
        'Top0.1%': 0.0, 'k01': 0,
        'global_auc': 0.0,
        'cs': None,
        'val_sec': 0.0,
        'preds_pack': None,
    }

    if probs_full_list:
        all_probs_full = torch.cat(probs_full_list, dim=0)
        all_probs = all_probs_full[:, pos_cls]
        all_trues = torch.cat(trues_list)
        all_targets = torch.cat(targets_list)
        all_trues_f = all_trues.float()
        n_all = len(all_probs)

        pos_actual = int(all_trues.sum().item())
        res['base_rate'] = pos_actual / max(1, n_all)

        p50 = all_probs >= 0.50
        cnt50 = int(p50.sum().item())
        tp50 = int((p50 & all_trues).sum().item())
        res['P@0.50'] = tp50 / max(1, cnt50)
        res['R@0.50'] = tp50 / max(1, pos_actual)

        p65 = all_probs >= 0.65
        cnt65 = int(p65.sum().item())
        tp65 = int((p65 & all_trues).sum().item())
        res['P@0.65'] = tp65 / max(1, cnt65)
        res['cnt@0.65'] = cnt65

        p75 = all_probs >= 0.75
        cnt75 = int(p75.sum().item())
        tp75 = int((p75 & all_trues).sum().item())
        res['P@0.75'] = tp75 / max(1, cnt75)
        res['cnt@0.75'] = cnt75

        k_05 = max(1, int(n_all * 0.005))
        k_01 = max(1, int(n_all * 0.001))
        top05_idx_t = torch.topk(all_probs, k_05).indices
        res['Top0.5%'] = all_trues_f[top05_idx_t].mean().item()
        res['Top0.1%'] = all_trues_f[torch.topk(all_probs, k_01).indices].mean().item()
        res['k05'] = k_05
        res['k01'] = k_01

        probs_np = all_probs.cpu().numpy()
        trues_np = all_trues.cpu().numpy()
        targets_np = all_targets.cpu().numpy()
        g_auc = _exact_roc_auc(probs_np, trues_np)
        res['global_auc'] = 0.0 if math.isnan(g_auc) else g_auc

        if val_dates is not None and len(val_dates) == n_all:
            res['cs'] = _compute_daily_cs_metrics(
                probs_np, trues_np, targets_np, val_dates, top05_idx_t.cpu().numpy()
            )

        if return_preds:
            res['preds_pack'] = (all_probs_full.cpu().numpy().astype(np.float32), targets_np.astype(np.int8))

    res['val_sec'] = time.time() - t_start
    return res


# ==============================================================================
# 6. 优化器构建、超参打印与单阶段训练主循环
# ==============================================================================
def build_optimizer(model: nn.Module, cfg: TrainConfig):
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() < 2 or 'norm' in name or 'slot_emb' in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW([
        {'params': decay_params, 'weight_decay': cfg.weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ], lr=cfg.lr, fused=('cuda' in cfg.device))


def _format_class_dist(last_tokens: torch.Tensor) -> str:
    """统计末列各类别分布并计算理论多分类盲猜熵"""
    cls_ids = (last_tokens.long() - VocabSpec.TARGET_OFFSET)
    n = max(1, len(cls_ids))
    probs = []
    parts = []
    for k in range(VocabSpec.NUM_CLASSES):
        p = float((cls_ids == k).sum().item()) / n
        probs.append(p)
        parts.append(f"C{k}:{p:.4f}")
    ent = -sum(p * math.log(max(p, 1e-12)) for p in probs if p > 0)
    return " | ".join(parts) + f" (理论盲猜熵: {ent:.4f})"


def print_experiment_config(
    cfg: TrainConfig,
    model: nn.Module,
    anchor_metric: str,
    pos_cls: int,
    is_compiled: bool,
    eff_batch_size: int,
    train_steps_per_epoch: int,
    total_steps: int,
    run_limit_steps: int,
    warmup_steps: int,
    train_path: str,
    val_path: str,
    save_path: str,
    preds_path: str | None,
):
    raw_model = getattr(model, '_orig_mod', model)
    total_params = sum(p.numel() for p in raw_model.parameters())
    trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)

    head_dim = cfg.n_embd // cfg.n_head
    mlp_hidden = int(cfg.n_embd * 8 / 3)
    mlp_hidden = 32 * ((mlp_hidden + 32 - 1) // 32)
    min_lr = cfg.lr * cfg.min_lr_ratio
    slot_dims = head_dim - cfg.rope_day_dims if cfg.rope_mode == '2d' else 0
    aux_end = cfg.aux_feat_weight * cfg.aux_feat_min_ratio

    lines = [
        "-" * 92,
        f"  [实验超参数配置清单] Run={cfg.run_name} | Seed={cfg.seed}",
        "-" * 92,
        f"  [路径与词表]",
        f"    train={train_path}",
        f"    val  ={val_path if cfg.use_val else 'Disabled (use_val=False)'}",
        f"    ckpt ={save_path}",
        f"    preds={preds_path if preds_path else 'Disabled'}",
        f"    vocab={VocabSpec.VOCAB_SIZE} | classes={VocabSpec.NUM_CLASSES} (off={VocabSpec.TARGET_OFFSET}) | "
        f"sep={VocabSpec.SEP_ID} | feat={VocabSpec.FEAT_OFFSET}~{VocabSpec.VOCAB_SIZE - 1} ({VocabSpec.FEAT_VOCAB_SIZE}) | "
        f"day_len={VocabSpec.DAY_LEN}",
        f"  [模型架构] Params={total_params / 1e6:.3f}M ({total_params:,}, trainable={trainable_params:,})",
        f"    n_layer={cfg.n_layer} | n_head={cfg.n_head} | n_embd={cfg.n_embd} | head_dim={head_dim} | "
        f"mlp_hidden={mlp_hidden} | max_seq_len={cfg.max_seq_len}",
        f"    qk_norm={cfg.use_qk_norm} | slot_emb={cfg.use_slot_emb} | target_bias={cfg.use_target_bias} | "
        f"fixed_day_layout={cfg.fixed_day_layout}",
        f"    hilbert_2d_emb={cfg.use_hilbert_2d_emb} (sub_bins={cfg.hilbert_sub_bins}, mode={cfg.hilbert_phase_mode}, "
        f"harmonics={cfg.hilbert_fourier_harmonics}) | mask_hist_target={cfg.mask_hist_target}",
        f"    rope_mode={cfg.rope_mode} | day_dims={cfg.rope_day_dims} (base={cfg.rope_day_base}) | "
        f"slot_dims={slot_dims} (base={cfg.rope_slot_base})",
        f"  [损失函数]",
        f"    loss_mode={cfg.loss_mode} | aux_feat={cfg.aux_feat_weight:.3f}->{aux_end:.3f} "
        f"(decoupled={cfg.use_decoupled_feat_head}) | last_k={cfg.last_k_days} | "
        f"warmup_days={cfg.context_warmup_days} | label_smoothing={cfg.label_smoothing}",
        f"  [正则化与优化器]",
        f"    lr={cfg.lr:.2e} -> min_lr={min_lr:.2e} (ratio={cfg.min_lr_ratio}) | weight_decay={cfg.weight_decay}",
        f"    dropout={cfg.dropout} | token_dropout={cfg.token_dropout} | drop_hist_target={cfg.drop_hist_target}",
        f"    use_ema={cfg.use_ema} (decay={cfg.ema_decay}) | use_compile={cfg.use_compile} (active={is_compiled})",
        f"  [训练调度与早停]",
        f"    epochs={cfg.epochs} | batch_size={cfg.batch_size} (eff={eff_batch_size}) | val_batch_size={cfg.val_batch_size}",
        f"    steps/epoch={train_steps_per_epoch} | max_steps={cfg.max_train_steps} | total_steps={total_steps} | "
        f"run_limit={run_limit_steps} | warmup_steps={warmup_steps} ({cfg.warmup_ratio:.1%})",
        f"    eval_interval={cfg.eval_interval_steps} | patience={cfg.patience} | "
        f"anchor_metric={anchor_metric} | pos_class=C{pos_cls}",
        "-" * 92,
    ]
    print("\n".join(lines))


def run_training(cfg: TrainConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    train_path = os.path.join(cfg.base_dir, cfg.train_parquet)
    val_path = os.path.join(cfg.base_dir, cfg.val_parquet)
    save_path = os.path.join(cfg.base_dir, cfg.save_ckpt_path)
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    preds_path = None
    if cfg.use_val and cfg.save_val_preds:
        ckpt_stem = os.path.splitext(os.path.basename(save_path))[0]
        preds_path = os.path.join(os.path.dirname(os.path.abspath(save_path)), f"val_preds_{ckpt_stem}.parquet")

    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    enable_amp = ('cuda' in cfg.device)

    gpu_info = cfg.device
    if 'cuda' in cfg.device and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        gpu_info = f"{torch.cuda.get_device_name(0)} (SM {major}.{minor}, AMP={amp_dtype})"

    print("\n" + "=" * 92)
    print(f">> 启动单阶段训练 [{cfg.run_name}] | {gpu_info}")
    print("=" * 92)

    train_dataset = SequenceDataset(train_path)
    if cfg.fixed_day_layout and not train_dataset.is_fixed_layout:
        print("   >> [提示] 检测到非固定 18-slot 排布，自动回退至动态 2D 位置编码 (fixed_day_layout=False)")
        cfg.fixed_day_layout = False

    train_data_gpu = train_dataset.sequences.to(cfg.device)
    seq_len = train_dataset.seq_len
    n_days = (seq_len - 2) // VocabSpec.DAY_LEN
    assert seq_len <= cfg.max_seq_len, f"序列长度 {seq_len} 超过 max_seq_len={cfg.max_seq_len}!"

    pos_cls = min(cfg.pos_class_idx, VocabSpec.NUM_CLASSES - 1)
    train_days_str = ""
    if 'id1' in train_dataset.meta_df.columns:
        tr_d = train_dataset.meta_df['id1']
        train_days_str = f" | 日期:{tr_d.min()}~{tr_d.max()} ({tr_d.nunique()}天)"

    print(
        f"   >> 训练集加载完毕: {len(train_dataset)} 条样本 | seq_len={seq_len} (~{n_days}天){train_days_str} | "
        f"显存: {train_data_gpu.element_size() * train_data_gpu.nelement() / 1e6:.2f} MB"
    )
    print(f"   >> 训练集目标分布: {_format_class_dist(train_data_gpu[:, -1])}")

    val_data_gpu = None
    val_dates = None
    val_meta_df = None
    if cfg.use_val and os.path.exists(val_path):
        val_dataset = SequenceDataset(val_path)
        if cfg.fixed_day_layout and not val_dataset.is_fixed_layout:
            print("   >> [提示] 验证集非固定 18-slot 排布，自动回退至动态 2D 位置编码 (fixed_day_layout=False)")
            cfg.fixed_day_layout = False
        val_data_gpu = val_dataset.sequences.to(cfg.device)
        val_meta_df = val_dataset.meta_df
        val_days_str = ""
        if 'id1' in val_meta_df.columns:
            val_dates = val_meta_df['id1'].to_numpy(dtype=np.int32)
            val_days_str = f" | 日期:{val_dates.min()}~{val_dates.max()} ({len(np.unique(val_dates))}天)"

        print(f"   >> 验证集加载完毕: {len(val_dataset)} 条样本{val_days_str} | val_bs={cfg.val_batch_size} | 关注类: C{pos_cls}")
        print(f"   >> 验证集目标分布: {_format_class_dist(val_data_gpu[:, -1])}")
    else:
        preds_path = None
        print(f"   >> [实盘全量裸跑模式] use_val={cfg.use_val}，将跑至设定步数并保存平滑训练 Loss 最低权重。")

    cs_anchors = ('daily_combo', 'daily_auc', 'daily_top1p', 'daily_top10')
    anchor_metric = cfg.anchor_metric
    if anchor_metric in cs_anchors and val_dates is None:
        print(f"   >> [警告] 未找到 id1 日期列，anchor_metric={anchor_metric} 自动回退为 val_last_target_loss")
        anchor_metric = 'val_last_target_loss'
    higher_is_better = anchor_metric in (*cs_anchors, 'global_auc')

    model = MiniQuantGPT(cfg).to(cfg.device)
    optimizer = build_optimizer(model, cfg)

    is_compiled = False
    if 'cuda' in cfg.device and cfg.use_compile:
        major, minor = torch.cuda.get_device_capability()
        if major >= 8:
            try:
                model = torch.compile(model)
                is_compiled = True
                print(f"   >> [torch.compile] 已开启 (SM {major}.{minor}) — 首次前向编译约需 20~60 秒，属正常现象")
            except Exception as e:
                print(f"   >> [torch.compile] 跳过: {e}")
        else:
            print(f"   >> [torch.compile] 自动跳过 (SM {major}.{minor} < 8.0)")

    raw_model = getattr(model, '_orig_mod', model)
    ema = ModelEMA(raw_model, decay=cfg.ema_decay) if cfg.use_ema else None
    scaler = torch.amp.GradScaler('cuda') if (enable_amp and amp_dtype == torch.float16) else None

    def get_autocast_ctx():
        return torch.amp.autocast(
            device_type=('cuda' if 'cuda' in cfg.device else 'cpu'),
            dtype=amp_dtype,
            enabled=enable_amp
        )

    eff_batch_size = min(cfg.batch_size, len(train_data_gpu))
    train_steps_per_epoch = max(1, len(train_data_gpu) // eff_batch_size)
    total_steps = min(cfg.max_train_steps, cfg.epochs * train_steps_per_epoch)
    run_limit_steps = min(total_steps, cfg.stop_at_step) if cfg.stop_at_step > 0 else total_steps
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    print_experiment_config(
        cfg=cfg,
        model=model,
        anchor_metric=anchor_metric,
        pos_cls=pos_cls,
        is_compiled=is_compiled,
        eff_batch_size=eff_batch_size,
        train_steps_per_epoch=train_steps_per_epoch,
        total_steps=total_steps,
        run_limit_steps=run_limit_steps,
        warmup_steps=warmup_steps,
        train_path=train_path,
        val_path=val_path,
        save_path=save_path,
        preds_path=preds_path,
    )

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    def get_aux_weight(step: int) -> float:
        if cfg.aux_feat_weight <= 0.0 or cfg.aux_feat_min_ratio >= 1.0:
            return cfg.aux_feat_weight
        progress = min(1.0, float(step) / float(max(1, total_steps)))
        decay = cfg.aux_feat_min_ratio + 0.5 * (1.0 - cfg.aux_feat_min_ratio) * (1.0 + math.cos(math.pi * progress))
        return cfg.aux_feat_weight * decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_metric = float('-inf') if (val_data_gpu is not None and higher_is_better) else float('inf')
    best_save_metrics = None
    patience_counter = 0
    global_step = 0
    early_stopped = False
    interval_loss_sum = torch.tensor(0.0, device=cfg.device)
    interval_step_count = 0

    def _save_checkpoint(metric_name: str, metric_val: float, metrics_dict: dict):
        payload = {
            'run_name': cfg.run_name,
            'seq_len': seq_len,
            'use_ema': cfg.use_ema,
            'vocab_cfg': {
                'SEP_ID': VocabSpec.SEP_ID,
                'TARGET_OFFSET': VocabSpec.TARGET_OFFSET,
                'NUM_CLASSES': VocabSpec.NUM_CLASSES,
                'FEAT_OFFSET': VocabSpec.FEAT_OFFSET,
                'FEAT_VOCAB_SIZE': VocabSpec.FEAT_VOCAB_SIZE,
                'VOCAB_SIZE': VocabSpec.VOCAB_SIZE,
                'DAY_LEN': VocabSpec.DAY_LEN,
                'MAX_SLOTS': VocabSpec.MAX_SLOTS,
            },
            'model_cfg': {
                'max_seq_len': cfg.max_seq_len,
                'n_layer': cfg.n_layer,
                'n_head': cfg.n_head,
                'n_embd': cfg.n_embd,
                'use_qk_norm': cfg.use_qk_norm,
                'use_slot_emb': cfg.use_slot_emb,
                'use_target_bias': cfg.use_target_bias,
                'fixed_day_layout': cfg.fixed_day_layout,
                'use_hilbert_2d_emb': cfg.use_hilbert_2d_emb,
                'hilbert_sub_bins': cfg.hilbert_sub_bins,
                'hilbert_phase_mode': cfg.hilbert_phase_mode,
                'hilbert_fourier_harmonics': cfg.hilbert_fourier_harmonics,
                'use_decoupled_feat_head': cfg.use_decoupled_feat_head,
                'mask_hist_target': cfg.mask_hist_target,
                'rope_mode': cfg.rope_mode,
                'rope_day_dims': cfg.rope_day_dims,
                'rope_day_base': cfg.rope_day_base,
                'rope_slot_base': cfg.rope_slot_base,
                'loss_mode': cfg.loss_mode,
                'aux_feat_weight': cfg.aux_feat_weight,
            },
            'best_metric_name': metric_name,
            'best_metric': metric_val,
            'metrics': metrics_dict,
            'model_state_dict': raw_model.state_dict(),
        }
        torch.save(payload, save_path)

    def _save_val_predictions(preds_pack):
        if preds_path is None or preds_pack is None:
            return
        probs_4, targets_np = preds_pack
        out_cols = {}
        if val_meta_df is not None:
            for c in val_meta_df.columns:
                out_cols[c] = val_meta_df[c].to_numpy(dtype=np.int32, copy=False)
        out_cols['target'] = targets_np
        for k in range(probs_4.shape[1]):
            out_cols[f'p{k}'] = probs_4[:, k]
        pd.DataFrame(out_cols).to_parquet(preds_path, index=False, compression='snappy')

    model.train()
    num_samples = len(train_data_gpu)
    t_run_start = time.time()

    for epoch in range(cfg.epochs):
        indices = torch.randperm(num_samples, device=cfg.device)
        steps_to_run = min(train_steps_per_epoch, run_limit_steps - global_step)
        pbar = tqdm(range(steps_to_run), desc=f"[{cfg.run_name}] Epoch {epoch + 1}/{cfg.epochs}")

        for batch_idx in pbar:
            global_step += 1
            start = batch_idx * eff_batch_size
            batch_indices = indices[start:start + eff_batch_size]

            seq = train_data_gpu[batch_indices].long()
            x = seq[:, :-1]
            y = seq[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            cur_aux_w = get_aux_weight(global_step)

            with get_autocast_ctx():
                t_logits, f_out = model(x, mode=cfg.loss_mode)
                loss = compute_loss(t_logits, f_out, y, cfg, is_eval=False, aux_weight_override=cur_aux_w)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
                    if ema is not None:
                        ema.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                if ema is not None:
                    ema.update()

            interval_loss_sum += loss.detach()
            interval_step_count += 1

            if global_step % 20 == 0 or global_step == run_limit_steps:
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'LR': f'{scheduler.get_last_lr()[0]:.2e}',
                    'AuxW': f'{cur_aux_w:.3f}',
                })

            if global_step % cfg.eval_interval_steps == 0 or global_step == run_limit_steps:
                smoothed_train_loss = (interval_loss_sum / max(1, interval_step_count)).item()
                interval_loss_sum.zero_()
                interval_step_count = 0

                if val_data_gpu is not None:
                    if ema is not None:
                        ema.apply_to_model()
                    try:
                        ev = evaluate_objective(
                            model, val_data_gpu, cfg, get_autocast_ctx,
                            val_dates=val_dates,
                            return_preds=(preds_path is not None)
                        )
                        ema_tag = "[EMA] " if ema is not None else ""
                        br = ev['base_rate']
                        cs = ev['cs']

                        log_msg = (
                            f"\n[Step {global_step:05d}] {ema_tag}Train({cfg.loss_mode}): {smoothed_train_loss:.4f} (auxW:{cur_aux_w:.3f}) | "
                            f"Val({cfg.loss_mode}): {ev['val_stage_loss']:.4f} | Val Last-Target: {ev['val_last_target_loss']:.4f} | "
                            f"Acc(4类): {ev['top1_acc']:.4f} | C{pos_cls} GlobalAUC: {ev['global_auc']:.4f} (val:{ev['val_sec']:.1f}s)\n"
                            f"   ├─ [Class {pos_cls} 可买H>2% (基准:{br:.4f})] "
                            f"P@0.50: {ev['P@0.50']:.4f} (R:{ev['R@0.50']:.4f}) | "
                            f"P@0.65: {ev['P@0.65']:.4f} (数:{ev['cnt@0.65']}) | "
                            f"P@0.75: {ev['P@0.75']:.4f} (数:{ev['cnt@0.75']})\n"
                            f"   ├─ [全局排序] Top0.5%: {ev['Top0.5%']:.4f} (数:{ev['k05']}, {ev['Top0.5%'] / max(br, 1e-6):.2f}x) | "
                            f"Top0.1%: {ev['Top0.1%']:.4f} (数:{ev['k01']}, {ev['Top0.1%'] / max(br, 1e-6):.2f}x)"
                        )
                        if cs is not None:
                            leak_str = (
                                f" | Top10不可买漏入:{cs['daily_top10_unbuyable'] * 100:.1f}%"
                                if cs['daily_top10_unbuyable'] is not None else ""
                            )
                            log_msg += (
                                f"\n   └─ [每日截面({cs['n_days']}天)] DailyAUC: {cs['daily_auc']:.4f} | Combo: {cs['daily_combo']:.4f} | "
                                f"日均Top5: {cs['daily_top5']:.4f} | 日均Top10: {cs['daily_top10']:.4f} | "
                                f"日均Top1%: {cs['daily_top1p']:.4f} (日均基准:{cs['daily_base']:.4f}){leak_str} | "
                                f"Top0.5%覆盖:{cs['t05_active_days']}/{cs['n_days']}天 "
                                f"(峰值:{cs['t05_max_day_share'] * 100:.1f}% @{cs['t05_top_day']})"
                            )
                        print(log_msg)

                        if anchor_metric == 'daily_combo':
                            metric_val = cs['daily_combo']
                        elif anchor_metric == 'daily_auc':
                            metric_val = cs['daily_auc']
                        elif anchor_metric == 'daily_top1p':
                            metric_val = cs['daily_top1p']
                        elif anchor_metric == 'daily_top10':
                            metric_val = cs['daily_top10']
                        elif anchor_metric == 'global_auc':
                            metric_val = ev['global_auc']
                        elif anchor_metric == 'val_stage_loss':
                            metric_val = ev['val_stage_loss']
                        else:
                            metric_val = ev['val_last_target_loss']

                        is_better = (metric_val > best_metric) if higher_is_better else (metric_val < best_metric)
                        if is_better:
                            best_metric = metric_val
                            patience_counter = 0
                            save_metrics = {
                                'step': global_step,
                                'train_loss': smoothed_train_loss,
                                'val_stage_loss': ev['val_stage_loss'],
                                'val_last_target_loss': ev['val_last_target_loss'],
                                'top1_acc': ev['top1_acc'],
                                'global_auc': ev['global_auc'],
                                'base_rate': br,
                                'P@0.50': ev['P@0.50'], 'R@0.50': ev['R@0.50'],
                                'P@0.65': ev['P@0.65'], 'cnt@0.65': ev['cnt@0.65'],
                                'P@0.75': ev['P@0.75'], 'cnt@0.75': ev['cnt@0.75'],
                                'Top0.5%': ev['Top0.5%'], 'Top0.1%': ev['Top0.1%'],
                            }
                            if cs is not None:
                                save_metrics.update({
                                    'daily_auc': cs['daily_auc'],
                                    'daily_combo': cs['daily_combo'],
                                    'daily_top5': cs['daily_top5'],
                                    'daily_top10': cs['daily_top10'],
                                    'daily_top1p': cs['daily_top1p'],
                                    'daily_top10_unbuyable': cs['daily_top10_unbuyable'],
                                    't05_active_days': cs['t05_active_days'],
                                    't05_max_day_share': cs['t05_max_day_share'],
                                })
                            best_save_metrics = save_metrics
                            _save_checkpoint(anchor_metric, metric_val, save_metrics)
                            _save_val_predictions(ev['preds_pack'])
                            print(f"   ★ 最佳模型已保存 -> {save_path} ({anchor_metric}: {metric_val:.4f})")
                        else:
                            patience_counter += 1
                            if patience_counter >= cfg.patience:
                                early_stopped = True
                    finally:
                        if ema is not None:
                            ema.restore_model()

                    if early_stopped:
                        print(f"\n>> Early Stopping 触发! 连续 {cfg.patience} 次验证未提升。")
                        break
                else:
                    print(f"\n[Step {global_step:05d} 实盘裸跑] 平滑 Train Loss: {smoothed_train_loss:.4f}")
                    if smoothed_train_loss < best_metric:
                        best_metric = smoothed_train_loss
                        best_save_metrics = {
                            'step': global_step,
                            'smoothed_train_loss': smoothed_train_loss,
                        }
                        if ema is not None:
                            ema.apply_to_model()
                        try:
                            _save_checkpoint('smoothed_train_loss', smoothed_train_loss, best_save_metrics)
                        finally:
                            if ema is not None:
                                ema.restore_model()
                        print(f"   ★ 平滑 Train Loss 创新低，模型已保存 -> {save_path}")

            if global_step >= run_limit_steps:
                break

        if early_stopped or global_step >= run_limit_steps:
            break

    stop_reason = (
        f"EarlyStop(patience={cfg.patience})" if early_stopped
        else f"ReachedLimit(step={global_step}/{run_limit_steps})"
    )
    print("\n" + "=" * 92)
    print(f">> [{cfg.run_name}] 训练结束 | 原因: {stop_reason} | 总步数: {global_step} | 总耗时: {time.time() - t_run_start:.1f}s")
    if best_save_metrics is not None:
        summary_parts = [f"BestStep={best_save_metrics.get('step')}"]
        if val_data_gpu is not None:
            summary_parts.append(f"Anchor({anchor_metric})={best_metric:.4f}")
            if anchor_metric != 'val_last_target_loss':
                summary_parts.append(f"ValLastCE={best_save_metrics['val_last_target_loss']:.4f}")
            if anchor_metric != 'global_auc':
                summary_parts.append(f"GlobalAUC={best_save_metrics['global_auc']:.4f}")
            if 'daily_auc' in best_save_metrics:
                if anchor_metric != 'daily_auc':
                    summary_parts.append(f"DailyAUC={best_save_metrics['daily_auc']:.4f}")
                summary_parts.append(f"DailyTop1%={best_save_metrics['daily_top1p']:.4f}")
                summary_parts.append(f"DailyTop10={best_save_metrics['daily_top10']:.4f}")
        else:
            summary_parts.append(f"BestTrainLoss={best_metric:.4f}")
        print("   >> 最佳结果: " + " | ".join(summary_parts))
    print(
        f"   >> 核心参数速查: L={cfg.n_layer} H={cfg.n_head} D={cfg.n_embd} | "
        f"hilbert=({cfg.use_hilbert_2d_emb},{cfg.hilbert_phase_mode},sub={cfg.hilbert_sub_bins}) | "
        f"mask_hist={cfg.mask_hist_target} | loss={cfg.loss_mode}(aux={cfg.aux_feat_weight}->{cfg.aux_feat_weight*cfg.aux_feat_min_ratio:.2f}, "
        f"decoupled={cfg.use_decoupled_feat_head}, ls={cfg.label_smoothing}) | "
        f"lr={cfg.lr:.2e} wd={cfg.weight_decay} | bs={eff_batch_size} | seed={cfg.seed}"
    )
    print(f"   >> 权重路径: {save_path}")
    if preds_path and os.path.exists(preds_path):
        print(f"   >> 验证预测: {preds_path}")
    print("=" * 92)
    return model


# ==============================================================================
# 7. 仿真数据生成器 (16天 x 18 + 2 = 290列, SEP_ID=63, 四分类 0/1/2/3)
# ==============================================================================
def generate_mock_dataset_if_needed(cfg: TrainConfig, num_days: int = 16):
    train_path = os.path.join(cfg.base_dir, cfg.train_parquet)
    val_path = os.path.join(cfg.base_dir, cfg.val_parquet)
    if os.path.exists(train_path) or not cfg.auto_generate_mock:
        return

    os.makedirs(cfg.base_dir, exist_ok=True)
    print(f"\n>> 未检测到 {train_path}，正在生成 {num_days} 天四分类仿真数据集用于冒烟测试...")
    rng = np.random.default_rng(2026)
    seq_len = num_days * VocabSpec.DAY_LEN + 2

    for fpath, n_samples, start_date, n_trade_days in [
        (train_path, 4096, 20260101, 20),
        (val_path, 1024, 20260201, 10),
    ]:
        phi_bins = rng.integers(0, 32, size=(n_samples, num_days, VocabSpec.NUM_FEATS), dtype=np.int16)
        w_bins = rng.integers(0, 8, size=(n_samples, num_days, VocabSpec.NUM_FEATS), dtype=np.int16)
        feats = (phi_bins << 3) | w_bins

        labels = np.zeros((n_samples, num_days + 1), dtype=np.int16)
        labels[:, 0] = rng.choice(VocabSpec.NUM_CLASSES, size=n_samples, p=[0.60, 0.35, 0.01, 0.04])
        for d in range(num_days):
            ang = (phi_bins[:, d, -1] + 0.5) * (2.0 * np.pi / 32.0)
            score = 0.4 * np.cos(ang) + 0.25 * (w_bins[:, d, -1] / 7.0) + rng.normal(0.0, 0.25, size=n_samples)
            hit_2pct = (score > 0.25).astype(np.int16)
            unbuyable = (w_bins[:, d, -1] == 7).astype(np.int16) & (phi_bins[:, d, -1] > 28)
            labels[:, d + 1] = unbuyable * 2 + hit_2pct

        seq = np.zeros((n_samples, seq_len), dtype=np.int16)
        for d in range(num_days):
            b = d * VocabSpec.DAY_LEN
            seq[:, b] = VocabSpec.SEP_ID
            seq[:, b + 1] = labels[:, d] + VocabSpec.TARGET_OFFSET
            seq[:, b + 2:b + VocabSpec.DAY_LEN] = feats[:, d, :] + VocabSpec.FEAT_OFFSET

        seq[:, -2] = VocabSpec.SEP_ID
        seq[:, -1] = labels[:, num_days] + VocabSpec.TARGET_OFFSET

        meta = {
            'id0': np.arange(600000, 600000 + n_samples, dtype=np.int32),
            'id1': (start_date + (np.arange(n_samples) % n_trade_days)).astype(np.int32),
            'id2': np.zeros(n_samples, dtype=np.int32),
        }
        seq_dict = {f"t{k}": seq[:, k] for k in range(seq_len)}
        pd.DataFrame({**meta, **seq_dict}).to_parquet(fpath, engine='pyarrow', index=False)

    print(f"   >> 仿真数据已生成: {train_path} & {val_path} (seq_len={seq_len}, SEP={VocabSpec.SEP_ID})")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cfg.save_ckpt_path = f"../pth/pth_{sys.argv[1]}"
        print(f">> 命令行指定权重保存路径: {cfg.save_ckpt_path}")

    generate_mock_dataset_if_needed(cfg, num_days=16)
    run_training(cfg)
