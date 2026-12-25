# -*- coding: utf-8 -*-
"""
train.py
Quant-GPT 轻量级单阶段自回归训练引擎 (~0.65M - 0.88M 参数)
适配格式:
  - Parquet 元数据列: id0, id1, id2, ... (int32)
  - Parquet 序列列  : t0, t1, t2, ...    (int16)
  - 单日序列排布    : <sep> <target_label> <f0> <f1> ... <f15>  (18 tokens/天)
  - 序列末尾收尾    : ... <sep> <target_label>                  (2 tokens)
  - 典型长度        : 16天 = 290列 | 32天 = 578列
"""

import os
import sys
import math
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
# 1. 全局词表规范与训练超参数配置
# ==============================================================================
class VocabSpec:
    """
    320 词表物理分配规范 (64 对齐):
      0         : <sep>          (日定界符 & 预测明日 <target_label> 触发符)
      1 ~ K     : <target_label> (预留 1 ~ 63, 二分类用 1,2; 多分类用 1..K)
      64 ~ 319  : <f0> ~ <f15>   (共用 256 词表: 原始特征分箱 0~255 加上偏移 64)
    """
    SEP_ID: int = 0
    TARGET_OFFSET: int = 1
    NUM_CLASSES: int = 2            # 标签类别数: 二分类=2, 多分类按需修改 (需 <= 63)

    FEAT_OFFSET: int = 64           # 特征词表起始 ID (预留 1~63 给 target_label)
    FEAT_VOCAB_SIZE: int = 256      # f0..f15 共用词表大小
    VOCAB_SIZE: int = 320           # 64 + 256 = 320

    NUM_FEATS: int = 16             # 每天特征数 f0..f15
    DAY_LEN: int = 18               # <sep>(1) + <target>(1) + f0..f15(16)
    MAX_SLOTS: int = 32             # 槽位嵌入与 2D RoPE 槽位表上限 (>= DAY_LEN)


class TrainConfig:
    # === [A] 任务与文件路径 ===
    run_name: str = "QuantGPT_Mini_16D"
    base_dir: str = r"../tmp"
    train_parquet: str = "ds_16d_train.parquet"
    val_parquet: str = "ds_16d_val.parquet"
    save_ckpt_path: str = "ckpt_mini.pth"
    auto_generate_mock: bool = True         # 找不到训练文件时自动生成 16 天仿真数据跑通测试

    # === [B] 损失函数配置 ===
    # 可选值:
    #   'all_target'    : 计算全序列每一天 <target_label> 的交叉熵 (推荐主力，梯度最稳)
    #   'last_k_target' : 仅计算最后 last_k_days 天的 <target_label>
    #   'last_target'   : 仅计算最末尾明日 1 个 <target_label>
    #   'joint'         : all_target + aux_feat_weight * 特征(f0..f15)自回归辅助 Loss
    loss_mode: str = "all_target"
    last_k_days: int = 4                    # loss_mode == 'last_k_target' 时生效
    aux_feat_weight: float = 0.2            # loss_mode == 'joint' 时的特征自回归辅助权重
    context_warmup_days: int = 2            # all_target/joint 下跳过前 N 天缺乏上下文的目标 (16天建议 2, 32天建议 4)
    label_smoothing: float = 0.0            # 噪声大/易过拟合时可设为 0.02 ~ 0.05
    ignore_index: int = -100

    # === [C] 轻量级模型架构 (~0.85M 参数; 改为 n_layer=3 即 ~0.65M) ===
    max_seq_len: int = 1024                 # 足够覆盖 16天(290) ~ 32天(578) ~ 56天(1010)
    n_layer: int = 4                        # 4 层 (~0.85M) | 3 层 (~0.65M)
    n_head: int = 4                         # 4 头 (head_dim = 128 // 4 = 32, 对齐 SDPA/FlashAttention)
    n_embd: int = 128                       # 128 维隐藏表示
    use_qk_norm: bool = True                # QK-Norm 稳定注意力分布
    use_slot_emb: bool = True               # 强烈建议开启：为共用词表的 f0..f15 提供独立槽位特征偏置

    # 2D 层次化 RoPE (针对 16~32 天短序列调优频率基数)
    rope_mode: str = '2d'                   # '2d' | '1d'
    rope_day_dims: int = 16                 # 天轴 16 维 + 槽位轴 16 维 = head_dim(32)
    rope_day_base: float = 100.0            # 跨度 16~32 天，较低 base 提供更清晰的天间相对相位分辨
    rope_slot_base: float = 100.0           # 跨度 0~17 槽位

    # === [D] 中小样本正则化与优化器 ===
    dropout: float = 0.20                   # 两三年小样本适当提高 Dropout 抗过拟合
    token_dropout: float = 0.10             # 仅随机置零特征 token (idx >= 64)，保护 <sep> 和 <target>
    drop_hist_target: bool = False          # 若希望历史 <target_label> 也参与 token_dropout 则设为 True
    weight_decay: float = 0.08
    lr: float = 4e-4                        # <1M 小模型可用略高学习率加速收敛
    min_lr_ratio: float = 0.05
    warmup_ratio: float = 0.08
    epochs: int = 20
    batch_size: int = 128

    # === [E] 验证早停 vs 实盘全量裸跑 ===
    use_val: bool = True                    # False: 实盘全量裸跑模式 (不加载验证集)
    eval_interval_steps: int = 100
    patience: int = 8
    anchor_on_last_target: bool = True      # True: 一律以验证集 Last-Target Loss 作为保存最优模型的唯一标准
    pos_class_idx: int = 1                  # 监控高置信度胜率的关注类别索引 (0..K-1, 二分类时 1 为正类)

    max_train_steps: int = 3000             # 决定余弦退火周期上限
    stop_at_step: int = 0                   # >0 时提前在指定步数停机 (实盘裸跑复用验证最佳步数时很有用)

    seed: int = 42
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'


cfg = TrainConfig()


# ==============================================================================
# 2. 轻量级模型骨干 (RMSNorm + QK-Norm + SwiGLU + 2D RoPE + SlotEmb + 双解耦头)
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
    """
    基于 <sep> (ID=0) 位置向量化推导 2D 坐标 (适配 f0..f15 共用词表):
      - day : 每遇到一次 <sep> 加 1 (0, 1, ..., D; 末尾触发符 <sep> 落在第 D 天)
      - slot: 距离当前天 <sep> 的相对步数 (<sep>=0, <target>=1, f0=2, ..., f15=17)
    """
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
        # 小模型按 32 对齐隐藏层维度: n_embd=128 -> 352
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
        self.wte = nn.Embedding(VocabSpec.VOCAB_SIZE, config.n_embd)
        self.slot_emb = nn.Embedding(VocabSpec.MAX_SLOTS, config.n_embd) if config.use_slot_emb else None
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = RMSNorm(config.n_embd)

        # 解耦输出头: 避免 <target_label> 与特征/<sep> 竞争 Softmax 概率
        self.target_head = nn.Linear(config.n_embd, VocabSpec.NUM_CLASSES, bias=False)
        self.use_feat_head = (config.loss_mode == 'joint' and config.aux_feat_weight > 0.0)
        self.feat_head = nn.Linear(config.n_embd, VocabSpec.FEAT_VOCAB_SIZE, bias=False) if self.use_feat_head else None

        head_dim = config.n_embd // config.n_head
        if config.rope_mode == '2d':
            day_dims = config.rope_day_dims
            slot_dims = head_dim - day_dims
            assert day_dims % 2 == 0 and slot_dims % 2 == 0 and 0 < day_dims < head_dim, \
                f"rope_day_dims={day_dims} 非法 (head_dim={head_dim}, 两轴维数都须为正偶数)"
            d_cos, d_sin = precompute_rope_table(config.max_seq_len, day_dims, config.rope_day_base)
            s_cos, s_sin = precompute_rope_table(VocabSpec.MAX_SLOTS, slot_dims, config.rope_slot_base)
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
        """
        返回: (target_logits, feat_logits)
          - mode == 'last_target': ([B, 1, K], None)
          - 其他模式             : ([B, T, K], [B, T, 256] 或 None)
        """
        need_2d = (self.config.rope_mode == '2d') or (self.slot_emb is not None)
        if need_2d:
            max_day = self.rope_day_cos.size(0) - 1 if self.config.rope_mode == '2d' else self.config.max_seq_len - 1
            day, slot = build_2d_positions(idx, max_day=max_day)

        x = self.wte(idx)

        # Token Dropout: 100% 保护 <sep>(0)，默认也保护历史 <target_label>
        if self.training and self.config.token_dropout > 0.0:
            if self.config.drop_hist_target:
                is_droppable = (idx != VocabSpec.SEP_ID)
            else:
                is_droppable = (idx >= VocabSpec.FEAT_OFFSET)
            drop_mask = is_droppable & (torch.rand_like(idx, dtype=x.dtype) < self.config.token_dropout)
            x = x * (~drop_mask).unsqueeze(-1).to(x.dtype)

        # 槽位偏置在 Token Dropout 之后叠加，确保即使某特征被 mask，模型仍知晓其槽位身份
        if self.slot_emb is not None:
            x = x + self.slot_emb(slot)

        x = self.drop(x)

        if self.config.rope_mode == '2d':
            cos = torch.cat([self.rope_day_cos[day], self.rope_slot_cos[slot]], dim=-1).unsqueeze(1)
            sin = torch.cat([self.rope_day_sin[day], self.rope_slot_sin[slot]], dim=-1).unsqueeze(1)
        else:
            cos, sin = self.cos, self.sin

        for block in self.blocks:
            x = block(x, cos, sin)

        if mode == 'last_target':
            h_last = self.ln_f(x[:, -1:, :])
            return self.target_head(h_last), None

        h = self.ln_f(x)
        target_logits = self.target_head(h)
        feat_logits = self.feat_head(h) if (mode == 'joint' and self.feat_head is not None) else None
        return target_logits, feat_logits


# ==============================================================================
# 3. 数据集加载 (int32 元数据 + int16 序列显存驻留 + 词表合规自检)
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

        self._sanity_check(parquet_file)

    def _sanity_check(self, path: str):
        seq = self.sequences
        min_v, max_v = int(seq.min().item()), int(seq.max().item())
        if min_v < 0 or max_v >= VocabSpec.VOCAB_SIZE:
            raise ValueError(f"[{path}] Token ID 越界: [{min_v}, {max_v}], 允许范围 [0, {VocabSpec.VOCAB_SIZE - 1}]")

        # 校验末尾收尾结构: [..., <sep>=0, <target_label>=1..K]
        if not torch.all(seq[:, -2] == VocabSpec.SEP_ID):
            bad_cnt = int((seq[:, -2] != VocabSpec.SEP_ID).sum().item())
            raise ValueError(f"[{path}] 倒数第 2 列应全为 <sep>={VocabSpec.SEP_ID}，发现 {bad_cnt} 条异常样本！")

        last_t = seq[:, -1]
        valid_last = (last_t >= VocabSpec.TARGET_OFFSET) & (last_t < VocabSpec.TARGET_OFFSET + VocabSpec.NUM_CLASSES)
        if not torch.all(valid_last):
            bad_vals = torch.unique(last_t[~valid_last]).tolist()
            raise ValueError(
                f"[{path}] 最后一列 <target_label> 应落在 [{VocabSpec.TARGET_OFFSET}, "
                f"{VocabSpec.TARGET_OFFSET + VocabSpec.NUM_CLASSES - 1}]，发现非法值: {bad_vals}"
            )

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx]


# ==============================================================================
# 4. 损失函数与验证集评估引擎
# ==============================================================================
def compute_loss(
    target_logits: torch.Tensor,
    feat_logits: torch.Tensor,
    y: torch.Tensor,
    cfg: TrainConfig
) -> torch.Tensor:
    mode = cfg.loss_mode
    K = VocabSpec.NUM_CLASSES
    warmup_tokens = cfg.context_warmup_days * VocabSpec.DAY_LEN

    if mode == 'last_target':
        last_y = y[:, -1] - VocabSpec.TARGET_OFFSET
        return F.cross_entropy(
            target_logits.squeeze(1),
            last_y,
            label_smoothing=cfg.label_smoothing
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
        label_smoothing=cfg.label_smoothing
    )

    if mode == 'joint' and feat_logits is not None and cfg.aux_feat_weight > 0.0:
        is_feat = (y >= VocabSpec.FEAT_OFFSET) & (y < VocabSpec.VOCAB_SIZE)
        if warmup_tokens > 0 and y.size(1) > warmup_tokens:
            is_feat[:, :warmup_tokens] = False
        feat_y = torch.where(is_feat, y - VocabSpec.FEAT_OFFSET, cfg.ignore_index)
        loss_feat = F.cross_entropy(
            feat_logits.reshape(-1, VocabSpec.FEAT_VOCAB_SIZE),
            feat_y.reshape(-1),
            ignore_index=cfg.ignore_index
        )
        return loss_target + cfg.aux_feat_weight * loss_feat

    return loss_target


@torch.no_grad()
def evaluate_objective(model: nn.Module, val_data_gpu: torch.Tensor, cfg: TrainConfig, autocast_ctx_fn):
    """
    验证集全样本客观评估 (支持二分类与多分类):
    返回: (stage_loss, last_loss, top1_acc, base_rate, p50, r50, p65, p75, cnt65, cnt75)
    """
    model.eval()
    bs = min(cfg.batch_size, len(val_data_gpu))
    pos_cls = min(cfg.pos_class_idx, VocabSpec.NUM_CLASSES - 1)

    stage_loss_sum = 0.0
    stage_cnt = 0
    last_loss_sum = 0.0
    total_samples = 0
    correct_top1 = 0

    pos_actual = 0
    tp_50 = fp_50 = 0
    tp_65 = fp_65 = 0
    tp_75 = fp_75 = 0

    for i in range(0, len(val_data_gpu), bs):
        val_seq = val_data_gpu[i:i + bs].long()
        actual_b = len(val_seq)

        # 尾部残缺 Batch 零填充，防止触发 torch.compile 动态 shape 重编译
        if actual_b < bs:
            pad_seq = torch.zeros((bs - actual_b, val_seq.size(1)), dtype=val_seq.dtype, device=val_seq.device)
            val_seq_in = torch.cat([val_seq, pad_seq], dim=0)
        else:
            val_seq_in = val_seq

        vx = val_seq_in[:, :-1]
        vy_full = val_seq_in[:, 1:]

        with autocast_ctx_fn():
            t_logits_full, f_logits_full = model(vx, mode=cfg.loss_mode)
            t_logits = t_logits_full[:actual_b]
            f_logits = f_logits_full[:actual_b] if f_logits_full is not None else None
            vy = vy_full[:actual_b]
            b_loss = compute_loss(t_logits, f_logits, vy, cfg)

        if not torch.isnan(b_loss):
            stage_loss_sum += b_loss.item() * actual_b
            stage_cnt += actual_b

        # 最后一步预测明日 <target_label> (0..K-1)
        last_logits = t_logits[:, -1, :].float()
        last_target = vy[:, -1] - VocabSpec.TARGET_OFFSET

        last_loss_sum += F.cross_entropy(last_logits, last_target, reduction='sum').item()
        total_samples += actual_b

        probs = F.softmax(last_logits, dim=-1)
        preds = probs.argmax(dim=-1)
        correct_top1 += (preds == last_target).sum().item()

        # 针对关注类别 pos_cls 的置信度分层胜率统计
        prob_pos = probs[:, pos_cls]
        true_pos = (last_target == pos_cls)
        pos_actual += true_pos.sum().item()

        p50 = (prob_pos >= 0.50)
        tp_50 += (p50 & true_pos).sum().item()
        fp_50 += (p50 & ~true_pos).sum().item()

        p65 = (prob_pos >= 0.65)
        tp_65 += (p65 & true_pos).sum().item()
        fp_65 += (p65 & ~true_pos).sum().item()

        p75 = (prob_pos >= 0.75)
        tp_75 += (p75 & true_pos).sum().item()
        fp_75 += (p75 & ~true_pos).sum().item()

    model.train()

    avg_stage_loss = stage_loss_sum / max(1, stage_cnt)
    avg_last_loss = last_loss_sum / max(1, total_samples)
    top1_acc = correct_top1 / max(1, total_samples)
    base_rate = pos_actual / max(1, total_samples)

    prec_50 = tp_50 / max(1, tp_50 + fp_50)
    rec_50 = tp_50 / max(1, pos_actual)
    prec_65 = tp_65 / max(1, tp_65 + fp_65)
    prec_75 = tp_75 / max(1, tp_75 + fp_75)

    return (
        avg_stage_loss, avg_last_loss, top1_acc, base_rate,
        prec_50, rec_50, prec_65, prec_75,
        tp_65 + fp_65, tp_75 + fp_75
    )


# ==============================================================================
# 5. 优化器构建与单阶段训练主循环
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


def run_training(cfg: TrainConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    train_path = os.path.join(cfg.base_dir, cfg.train_parquet)
    val_path = os.path.join(cfg.base_dir, cfg.val_parquet)
    save_path = os.path.join(cfg.base_dir, cfg.save_ckpt_path)
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    print("\n" + "=" * 80)
    print(f">> 启动单阶段训练 [{cfg.run_name}] | Device: {cfg.device}")
    print("=" * 80)

    train_dataset = SequenceDataset(train_path)
    train_data_gpu = train_dataset.sequences.to(cfg.device)
    seq_len = train_dataset.seq_len
    n_days = (seq_len - 2) // VocabSpec.DAY_LEN
    assert seq_len <= cfg.max_seq_len, f"序列长度 {seq_len} 超过 max_seq_len={cfg.max_seq_len}!"

    print(
        f"   >> 训练集加载完毕: {len(train_dataset)} 条样本 | seq_len={seq_len} (~{n_days}天) | "
        f"显存占用: {train_data_gpu.element_size() * train_data_gpu.nelement() / 1e6:.2f} MB"
    )

    model = MiniQuantGPT(cfg).to(cfg.device)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"   >> [模型规格] 总参数量: {total_params / 1e6:.3f}M ({total_params:,}) | "
        f"L={cfg.n_layer}, H={cfg.n_head}, D={cfg.n_embd} | "
        f"RoPE={cfg.rope_mode} | SlotEmb={cfg.use_slot_emb} | Loss={cfg.loss_mode} | Classes={VocabSpec.NUM_CLASSES}"
    )

    optimizer = build_optimizer(model, cfg)

    if 'cuda' in cfg.device:
        try:
            model = torch.compile(model)
            print("   >> [torch.compile] 算子融合编译加速已开启")
        except Exception as e:
            print(f"   >> [torch.compile] 跳过: {e}")

    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    enable_amp = ('cuda' in cfg.device)
    scaler = torch.amp.GradScaler('cuda') if (enable_amp and amp_dtype == torch.float16) else None

    def get_autocast_ctx():
        return torch.amp.autocast(
            device_type=('cuda' if 'cuda' in cfg.device else 'cpu'),
            dtype=amp_dtype,
            enabled=enable_amp
        )

    val_data_gpu = None
    if cfg.use_val and os.path.exists(val_path):
        val_dataset = SequenceDataset(val_path)
        val_data_gpu = val_dataset.sequences.to(cfg.device)
        print(f"   >> 验证集加载完毕: {len(val_dataset)} 条样本 (关注类别 class={cfg.pos_class_idx})")
    else:
        print(f"   >> [实盘全量裸跑模式] use_val={cfg.use_val}，将跑至设定步数并保存平滑训练 Loss 最低权重。")

    eff_batch_size = min(cfg.batch_size, len(train_data_gpu))
    train_steps_per_epoch = max(1, len(train_data_gpu) // eff_batch_size)
    total_steps = min(cfg.max_train_steps, cfg.epochs * train_steps_per_epoch)
    run_limit_steps = min(total_steps, cfg.stop_at_step) if cfg.stop_at_step > 0 else total_steps
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_metric = float('inf')
    patience_counter = 0
    global_step = 0
    interval_loss_sum = torch.tensor(0.0, device=cfg.device)
    interval_step_count = 0

    def _save_checkpoint(metric_name: str, metric_val: float, metrics_dict: dict):
        raw_model = getattr(model, '_orig_mod', model)
        payload = {
            'run_name': cfg.run_name,
            'seq_len': seq_len,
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

    model.train()
    num_samples = len(train_data_gpu)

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

            with get_autocast_ctx():
                t_logits, f_logits = model(x, mode=cfg.loss_mode)
                loss = compute_loss(t_logits, f_logits, y, cfg)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            interval_loss_sum += loss.detach()
            interval_step_count += 1

            if global_step % 10 == 0 or global_step == run_limit_steps:
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'LR': f'{scheduler.get_last_lr()[0]:.2e}'
                })

            if global_step % cfg.eval_interval_steps == 0 or global_step == run_limit_steps:
                smoothed_train_loss = (interval_loss_sum / max(1, interval_step_count)).item()
                interval_loss_sum.zero_()
                interval_step_count = 0

                if val_data_gpu is not None:
                    (val_stage_loss, val_last_loss, top1_acc, base_rate,
                     p50, r50, p65, p75, cnt65, cnt75) = evaluate_objective(
                        model, val_data_gpu, cfg, get_autocast_ctx
                    )
                    print(
                        f"\n[Step {global_step:05d}] Train({cfg.loss_mode}): {smoothed_train_loss:.4f} | "
                        f"Val({cfg.loss_mode}): {val_stage_loss:.4f} | Val Last-Target Loss: {val_last_loss:.4f} | Acc: {top1_acc:.4f}\n"
                        f"   └─ [Class {cfg.pos_class_idx} (基准率:{base_rate:.4f})] "
                        f"P@0.50: {p50:.4f} (R:{r50:.4f}) | "
                        f"P@0.65: {p65:.4f} (数:{cnt65}) | "
                        f"P@0.75: {p75:.4f} (数:{cnt75})"
                    )

                    metric_val = val_last_loss if cfg.anchor_on_last_target else val_stage_loss
                    metric_name = 'val_last_target_loss' if cfg.anchor_on_last_target else 'val_stage_loss'

                    if metric_val < best_metric:
                        best_metric = metric_val
                        patience_counter = 0
                        _save_checkpoint(metric_name, metric_val, {
                            'step': global_step,
                            'train_loss': smoothed_train_loss,
                            'val_stage_loss': val_stage_loss,
                            'val_last_target_loss': val_last_loss,
                            'top1_acc': top1_acc,
                            'base_rate': base_rate,
                            'P@0.50': p50, 'R@0.50': r50,
                            'P@0.65': p65, 'cnt@0.65': cnt65,
                            'P@0.75': p75, 'cnt@0.75': cnt75,
                        })
                        print(f"   ★ 最佳模型已保存 -> {save_path} ({metric_name}: {metric_val:.4f})")
                    else:
                        patience_counter += 1
                        if patience_counter >= cfg.patience:
                            print(f"\n>> Early Stopping 触发! 连续 {cfg.patience} 次验证未提升。")
                            break
                else:
                    print(f"\n[Step {global_step:05d} 实盘裸跑] 平滑 Train Loss: {smoothed_train_loss:.4f}")
                    if smoothed_train_loss < best_metric:
                        best_metric = smoothed_train_loss
                        _save_checkpoint('smoothed_train_loss', smoothed_train_loss, {
                            'step': global_step,
                            'smoothed_train_loss': smoothed_train_loss,
                        })
                        print(f"   ★ 平滑 Train Loss 创新低，模型已保存 -> {save_path}")

            if global_step >= run_limit_steps:
                break

        if (val_data_gpu is not None and patience_counter >= cfg.patience) or global_step >= run_limit_steps:
            break

    print(f"\n>> [{cfg.run_name}] 训练结束，权重保存在: {save_path}")
    return model


# ==============================================================================
# 6. 仿真数据生成器 (16天 x 18 + 2 = 290列，用于快速验证流水线)
# ==============================================================================
def generate_mock_dataset_if_needed(cfg: TrainConfig, num_days: int = 16):
    train_path = os.path.join(cfg.base_dir, cfg.train_parquet)
    val_path = os.path.join(cfg.base_dir, cfg.val_parquet)
    if os.path.exists(train_path) or not cfg.auto_generate_mock:
        return

    os.makedirs(cfg.base_dir, exist_ok=True)
    print(f"\n>> 未检测到 {train_path}，正在生成 {num_days} 天仿真数据集用于流水线冒烟测试...")
    rng = np.random.default_rng(2026)
    seq_len = num_days * VocabSpec.DAY_LEN + 2

    for fpath, n_samples in [(train_path, 4096), (val_path, 1024)]:
        # 生成特征 f0..f15，原始分箱 0..255
        feats = rng.integers(0, VocabSpec.FEAT_VOCAB_SIZE, size=(n_samples, num_days, VocabSpec.NUM_FEATS), dtype=np.int16)

        # 注入可学习的跨日规律: 当日 target 由前一日 f0、f1 及近两日动量共同决定
        labels = np.zeros((n_samples, num_days + 1), dtype=np.int16)
        labels[:, 0] = rng.integers(0, VocabSpec.NUM_CLASSES, size=n_samples)
        for d in range(num_days):
            score = (
                0.5 * (feats[:, d, 0] / 255.0)
                + 0.3 * (feats[:, d, 1] / 255.0)
                - 0.2 * (feats[:, d, 2] / 255.0)
                + rng.normal(0.0, 0.15, size=n_samples)
            )
            if VocabSpec.NUM_CLASSES == 2:
                labels[:, d + 1] = (score > 0.30).astype(np.int16)
            else:
                bins = np.linspace(0.0, 0.6, VocabSpec.NUM_CLASSES + 1)[1:-1]
                labels[:, d + 1] = np.digitize(score, bins).astype(np.int16)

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
            'id1': np.full(n_samples, 20261225, dtype=np.int32),
            'id2': np.zeros(n_samples, dtype=np.int32),
        }
        seq_dict = {f"t{k}": seq[:, k] for k in range(seq_len)}
        pd.DataFrame({**meta, **seq_dict}).to_parquet(fpath, engine='pyarrow', index=False)

    print(f"   >> 仿真数据已生成: {train_path} & {val_path} (seq_len={seq_len})")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cfg.save_ckpt_path = f"../pth/pth_{sys.argv[1]}"
        print(f">> 命令行指定权重保存路径: {cfg.save_ckpt_path}")

    generate_mock_dataset_if_needed(cfg, num_days=16)
    run_training(cfg)
