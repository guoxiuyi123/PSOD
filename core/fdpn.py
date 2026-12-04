"""聚焦扩散特征金字塔网络（Focusing Diffusion Pyramid Network, FDPN）。

严格对应论文第 III-D 节及公式 (5)-(11)：
1. 通过 1x1 卷积投影及可选的单层 Transformer 编码器获得统一通道的多尺度特征 {P3, P4, P5}；
2. 引导式聚焦融合模块（GFFM）将多尺度特征对齐至聚焦中心（默认 P4）并拼接为 Z，
   经由动态多核空间分支（Z_s）、Haar 频域增强分支（Z_f）和跨尺度差异/一致性引导分支（Z_g）
   协同增强后，通过自适应权重融合成聚焦表示；
3. 经由“聚焦 -> 双向扩散 -> 再聚焦 -> 双向扩散”两阶段流程输出多尺度特征 {Y3, Y4, Y5}。
"""

from __future__ import annotations

import copy
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_activation(act: str, inplace: bool = True) -> nn.Module:
    """按名称返回对应的 PyTorch 激活函数模块。"""
    if act is None:
        return nn.Identity()
    act_name = act.lower()
    if act_name == "silu":
        return nn.SiLU(inplace=inplace)
    if act_name == "relu":
        return nn.ReLU(inplace=inplace)
    if act_name == "gelu":
        return nn.GELU()
    if act_name == "leaky_relu":
        return nn.LeakyReLU(0.1, inplace=inplace)
    raise ValueError(f"不支持的激活函数类型: {act}")


class TransformerEncoderLayer(nn.Module):
    """标准多头自注意力编码层（支持 2D 位置编码注入，独立于外部框架）。"""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
    ) -> None:
        super().__init__()
        self.normalize_before = normalize_before
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _get_activation(activation)

    @staticmethod
    def with_pos_embed(tensor: torch.Tensor, pos_embed: torch.Tensor | None) -> torch.Tensor:
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        pos_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = src
        if self.normalize_before:
            src = self.norm1(src)
        q = k = self.with_pos_embed(src, pos_embed)
        src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)
        src = residual + self.dropout1(src)
        if not self.normalize_before:
            src = self.norm1(src)

        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src = self.norm2(src)
        return src


class TransformerEncoder(nn.Module):
    """堆叠式 Transformer 编码器容器。"""

    def __init__(
        self,
        encoder_layer: nn.Module,
        num_layers: int,
        norm: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        pos_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=src_mask, pos_embed=pos_embed)
        if self.norm is not None:
            output = self.norm(output)
        return output


def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """标准 Conv2d + BatchNorm2d + SiLU 基础卷积块。"""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DSConv(nn.Module):
    """深度可分离卷积（3x3 深度卷积 + 1x1 逐点卷积），全 TensorRT 原生算子。"""

    def __init__(self, c1, c2, k=3, s=1):
        super().__init__()
        self.dw = Conv(c1, c1, k=k, s=s, g=c1)
        self.pw = Conv(c1, c2, k=1, s=1)

    def forward(self, x):
        return self.pw(self.dw(x))


class Bottleneck(nn.Module):
    """标准残差瓶颈模块。"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    """YOLOv8 C2f 跨阶段局部特征聚合模块。"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class ADown(nn.Module):
    """YOLOv9 ADown 轻量双路径下采样模块（平均池化卷积 + 最大池化卷积）。"""

    def __init__(self, c1, c2):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)

    def forward(self, x):
        x = F.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = F.max_pool2d(x2, 3, 2, 1)
        x2 = self.cv2(x2)
        return torch.cat((x1, x2), 1)


class _MultiKernelSpatialFocus(nn.Module):
    """动态多核深度可分离空间聚焦分支（生成 Z_s）。"""

    def __init__(self, channels, kernel_sizes=(3, 5, 7, 9), dynamic=True):
        super().__init__()
        self.dynamic = dynamic
        self.dw_conv = nn.ModuleList(
            nn.Conv2d(channels, channels, kernel_size=k, padding=autopad(k), groups=channels)
            for k in kernel_sizes
        )
        self.pw_conv = Conv(channels, channels, 1)

        if dynamic:
            hidden = max(channels // 4, len(kernel_sizes) + 1)
            self.kernel_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, len(kernel_sizes) + 1, kernel_size=1, bias=True),
            )

    def forward(self, x):
        branches = [x] + [layer(x) for layer in self.dw_conv]
        if self.dynamic:
            branch_weights = torch.softmax(self.kernel_gate(x), dim=1).unsqueeze(2)
            stacked = torch.stack(branches, dim=1)
            feature = torch.sum(branch_weights * stacked, dim=1)
        else:
            feature = torch.sum(torch.stack(branches, dim=0), dim=0)
        return self.pw_conv(feature)


class _HaarFrequencyDecomposition(nn.Module):
    """正交 2D Haar 小波频域分解，分离低频结构与高频边缘细节。"""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels

        weights = torch.ones(4, 1, 2, 2)
        weights[1, 0, 0, 1] = -1
        weights[1, 0, 1, 1] = -1
        weights[2, 0, 1, 0] = -1
        weights[2, 0, 1, 1] = -1
        weights[3, 0, 1, 0] = -1
        weights[3, 0, 0, 1] = -1
        self.register_buffer("weights", torch.cat([weights] * channels, dim=0), persistent=False)

    def forward(self, x):
        pad_h = x.shape[-2] % 2
        pad_w = x.shape[-1] % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        out = F.conv2d(x, self.weights, bias=None, stride=2, groups=self.channels) / 4.0
        batch_size, _, height, width = out.shape
        out = out.view(batch_size, self.channels, 4, height, width)
        low = out[:, :, 0]
        high = out[:, :, 1:].abs().sum(dim=2)
        return low, high


class _FrequencyEnhancementBranch(nn.Module):
    """Haar 频域增强分支（生成 Z_f）：分别强化低频语义结构与高频边界响应。"""

    def __init__(self, channels):
        super().__init__()
        self.haar = _HaarFrequencyDecomposition(channels)
        self.low_proj = Conv(channels, channels, k=3, g=channels)
        self.high_proj = Conv(channels, channels, k=3, g=channels)
        self.freq_proj = DSConv(channels * 2, channels, k=3)

    def forward(self, z):
        low, high = self.haar(z)
        freq = self.freq_proj(torch.cat([self.low_proj(low), self.high_proj(high)], dim=1))
        return F.interpolate(freq, size=z.shape[-2:], mode="bilinear", align_corners=False)


class _ScaleGuidanceBranch(nn.Module):
    """跨尺度差异与一致性引导分支（生成 Z_g），抑制伪框引起的尺度错配响应。"""

    def __init__(self, hidc):
        super().__init__()
        channels = hidc * 3
        self.discrepancy_proj = DSConv(channels, channels, k=3)
        self.consistency_proj = DSConv(channels, channels, k=3)
        self.guidance_fuse = nn.Sequential(
            Conv(channels * 2, channels, 1),
            Conv(channels, channels, 3, g=channels),
        )

    def forward(self, a3, a4, a5):
        # 显式计算跨尺度绝对差异（边缘/局部结构变化）与乘积一致性（跨尺度共同响应）
        discrepancy = self.discrepancy_proj(
            torch.cat(
                [torch.abs(a3 - a4), torch.abs(a4 - a5), torch.abs(a3 - a5)],
                dim=1,
            )
        )
        consistency = self.consistency_proj(
            torch.cat(
                [a3 * a4, a4 * a5, a3 * a5],
                dim=1,
            )
        )
        return self.guidance_fuse(torch.cat([discrepancy, consistency], dim=1))


class GFFM(nn.Module):
    """引导式聚焦融合模块（Guided Focusing Fusion Module）。

    输入顺序固定为 [x_p3, x_p4, x_p5]（高分辨率 stride 8 -> 低分辨率 stride 32）：
    1. 将三尺度特征对齐至 focus_level 分辨率并拼接得到 Z（式 (10)）；
    2. 并行计算动态空间分支 Z_s、频域增强分支 Z_f 与跨尺度引导分支 Z_g；
    3. 通过全局上下文自适应预测分支权重，执行 Z + sum(lambda_b * Z_b) 融合并投影输出（式 (11)）。
    """

    def __init__(
        self,
        inc,
        out_channels=None,
        kernel_sizes=(3, 5, 7, 9),
        e=0.375,
        focus_level="P4",
        use_spatial=True,
        use_freq=True,
        use_guidance=True,
    ) -> None:
        super().__init__()
        if len(inc) != 3:
            raise ValueError(f"GFFM 需要 3 个输入尺度通道数，收到: {inc}")
        if focus_level not in {"P3", "P4", "P5"}:
            raise ValueError(f"不支持的 focus_level: {focus_level}")

        self.focus_level = focus_level
        self.use_spatial = bool(use_spatial)
        self.use_freq = bool(use_freq)
        self.use_guidance = bool(use_guidance)

        hidc = max(int(inc[1] * e), 16)
        channels = hidc * 3
        out_c = inc[1] if out_channels is None else int(out_channels)

        # 三尺度特征向 focus_level 对齐投影
        if focus_level == "P4":
            self.align_p3 = ADown(inc[0], hidc)
            self.align_p4 = Conv(inc[1], hidc, 1)
            self.align_p5 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), Conv(inc[2], hidc, 1))
        elif focus_level == "P3":
            self.align_p3 = Conv(inc[0], hidc, 1)
            self.align_p4 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), Conv(inc[1], hidc, 1))
            self.align_p5 = nn.Sequential(nn.Upsample(scale_factor=4, mode="nearest"), Conv(inc[2], hidc, 1))
        else:  # P5
            self.align_p3 = nn.Sequential(ADown(inc[0], hidc), ADown(hidc, hidc))
            self.align_p4 = ADown(inc[1], hidc)
            self.align_p5 = Conv(inc[2], hidc, 1)

        self.spatial_branch = (
            _MultiKernelSpatialFocus(channels, kernel_sizes=kernel_sizes, dynamic=True)
            if self.use_spatial
            else None
        )
        self.freq_branch = _FrequencyEnhancementBranch(channels) if self.use_freq else None
        self.guidance_branch = _ScaleGuidanceBranch(hidc) if self.use_guidance else None

        num_active = int(self.use_spatial) + int(self.use_freq) + int(self.use_guidance)
        self.num_active = num_active
        if num_active > 0:
            gate_hidden = max(channels // 4, 8)
            self.branch_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels * num_active, gate_hidden, kernel_size=1, bias=False),
                nn.SiLU(inplace=True),
                nn.Conv2d(gate_hidden, num_active, kernel_size=1, bias=True),
            )
        else:
            self.branch_gate = None

        self.out_proj = Conv(channels, out_c, 1)

    def forward(self, feats):
        x_p3, x_p4, x_p5 = feats
        a3 = self.align_p3(x_p3)
        a4 = self.align_p4(x_p4)
        a5 = self.align_p5(x_p5)

        z = torch.cat([a3, a4, a5], dim=1)

        active_outputs = []
        if self.spatial_branch is not None:
            active_outputs.append(self.spatial_branch(z))
        if self.freq_branch is not None:
            active_outputs.append(self.freq_branch(z))
        if self.guidance_branch is not None:
            active_outputs.append(self.guidance_branch(a3, a4, a5))

        if active_outputs:
            if len(active_outputs) == 1:
                fused = z + active_outputs[0]
            else:
                gate_logits = self.branch_gate(torch.cat(active_outputs, dim=1))
                gate_weights = torch.softmax(gate_logits, dim=1)
                fused = z
                for idx, branch_feat in enumerate(active_outputs):
                    w_b = gate_weights[:, idx : idx + 1, :, :]
                    fused = fused + w_b * branch_feat
        else:
            fused = z

        return self.out_proj(fused)


class FDPN(nn.Module):
    """Focusing Diffusion Pyramid Network（聚焦扩散特征金字塔网络）。

    Args:
        in_channels: 骨干输出特征通道列表 [C3, C4, C5]。
        feat_strides: 输入特征步幅列表 [8, 16, 32]。
        hidden_dim: 统一内部通道维度。
        nhead: Transformer 编码器注意力头数。
        dim_feedforward: Transformer 前馈层维度。
        dropout: Transformer dropout 比例。
        enc_act: Transformer 激活函数。
        use_encoder_idx: 应用 Transformer 编码器的尺度索引。
        num_encoder_layers: Transformer 编码器层数。
        pe_temperature: 2D 正弦位置编码温度系数。
        fdpn_ks: GFFM 空间分支多核深度卷积核尺寸列表。
        depth_mult: C2f 深度倍率系数。
        out_strides: 输出特征步幅列表（默认 [8, 16, 32] 输出三层）。
        eval_spatial_size: 评估输入空间尺寸 [H, W]。
        use_spatial: 是否启用 GFFM 动态空间分支。
        use_freq: 是否启用 GFFM Haar 频域分支。
        use_guidance: 是否启用 GFFM 跨尺度差异/一致性引导分支。
        focus_level: 聚焦中心层级（'P3' / 'P4' / 'P5'，默认 'P4'）。
        num_stages: 聚焦-扩散迭代阶段数（1 或 2，默认 2）。
    """

    __share__ = ["eval_spatial_size"]

    def __init__(
        self,
        in_channels=[512, 1024, 2048],
        feat_strides=[8, 16, 32],
        hidden_dim=256,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.0,
        enc_act="gelu",
        use_encoder_idx=[2],
        num_encoder_layers=1,
        pe_temperature=10000,
        fdpn_ks=[3, 5, 7, 9],
        depth_mult=1.0,
        out_strides=[8, 16, 32],
        eval_spatial_size=None,
        use_spatial=True,
        use_freq=True,
        use_guidance=True,
        focus_level="P4",
        num_stages=2,
        gffm_e=0.375,
    ):
        super().__init__()

        assert len(in_channels) == 3, f"FDPN 需要 3 个输入尺度，收到: {in_channels}"
        assert len(feat_strides) == 3, f"feat_strides 长度必须为 3，收到: {feat_strides}"
        if focus_level not in {"P3", "P4", "P5"}:
            raise ValueError(f"focus_level 仅支持 'P3'/'P4'/'P5'，收到: {focus_level}")
        if num_stages not in {1, 2}:
            raise ValueError(f"num_stages 仅支持 1 或 2，收到: {num_stages}")

        for s in out_strides:
            if s not in feat_strides:
                raise ValueError(f"out_strides={out_strides} 中存在无效步幅 {s}（不在 {feat_strides} 内）")

        self.in_channels = list(in_channels)
        self.feat_strides = list(feat_strides)
        self.hidden_dim = int(hidden_dim)
        self.use_encoder_idx = list(use_encoder_idx)
        self.num_encoder_layers = int(num_encoder_layers)
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_strides = list(out_strides)
        self.out_channels = [self.hidden_dim for _ in self.out_strides]
        self.focus_level = focus_level
        self.num_stages = int(num_stages)

        # 式 (5): 1x1 输入通道投影
        self.input_proj = nn.ModuleList(
            [
                nn.Sequential(
                    OrderedDict(
                        [
                            ("conv", nn.Conv2d(in_ch, self.hidden_dim, kernel_size=1, bias=False)),
                            ("norm", nn.BatchNorm2d(self.hidden_dim)),
                        ]
                    )
                )
                for in_ch in self.in_channels
            ]
        )

        # 高层语义自注意力编码器（AIFI）
        encoder_layer = TransformerEncoderLayer(
            self.hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act,
        )
        self.encoder = nn.ModuleList(
            [
                TransformerEncoder(copy.deepcopy(encoder_layer), self.num_encoder_layers)
                for _ in range(len(self.use_encoder_idx))
            ]
        )

        c2f_n = max(1, round(3 * float(depth_mult)))
        gffm_kwargs = dict(
            inc=[self.hidden_dim, self.hidden_dim, self.hidden_dim],
            out_channels=self.hidden_dim,
            kernel_sizes=tuple(fdpn_ks),
            e=float(gffm_e),
            focus_level=self.focus_level,
            use_spatial=use_spatial,
            use_freq=use_freq,
            use_guidance=use_guidance,
        )

        # 第一阶段：GFFM_1 + 双向扩散（式 (6)-(7)）
        self.gffm_1 = GFFM(**gffm_kwargs)
        self._build_diffusion_stage("stage1", c2f_n)

        # 第二阶段：GFFM_2 + 双向扩散（式 (8)-(9)，严格 2 张量拼接）
        if self.num_stages == 2:
            self.gffm_2 = GFFM(**gffm_kwargs)
            self._build_diffusion_stage("stage2", c2f_n)
        else:
            self.gffm_2 = None

        self._reset_parameters()

    def _build_diffusion_stage(self, prefix: str, c2f_n: int) -> None:
        """按聚焦中心构建对应尺度的双向扩散路径（全部采用 C2f(Concat(diffused, orig))）。"""
        d = self.hidden_dim
        if self.focus_level == "P4":
            setattr(self, f"{prefix}_to_p3", nn.Upsample(scale_factor=2, mode="nearest"))
            setattr(self, f"{prefix}_p3_block", C2f(d * 2, d, c2f_n, shortcut=True))
            setattr(self, f"{prefix}_to_p5", Conv(d, d, k=3, s=2))
            setattr(self, f"{prefix}_p5_block", C2f(d * 2, d, c2f_n, shortcut=True))
        elif self.focus_level == "P3":
            setattr(self, f"{prefix}_to_p4", Conv(d, d, k=3, s=2))
            setattr(self, f"{prefix}_p4_block", C2f(d * 2, d, c2f_n, shortcut=True))
            setattr(self, f"{prefix}_to_p5", nn.Sequential(Conv(d, d, k=3, s=2), Conv(d, d, k=3, s=2)))
            setattr(self, f"{prefix}_p5_block", C2f(d * 2, d, c2f_n, shortcut=True))
        else:  # P5
            setattr(self, f"{prefix}_to_p4", nn.Upsample(scale_factor=2, mode="nearest"))
            setattr(self, f"{prefix}_p4_block", C2f(d * 2, d, c2f_n, shortcut=True))
            setattr(self, f"{prefix}_to_p3", nn.Upsample(scale_factor=4, mode="nearest"))
            setattr(self, f"{prefix}_p3_block", C2f(d * 2, d, c2f_n, shortcut=True))

    def _diffuse(self, prefix: str, focused: torch.Tensor, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor):
        if self.focus_level == "P4":
            out_p3 = getattr(self, f"{prefix}_p3_block")(torch.cat([getattr(self, f"{prefix}_to_p3")(focused), p3], dim=1))
            out_p4 = focused
            out_p5 = getattr(self, f"{prefix}_p5_block")(torch.cat([getattr(self, f"{prefix}_to_p5")(focused), p5], dim=1))
        elif self.focus_level == "P3":
            out_p3 = focused
            out_p4 = getattr(self, f"{prefix}_p4_block")(torch.cat([getattr(self, f"{prefix}_to_p4")(focused), p4], dim=1))
            out_p5 = getattr(self, f"{prefix}_p5_block")(torch.cat([getattr(self, f"{prefix}_to_p5")(focused), p5], dim=1))
        else:  # P5
            out_p3 = getattr(self, f"{prefix}_p3_block")(torch.cat([getattr(self, f"{prefix}_to_p3")(focused), p3], dim=1))
            out_p4 = getattr(self, f"{prefix}_p4_block")(torch.cat([getattr(self, f"{prefix}_to_p4")(focused), p4], dim=1))
            out_p5 = focused
        return out_p3, out_p4, out_p5

    def _reset_parameters(self):
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride,
                    self.eval_spatial_size[0] // stride,
                    self.hidden_dim,
                    self.pe_temperature,
                )
                setattr(self, f"pos_embed{idx}", pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.0):
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
        assert embed_dim % 4 == 0
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1.0 / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        assert len(feats) == len(self.in_channels)

        # 式 (5): 输入通道投影
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # 高层特征位置编码与 Transformer 增强
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature
                    ).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f"pos_embed{enc_ind}", None).to(src_flatten.device)

                memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        p3, p4, p5 = proj_feats

        # 第一阶段：式 (6)-(7)
        focused_1 = self.gffm_1([p3, p4, p5])
        p3_1, p4_1, p5_1 = self._diffuse("stage1", focused_1, p3, p4, p5)

        if self.num_stages == 1:
            outputs = [p3_1, p4_1, p5_1]
        else:
            # 第二阶段：式 (8)-(9)
            focused_2 = self.gffm_2([p3_1, p4_1, p5_1])
            y3, y4, y5 = self._diffuse("stage2", focused_2, p3_1, p4_1, p5_1)
            outputs = [y3, y4, y5]

        # 按配置指定的 out_strides 返回对应特征层
        stride_to_idx = {s: idx for idx, s in enumerate(self.feat_strides)}
        return [outputs[stride_to_idx[s]] for s in self.out_strides]


if __name__ == "__main__":
    x3 = torch.randn(2, 256, 80, 80)
    x4 = torch.randn(2, 512, 40, 40)
    x5 = torch.randn(2, 1024, 20, 20)
    fdpn = FDPN(
        in_channels=[256, 512, 1024],
        feat_strides=[8, 16, 32],
        hidden_dim=128,
        dim_feedforward=512,
        depth_mult=0.5,
        out_strides=[8, 16, 32],
        eval_spatial_size=[640, 640],
    )
    outs = fdpn([x3, x4, x5])
    print("Params:", sum(p.numel() for p in fdpn.parameters()))
    print("Outputs:", [tuple(o.shape) for o in outs])
