# nanoLLM 项目 — SOTA 技术全面调研报告

> 生成日期：2026-06-07
> 
> 调研范围：2023-2026 年小规模语言模型相关 SOTA 论文、开源项目、训练/推理框架
> 
> 项目约束：单 GPU（一周训练）、单 GPU/CPU 推理（低延迟）

---

## 目录

1. [高效 Transformer 变体架构](#1-高效-transformer-变体架构)
2. [小模型专用架构](#2-小模型专用架构)
3. [面向效率的新型架构](#3-面向效率的新型架构)
4. [缩放法则与数据策略](#4-缩放法则与数据策略)
5. [训练优化技术](#5-训练优化技术)
6. [量化技术](#6-量化技术)
7. [推理框架与引擎](#7-推理框架与引擎)
8. [推理加速技术](#8-推理加速技术)
9. [开源训练项目](#9-开源训练项目)
10. [训练工具与库](#10-训练工具与库)
11. [数据集](#11-数据集)
12. [综合技术栈推荐](#12-综合技术栈推荐)
13. [参考文献汇总](#13-参考文献汇总)

---

## 1. 高效 Transformer 变体架构

### 1.1 Mamba / Mamba-2 系列

#### Mamba（2023）

| 属性 | 描述 |
|------|------|
| **论文** | Gu & Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", 2023 |
| **核心思想** | 引入**选择性状态空间模型 (Selective SSM)**，使核心参数变为输入依赖以实现内容感知处理，完全移除 Attention 和 MLP 块 |
| **时间复杂度** | 推理 O(n)，训练 O(n log n) — 对比 Transformer 的 O(n²) |
| **关键效果** | 吞吐量较 Transformer 提升 **5 倍**，长序列推理线性缩放 |
| **原理详解** | SSM 将序列建模为隐藏状态随输入演化的连续系统：$h_t = \bar{A}h_{t-1} + \bar{B}x_t$，选择性机制使 $\bar{A},\bar{B}$ 变为输入 $x_t$ 的函数，实现内容感知。Mamba 的核心创新是将 SSM 参数化为输入依赖的选择性算法，通过并行扫描实现高效训练 |

**核心对比：SSM vs Attention**

| 维度 | Mamba (SSM) | Transformer (Attention) |
|------|:-----------:|:----------------------:|
| 推理复杂度 | O(1) 每 token | O(n) 每 token |
| 训练复杂度 | O(n log n) | O(n²) |
| KV-cache | 不需要（固定大小状态） | 需要，随序列线性增长 |
| 长序列性能 | 线性，无退化 | 二次退化 |
| 上下文学习 | 略差 | 优秀 |
| 硬件利用率 | 中等 | 高度优化 |

#### Mamba-2（2024）

| 属性 | 描述 |
|------|------|
| **论文** | Dao & Gu, "Mamba-2: Transformers are SSMs, SSMs are Transformers", 2024 |
| **核心贡献** | **SSD (State Space Dual)** 层，将结构化 SSM 与 Attention 统一为同一数学框架 |
| **改进** | 采用递归形式（选择性 SSM + SISO 结构），轻微降低表达能力但显著提升现代硬件上的训练效率 |
| **关键发现** | SSM 可重新表述为带结构化掩码的线性注意力（State Space Duality），建立了两个领域的桥梁 |

#### Jamba（AI21 Labs, 2024）

| 属性 | 描述 |
|------|------|
| **论文** | AI21 Labs, "Jamba: A Hybrid Transformer-Mamba Language Model", arXiv 2024 |
| **架构** | 以 **1:7 比例交错排列 Attention 与 Mamba 层**，每两个块后添加 MoE 层 |
| **参数量** | 52B 总量 / 12B 激活 (Jamba 1.5: 398B/94B) |
| **上下文** | 256K tokens |
| **KV cache** | 仅 4GB（vs. Mixtral 的 32GB） |

#### 混合架构在小型化中的意义

NVIDIA 2024 年 8B 参数对照研究发现：

| 架构配置 | 平均基准分 | 生成速度 |
|:---------|:---------:|:--------:|
| 纯 Transformer (8B) | 基线 | 1x |
| 纯 Mamba-2 (8B) | -1.2% | 5x |
| **43% Mamba-2 + 7% Attention + 50% MLP** | **+2.65%** | **8x** |

**核心结论**：混合架构（非纯 SSM 也非纯 Attention）是实际最优解，在 12 项标准基准上平均超越纯 Transformer +2.65 分，同时速度提升高达 8 倍。

#### 2024-2025 混合架构重要模型

| 模型 | 核心特性 | 参数量 | 上下文 |
|------|---------|:------:|:------:|
| **Zamba2-small** (Zyphra) | Mamba2 骨干 + 2 个共享 Attention 块 | **2.7B** | — |
| **Nemotron-H** (NVIDIA) | 92% Mamba2 块, 仅 8% Attention | 8B/47B/56B | — |
| **Phi-4-mini-flash-reasoning** (微软) | Mamba + Sliding Window Attention + GMUs | **3.8B** | 64K |
| **Bamba** (IBM) | Mamba2 + Transformer 混合, 2x 吞吐量 | 9B | 32K |

#### 小结

> Mamba/Mamba-2 代表了从二次复杂度 Attention 向线性复杂度 SSM 的重要转变。对于小模型训练：
> - **混合架构是实际最优解**：1:7 到 1:8 的 Attention:SSM 比例足以在保持竞争力的同时大幅提升效率
> - **训练效率**：Mamba-2 核心计算高效，1B 级混合模型 A100 80GB 约 3-5 天可行
> - **推理优势**：无 KV-cache，长序列推理恒定时间，CPU/GPU 均友好
> - **生态成熟度**：生态尚在建设中，但 HuggingFace 已支持 Mamba 模型

---

### 1.2 GQA 与 MLA（注意力机制优化）

#### GQA（Grouped Query Attention）

| 属性 | 描述 |
|------|------|
| **核心思想** | 在 MHA（每查询头有独立 K/V）和 MQA（所有查询头共享 K/V）之间折衷：将查询头分为 g 个组，每组共享一组 K/V |
| **KV cache 节省** | $1/g$（g 越小节省越大） |
| **质量影响** | 通常 0.1-0.5% 内 |
| **代表模型** | Llama 3 (8 KV heads), Qwen2.5 (2-4 KV heads), Mistral, Gemma 3 |
| **实现要点** | 设 $h_q$ 为查询头数，$h_k$ 为 KV 头数，则分组数 $g = h_q / h_k$，每个 KV 头服务 $g$ 个查询头 |

**GQA 工作原理示意图：**

```
MHA:          Q₁ Q₂ Q₃ Q₄ Q₅ Q₆    (6 查询头)
              K₁ K₂ K₃ K₄ K₅ K₆    (6 KV 头) — 全量 KV cache
                    ↓
GQA (g=2):    Q₁ Q₂ | Q₃ Q₄ | Q₅ Q₆
              K₁    | K₂    | K₃       (3 KV 头) — KV cache 减半
                    
MQA (g=6):    Q₁ Q₂ Q₃ Q₄ Q₅ Q₆
              K₁ (共享)                (1 KV 头) — KV cache 减 6 倍
```

#### MLA（Multi-head Latent Attention）

| 属性 | 描述 |
|------|------|
| **论文** | DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", 2024 |
| **核心思想** | 将 Key 和 Value 投影到低秩潜在空间 $c$，推理时只需缓存低维 $c$ 而非完整 K/V |
| **KV cache 节省** | **8-10 倍**（相比 MHA） |
| **推理时流程** | 缓存低秩表示 $c$ → 需要时通过上投影矩阵 $W_{UK}, W_{UV}$ 解压出完整 K/V |
| **RoPE 兼容挑战** | 低秩空间与 RoPE 不兼容，DeepSeek 采用部分维度的 RoPE 分离策略 |

**MLA 数学原理：**
```
标准 MHA:    K = X·W_K, V = X·W_V        → 缓存 K, V (d_model × 2)
MLA:         c = X·W_DC                   → 缓存 c (d_latent)
             K = c·W_UK, V = c·W_UV       → 运行时解压
```

其中 $d_{latent} \ll d_{model}$，典型压缩比 8-10x。

#### GQA vs MLA 全方位对比

| 维度 | GQA | MLA |
|:----|:---:|:---:|
| KV cache 节省 | 2-8x（取决于分组数） | 8-10x |
| 并行性 | 好 — 每组独立计算 | 差 — 单潜在向量需广播 |
| 表达能力 | 中等（受限的 KV 头数） | 高（上投影增加表达力） |
| 计算开销 | 几乎为零 | 增加少量上投影计算 |
| 实现复杂度 | 简单 | 中等（需处理 RoPE 不兼容） |
| 单 GPU 推理 | 快 | 长上下文极快 |
| 转换工具 | — | MHA2MLA, TransMLA 可用 |

#### MLA 后续发展

| 工作 | 年份 | 核心贡献 |
|:----|:----:|:---------|
| **TransMLA** | 2025.02 | 证明 GQA 均可表示为 MLA，提出 GQA→MLA 后训练转换方法 |
| **MHA2MLA** | ACL 2025 | RoPE 部分移除 + 联合 SVD 分解，Llama2-7B KV cache 降低 **92.19%**，仅需 0.3%-0.6% 训练数据 |
| **GLA (Grouped Latent Attention)** | 2025.05 | 解决 MLA 在张量并行中的广播瓶颈，推测解码比 FlashMLA **快 2 倍** |
| **CARE** | 2025 | 协方差感知低秩分解，困惑度降低 **215 倍** |

#### 小结

> 对于本项目（单 GPU 小模型推理），MLA 具有特殊价值：
> - 小模型内存预算更紧，MLA 的 KV cache 降低 90%+ 使其可处理更长上下文
> - 单 GPU 推理时 MLA 的并行短板影响小（没有跨 GPU 通信）
> - TransMLA/MHA2MLA 工具提供了从 GQA 迁移到 MLA 的现成路径
> - **推荐**：在 Transformer 基础模型中使用 Qwen2.5 风格的极简 GQA（2 KV heads），作为 MLA 的简化替代

---

### 1.3 FlashAttention-2 / FlashAttention-3

#### FlashAttention-2（2023）

| 属性 | 描述 |
|------|------|
| **改进** | 更好的序列长度并行性和工作划分 |
| **A100 利用率** | ~70% |
| **H100 利用率** | ~35%（受限于 Hopper 架构） |
| **适用性** | 所有 Ampere+ GPU，PyTorch 2.x 原生集成 |

#### FlashAttention-3（NeurIPS 2024 Spotlight）

| 属性 | 描述 |
|------|------|
| **论文** | Shah, Bikshandi, Zhang, Thakkar, Ramani, Tri Dao, "FlashAttention-3", 2024 |
| **三大创新** | 见下表 |
| **H100 性能** | FP16/BF16: 740-840 TFLOPS (75-85%)；FP8: **1.2-1.3 PFLOPS** (~85%) |
| **加速比** | vs FA-2: 1.5-2.0x |
| **硬件要求** | H100/H800 (Hopper)，CUDA >= 12.3 |

**三大技术创新详解：**

| 技术 | 原理 | 效果 |
|:----|:----|:----:|
| **Warp 专门化与异步** | 将 GPU warp 分为"生产者"(TMA 加载)和"消费者"(Tensor Core 计算)，重叠数据传输与计算 | 隐藏内存延迟 |
| **GEMM 与 Softmax 重叠** | "乒乓调度"在 GEMM 计算期间异步执行指数运算 | 隐藏指数运算延迟 |
| **FP8 低精度非相干处理** | 块量化 + Hadamard 变换，降低量化误差 | 量化误差降低 **2.6 倍** |

#### 小结

> - FlashAttention-2 **是单 GPU 训练的非协商条件（non-negotiable）**，A100 上即可使用
> - FlashAttention-3 需要 H100，对 A100 用户不可用，但 FA-2 已足够
> - 两者均已集成至 PyTorch、vLLM、TensorRT-LLM

---

### 1.4 RoPE 与 ALiBi 位置编码

#### RoPE（Rotary Position Embedding）

| 属性 | 描述 |
|:----|:------|
| **原理** | 通过旋转矩阵编码相对位置：$q_m = R(m) \cdot q$，$k_n = R(n) \cdot k$，使得 $q_m \cdot k_n = q \cdot R(n-m) \cdot k$ 仅依赖于相对位置 |
| **计算开销** | 极低（每 token 额外矩阵乘） |
| **长度外推** | 中等（需扩展 base frequency 或 NTK-aware 缩放） |
| **代表模型** | Llama, Mistral, Phi, Qwen, Gemma |
| **内存开销** | 极低（无额外参数） |

#### ALiBi（Attention with Linear Biases）

| 属性 | 描述 |
|:----|:------|
| **原理** | 在注意力分数上加线性偏置 $bias = -m \cdot \lVert i-j\rVert$，$m$ 是每个注意力头分配的斜率 |
| **长度外推** | **最佳**（无需任何修改即可外推到更长序列） |
| **内存开销** | 几乎为零（0-0.7%） |
| **代表模型** | BLOOM, Cerebras-GPT |

**2024 关键发现**：可通过约 1% 的高质量数据微调在模型间互换位置编码，无需从头训练。Gemma 3 采用创新方案：全局层使用 RoPE base 1M，局部层使用 base 10k，实现 128K 上下文。

#### 小结

> - **推荐 RoPE**：小模型生态的主流选择，与所有开源工具链兼容
> - 如果需要长度外推，可采用 YaRN 或 NTK-aware 扩展 RoPE base frequency
> - Gemma 3 的双层 RoPE 策略值得参考

---

### 1.5 MoE（Mixture of Experts）在小模型中的应用

#### 核心原理

MoE 将 Transformer 的 FFN 层替换为多个"专家"，每个 token 由路由网络（Router）选择 top-k 专家处理：

$$
y = \sum_{i=1}^{k} G(x)_i \cdot E_i(x)
$$

其中 $G(x)$ 是路由门控函数，$E_i(x)$ 是第 $i$ 个专家网络。

#### 小模型 MoE 关键发展

| 论文/模型 | 参数量 | 核心贡献 |
|:---------|:------:|:---------|
| **MoE-MLA-RoPE** (BabyLM 2025, ACL) | 17M-202M | MoE + MLA + RoPE 统一，KV cache 降 68%，推理加速 3.2x |
| **MH-MoE** (2024.11) | 与标准 MoE 持平 | 多头 MoE：不同注意力头访问不同专家，兼容 1-bit LLM |
| **DERN** (EMNLP 2025) | 任意 | 无需重训练剪枝专家，50% 稀疏度下性能提升 >5% |
| **压缩专家** (EMNLP 2025) | Phi-MoE, OLMoE | 轻量模块替代激活专家，恢复 >90% 性能，激活参数降低 >30% |

#### 小模型 MoE 的关键趋势

1. **细粒度专家**：使用大量微型专家（如 64 个 micro-expert）配合 top-k 路由提高专门化
2. **MoE + 高效注意力结合**：与 MLA、RoPE 等压缩技术配对减少内存与计算
3. **后训练压缩**：DERN 等方法无需重训练即可压缩/合并专家
4. **25M 以下验证**：小至 17M 参数的模型也能从 MoE 获益

#### 小结

> - MoE 在小模型中有效，17M 参数级别即可受益
> - MoE + MLA + RoPE 的组合是 2025 年小模型架构的前沿趋势
> - **顾虑**：MoE 训练稳定性要求更高，推理时通信和路由开销在单 GPU 上可能抵消部分效率提升
> - **建议**：作为扩展方向而非初始方案

---

## 2. 小模型专用架构

### 2.1 MobileLLM（Meta, ICML 2024）

| 属性 | 描述 |
|:----|:------|
| **论文** | Liu et al., "MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases", ICML 2024 |
| **核心发现** | 在 10 亿参数以下尺度，**深度优于宽度** |
| **定位** | **本项目最重要的参考论文之一** |

**模型配置：**

| 变体 | 层数 | 注意力头 | KV 头 | 隐藏维度 | 参数量 |
|:----|:----:|:--------:|:-----:|:--------:|:-----:|
| MobileLLM-125M | 30 | 9 | 3 | 576 | 124.6M |
| MobileLLM-350M | 32 | 15 | 5 | 960 | 345.3M |
| MobileLLM-600M | 40 | 18 | 6 | 1152 | 603.1M |
| MobileLLM-1B | 54 | 20 | 5 | 1280 | 1.01B |
| MobileLLM-1.5B | 54 | 25 | 5 | 1600 | 1.51B |

**五大架构创新详解：**

| 创新 | 原理 | 效果 |
|:----|:----|:----:|
| **深而瘦架构** | 更少的层维度 + 更多的层数（125M: 30层） | 深度增加比宽度扩展更有效 |
| **Embedding 共享** | 输入/输出 embedding 权重共享 | 125M 下节省 ~11.8% 参数 |
| **GQA** | 分组查询注意力，9 查询头共享 3 KV 头 | 减少 KV cache |
| **邻近块权重共享** | 相邻 Transformer 块间复制权重 | 减少内存移动和参数量 |
| **SwiGLU 激活** | $SwiGLU(x) = Swish(xW) \odot (xV)$ | 比 ReLU/GELU 更好的质量-效率平衡 |

**训练成本（32×A100-80GB）：**

| 模型 | 125M | 350M | 600M | 1B | 1.5B |
|:----|:----:|:----:|:----:|:--:|:----:|
| 训练时间 | ~3 天 | ~6 天 | ~8 天 | ~12 天 | ~18 天 |

**单 GPU 训练可行性：**
- 125M：单 A100 约 4-5 天 ✅ 可行
- 350M：单 A100 约 7-8 天 ⚠️ 约束边缘
- 600M+：超出 1 周约束 ❌

**性能表现：**

| 模型 | 零样本常识推理平均准确率 |
|:----|:---------------------:|
| OPT-125M | 42.6% |
| Pythia-160M | 42.5% |
| **MobileLLM-125M** | **46.3%** (+3.7%) |
| **MobileLLM-350M** | **51.3%** (+7.4% vs OPT-350M) |
| MobileLLM-1.5B | **59.4%** (超越 GPT-neo-2.7B 的 52.8%) |

#### 小结

> MobileLLM 是本项目 **最重要的架构参考**。其核心发现"深度优于宽度"直接指导了我们模型的参数分配策略。Embedding 共享和 GQA 是低成本高质量改进，应在我们的模型中默认采用。

---

### 2.2 Phi-3 / Phi-4 系列（Microsoft）

#### Phi-3 系列（2024 年 4 月）

| 模型 | 参数量 | 训练数据 | MMLU | 训练硬件 |
|:----|:------:|:--------:|:----:|:--------:|
| Phi-3-Mini | **3.8B** | 3.3T tokens | 69% | 512 H100, 7 天 |
| Phi-3-Small | 7B | 4.8T tokens | 75% | — |
| Phi-3-Medium | 14B | 4.8T tokens | 78% | — |

**核心创新**：不在架构而在数据 — 高质量合成"教科书式"数据 + 严格过滤。Phi-3-Mini 以 3.8B 参数匹敌 Mixtral 8x7B 和 GPT-3.5。

#### Phi-4 系列（2024 年 12 月）

| 特性 | Phi-4 (14B) | Phi-4-Mini (2025.02) |
|:----|:-----------:|:--------------------:|
| 参数量 | 14B | **3.8B** |
| 注意力 | 增强版 (4K ctx) | **GQA** |
| 词表大小 | 升级版 | **200K** (23+ 语言) |
| Embedding | 独立 | **共享** |
| 训练数据 | ~400B 合成数据 | 5T tokens |
| 训练硬件 | 512 A100-80G, 21 天 | 512 A100-80G, 21 天 |
| 上下文 | 4K | **128K** |

**Phi-4 系列的核心哲学**：数据质量优先于模型缩放。使用 50 个合成数据集共 ~400B tokens。Phi-4 超越 GPT-4o 和 Llama 3.3 在 GPQA 和 MATH 上，参数仅为 Llama 3.3 的 1/5。

#### 单 GPU 训练可行性
- 从头训练 3.8B **不可行**（512 A100-80G 训练 21 天）
- **但 QLoRA 微调现有 Phi-4-Mini**：单 A100 约 1-2 天 ✅ **高度可行**

#### 小结

> Phi-4 系列证明了 **数据质量可以大幅压倒模型规模**。对于本项目，Phi-4-Mini 是 **QLoRA 微调的最佳候选基础模型之一**（3.8B GQA + 128K 上下文 + 200K 多语言词表）。

---

### 2.3 Gemma 2 / Gemma 3（Google DeepMind）

#### Gemma 2（2024 年 6 月）

| 方面 | 描述 |
|:----|:------|
| 参数量 | 2.6B (标注 2B) |
| 注意力 | **MQA** (8 查询头, 单 KV) |
| 层数 | 18 |
| 位置编码 | RoPE |
| 上下文 | 80K tokens |
| 关键设计 | 交替局部/全局注意力, GeGLU 激活 |
| 训练方法 | **知识蒸馏**（从大模型） |

#### Gemma 3（2025 年 3 月）

| 方面 | Gemma 3 (1B) | Gemma 3 (4B) |
|:----|:------------:|:------------:|
| 非 embedding 参数 | 698M | 3,209M |
| 注意力 | **GQA** | **GQA** |
| 上下文 | 32K | **128K** |
| 关键设计 | 5:1 局部:全局层交替, QK-norm, 局部窗口 1024 tokens |
| RoPE base | 全局 1M / 局部 10k | 全局 1M / 局部 10k |
| 词表 | 262K (Gemini 2.0 tokenizer) | 262K |
| 训练数据 | 2T tokens | 4T tokens |
| 多语言 | 140+ 语言 | 140+ 语言 |

**核心演进 Gemma 2 → Gemma 3：**
- MQA → GQA（更灵活）
- Soft-capping + RMSNorm → QK-norm + RMSNorm
- 80K → 128K 上下文
- 局部注意力跨度仅 1,024 tokens（大幅降低 KV cache 膨胀）

#### 小结

> Gemma 3 的 **5:1 局部:全局层交替** 设计是一种高效的 KV cache 节省策略，同时局部注意力窗口 1024 显著限制了长上下文的显存膨胀。**推荐借鉴到我们的模型设计**。

---

### 2.4 Qwen2.5（Alibaba, 2024 年 9 月）

| 参数 | **0.5B** | **1.5B** | **3B** | **7B** |
|:----|:--------:|:--------:|:------:|:------:|
| 总参数 | 0.49B | 1.54B | 3.09B | 7.61B |
| 非 Emb 参数 | 0.36B | 1.31B | 2.77B | 6.53B |
| 隐藏维度 | 896 | 1,536 | 2,048 | 3,584 |
| 层数 | 24 | 28 | 36 | 28 |
| 查询头数 | 14 | 12 | 16 | 28 |
| **KV 头数** | **2** | **2** | **2** | **4** |
| Embedding 共享 | ✅ | ✅ | ✅ | ❌ |
| 上下文 | **32K** | **32K** | **32K** | **128K** |
| 训练 tokens | **18T** | **18T** | **18T** | **18T** |

**架构特点：**
- 所有模型统一使用 **GQA + SwiGLU + RoPE + RMSNorm**
- 0.5B 超越 Gemma2-2.6B 在多项数学和代码任务上（尽管小 5 倍）
- KV 头极少（2 个）在小模型中极其高效
- 18T tokens 远超 Chinchilla 最优，属于严重过训练

**关键启示**：Qwen2.5-0.5B 使用仅 2 个 KV 头实现了极强的效率。这是**本项目的 GQA 实现参考**。

#### 小结

> Qwen2.5 架构（尤其是 0.5B/1.5B）展示了极简 GQA（2 KV 头）在小模型上的优越性。**推荐采用 Qwen2.5 风格的 GQA（查询头:KV头 = 7:1）作为基础注意力机制**。

---

## 3. 面向效率的新型架构

### 3.1 BitNet / BitNet b1.58（Microsoft）

| 属性 | 描述 |
|:----|:------|
| **论文** | Wang, Ma et al. (Microsoft), "BitNet: 1-bit Pre-training for Large Language Models", JMLR 2025 |
| **b1.58 论文** | "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits", arXiv 2024.02 |
| **核心技术** | **BitLinear** 替换 nn.Linear：权重为三元值 $\{-1, 0, +1\}$，$log_2(3) \approx 1.58$ bits |
| **训练方式** | 从零训练（非后训练量化），表现匹配 FP16/BF16 Transformer |

**BitLinear 数学原理：**

标准 Linear：$y = x \cdot W$，其中 $W \in \mathbb{R}^{d_{in} \times d_{out}}$，FP16

BitLinear：$y = x \cdot \text{sign}(W) \cdot \alpha$，其中：
- $\text{sign}(W) \in \{-1, 0, +1\}$
- $\alpha = \text{mean}(\lVert W\rVert)$ 是缩放因子
- 总共 1.58 bits 每参数

**性能对比：**

| 模型 | 大小 | 内存 (GB) | 延迟 (ms) | PPL |
|:----|:----:|:---------:|:---------:|:---:|
| LLaMA LLM | 3B | 7.89 | 5.07 | 10.04 |
| **BitNet b1.58** | **3B** | **2.22 (3.55x 节省)** | **1.87 (2.71x 加速)** | **9.91** |
| BitNet b1.58 | 3.9B | 2.38 (3.32x) | 2.11 (2.40x) | 9.62 |

- 零样本准确率: BitNet b1.58 3B = 50.2% vs LLaMA LLM 3B = 49.7%
- **等价规律**: 13B BitNet b1.58 ≈ 3B FP16 LLM；30B ≈ 7B；70B ≈ 13B

#### bitnet.cpp（微软, 2024.10）

| 属性 | 描述 |
|:----|:------|
| 平台 | CPU 推理优化 |
| x86 加速 | 2.37-6.17 倍 |
| ARM 加速 | 1.37-5.07 倍 |
| 能耗降低 | 55%-82% |
| 极限能力 | **可在单 CPU 上运行 100B BitNet b1.58 模型，速度 5-7 tokens/s** |
| 开源 | [github.com/microsoft/BitNet](https://github.com/microsoft/BitNet) |

#### 后续发展

- **BitNet a4.8**: 将激活量化至 4-bit
- **Q-Sparse + BitNet b1.58 + MoE**: 被描述为未来超高效 LLM 的"基石"
- **微软 2025 年发布 BitNet b1.58 2B4T 开源权重模型**: 2B 参数、4T tokens 训练、1.58 bits

#### 小结

> BitNet b1.58 **可能是本项目最值得关注的前沿架构**：
> - 3B 参数仅需 2.22GB 显存 → 单 GPU 可轻松训练
> - 1 周约束内训练 1B-3B BitNet 模型 **高度可行**
> - CPU 推理速度快（100B 模型 CPU 可达 5-7 tok/s）
> - 微软已发布开源权重
> - **风险**：属于较新的研究方向，生态不如 Transformer 成熟，训练细节和调参经验较少

---

### 3.2 线性注意力机制最新进展

#### SSE（Sparse State Expansion）

| 属性 | 描述 |
|:----|:------|
| **论文** | ByteDance, "SSE: Scaling Linear Attention with Sparse State Expansion", 2025.07 |
| **核心思想** | 行稀疏更新 + softmax top-k 硬分类选择性地更新状态行 |
| **2B SSE-H 性能** | AIME24: 64.7, AIME25: 51.3 — 超越同尺寸开源 Transformer |
| **意义** | 线性注意力在推理任务上首次系统性超越 Transformer |

#### Higher-order Linear Attention (HLA)

| 属性 | 描述 |
|:----|:------|
| **论文** | Princeton/UCLA, "Higher-order Linear Attention", 2025.10 |
| **核心思想** | 将线性注意力推广到高阶交互，二阶 HLA 保持恒定大小状态 |
| **复杂度** | 每 token $O(d^2 + d \cdot d_v)$，**与序列长度无关** |
| **优势** | 精确因果流式，块并行训练通过关联扫描 |

#### 小结

> 线性注意力是活跃的研究前沿，SSE 和 HLA 代表了使线性注意力匹配甚至超越 Softmax 注意力的最新尝试。但这些工作都处于**非常早期的阶段**，不适合作为本项目的主要架构选择。

---

### 3.3 小结：架构选择综合对比

| 架构 | 训练可行性(单GPU/1周) | 推理速度 | 模型质量 | 代码生态 | 风险 | 综合评价 |
|:----|:-------------------:|:--------:|:--------:|:--------:|:---:|:--------:|
| **Transformer + GQA** (MobileLLM 风格) | ✅✅✅ | ✅✅✅ | ✅✅✅ | ✅✅✅✅✅ | 低 | ⭐ **主选** |
| **Mamba-2 Hybrid** | ✅✅ | ✅✅✅✅✅ | ✅✅✅ | ✅✅ | 中 | ⭐ 次选 |
| **BitNet b1.58** | ✅✅✅✅✅ | ✅✅✅✅✅ | ✅✅ | ✅✅ | 中高 | 前沿方向 |
| **MoE + MLA + RoPE** | ✅✅✅ | ✅✅✅✅ | ✅✅✅ | ✅ | 高 | 探索性 |
| **Phi-4/Qwen2.5 QLoRA 微调** | ✅✅✅✅✅ | ✅✅✅ | ✅✅✅✅✅ | ✅✅✅✅✅ | 极低 | ⭐ **快速验证** |

---

## 4. 缩放法则与数据策略

### 4.1 Chinchilla Scaling Law 在小模型上的适用性

#### Chinchilla 法则回顾

Hoffmann et al. (2022) 提出计算最优配比：**约 20 tokens 每参数**。即 1B 模型应训练约 20B tokens。

#### 2024-2025 新发现

**1. 数据质量感知缩放法则（2025）**

引入质量参数 $Q \in (0,1]$：

$$L(N,D,Q) = A/N^\alpha + B/(D^\beta \cdot Q^\gamma) + E$$

- 有效样本量 $D_{eff} = D \cdot Q^\gamma$，$\gamma \approx 1-2$
- **高质量数据可大幅降低模型大小和计算需求**

**2. "质量为数量"（2024.10）**

训练 200+ 模型 (25M-1.5B)。**<500M 参数的模型，改进数据质量（多样性 + 合成性）比增加原始数据更有效**。

**3. 推理感知缩放（Sardana et al., ICML 2024）**

若预期推理需求大（约 10 亿次请求），应训练比 Chinchilla 最优更小、时间更长的模型。

### 4.2 小模型实际数据需求

| 模型大小 | Chinchilla 最优 | 实际使用 (2024-2025) | 超额倍数 |
|:--------|:---------------:|:-------------------:|:--------:|
| 360M | ~7B tokens | 600B (SmolLM) | ~85x |
| 1B | ~20B tokens | 1.5T-12T | ~75-600x |
| 3B | ~60B tokens | 4T (Phi-3-mini) | ~66x |

**核心结论**：2024-2025 年主流做法是**大幅过训练**。原因：
1. 小模型推理成本低，可以承受更多预训练
2. 过训练显著提升 downstream 性能
3. 高质量数据可以缓解数据不足

### 4.3 本项目的推荐数据方案

| 约束 | 推荐配比（参数:数据） |
|:----|:------------------:|
| 单 GPU 1 周 (A100 80GB) | 100M-500M : 5B-50B tokens |
| RTX 4090 24GB | 100M-350M : 3B-20B tokens |

**数据配比建议：**

```
英语:       50-60%
中文:       15-20%
其他语言:    20-35%
代码:        5-10%  (如果通用模型)
```

---

## 5. 训练优化技术

### 5.1 WSD（Warmup-Stable-Decay）调度器

**核心原理**：WSD 将训练分为三阶段：

```
    LR
    ↑
    │          ┌────────────────┐ ← Stable (80%)
    │         ╱                  ↘
    │  ╱───                         ← Decay (10-20%)
    │ ╱  ← Warmup (2K steps)
    └──────────────────────────────────────→ Steps
```

**WSD vs Cosine 调度器：**

| 维度 | Cosine | WSD |
|:----|:-----:|:---:|
| 需预先指定总步数 | ✅ | ❌（Decay 可随时触发） |
| 课程学习兼容 | 差 | ✅（Decay 阶段换高质量数据） |
| 持续训练 | 不方便 | ✅（Stable 阶段直接继续） |
| 最终收敛质量 | 好 | 更好（完全退火到 0） |

**WSD 推荐配置（基于 MiniCPM 2024）：**

```python
def get_wsd_lr(step, warmup_steps, total_stable_steps, decay_steps, peak_lr):
    if step < warmup_steps:
        return peak_lr * step / warmup_steps          # Linear warmup
    elif step < warmup_steps + total_stable_steps:
        return peak_lr                                  # Stable phase
    else:
        decay_progress = (step - warmup_steps - total_stable_steps) / decay_steps
        decay_progress = min(decay_progress, 1.0)
        return peak_lr * (1 + math.cos(math.pi * decay_progress)) / 2  # Cosine decay to 0
```

**WSD 变体：**

| 变体 | 年份 | 核心改进 |
|:----|:----:|:---------|
| **FG-WSD** (Nanbeige4-3B) | 2025.12 | 将 Stable 细分为多子阶段，逐步提高数据质量 |
| **Power Scheduler** (IBM) | 2024.08 | 峰值 LR 对 batch size 和 token 数量无关 |
| **WSM** | 2025.07 | 省略 Decay 阶段，用 Checkpoint 加权平均替代 |

### 5.2 FSDP（Fully Sharded Data Parallel）

**原理**：将模型参数、梯度和优化器状态分片。

**单 GPU FSDP 配置：**

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy, CPUOffload

fsdp_config = {
    "sharding_strategy": ShardingStrategy.FULL_SHARD,   # ZeRO-3
    "cpu_offload": CPUOffload(offload_params=True),
    "mixed_precision": MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    ),
    "backward_prefetch": BackwardPrefetch.BACKWARD_PRE,
    "limit_all_gathers": True,
}
```

**显存估算 (FSDP + CPU offload, bf16)：**

| 模型大小 | bf16 参数显存 | FSDP+CPU Offload | + Activation Checkpoint |
|:--------|:------------:|:----------------:|:----------------------:|
| 350M | 700 MB | ~1-2 GB | ~1 GB |
| 1B | 2 GB | ~3-5 GB | ~2-3 GB |
| 3B | 6 GB | ~8-12 GB | ~5-7 GB |

### 5.3 对齐技术（SFT / DPO / ORPO / SimPO）

**各方法对比：**

| 方法 | 数据需求 | 显存 | 参考模型 | 单 GPU 友好度 |
|:----|:--------:|:----:|:--------:|:------------:|
| SFT | 指令-回答对 | 低 | 不需要 | ✅✅✅✅✅ |
| DPO | 配对偏好 | 中 | **需要** | ✅✅✅ |
| **ORPO** | 配对偏好 | **低** | **不需要** | ✅✅✅✅✅ |
| SimPO | 配对偏好 | 低 | 不需要 | ✅✅✅✅ |
| KTO | 未配对 | 中 | 需要 | ✅✅✅ |

**ORPO 优势（单 GPU 场景）：**

1. **不需要 reference model** → 节省 ~50% 显存（关键优势）
2. **单阶段**：同时做 SFT 和偏好对齐
3. 适合 7B 以下小模型

**ORPO 损失函数：**

$$
L_{ORPO} =
\underbrace{-\log p_\theta(y_c|x)}_{\text{SFT loss}}
+ \lambda \cdot
\underbrace{-\log \sigma\!\left(\log \frac{p_\theta(y_c|x)}{1-p_\theta(y_c|x)} - \log \frac{p_\theta(y_r|x)}{1-p_\theta(y_r|x)}\right)}_{\text{偏好 loss}}
$$

### 5.4 单 GPU 训练时间估算

| 任务 | A100 80GB | RTX 4090 24GB |
|:----|:---------:|:-------------:|
| 1B SFT, 100K 样本, LoRA | ~2 小时 | ~4 小时 |
| 1B DPO, 50K pairs, LoRA | ~1.5 小时 | ~3 小时 |
| 3B SFT, 100K 样本, LoRA | ~5 小时 | ~12 小时 |
| 7B QLoRA, 100K 样本 | ~8 小时 | 可能需要梯度累积 |
| 125M 从头训练, 10B tokens | ~2 天 | ~3 天 |
| 350M 从头训练, 50B tokens | ~5 天 | ~7 天 |

### 5.5 小结：单 GPU 最佳实践

**必选配置三件套：**
1. **混合精度 (bf16)** — 显存减半，速度翻倍
2. **Gradient Checkpointing** — 显存减少 40-60%，时间增加 20-30%
3. **Gradient Accumulation** — 模拟大 batch

**推荐训练栈：**

```yaml
precision: bf16
batch_size: 1-4 per GPU
gradient_accumulation: 8-32
activation_checkpointing: True
fsdp:
  enabled: True (with cpu_offload for >1B)
  sharding_strategy: FULL_SHARD
optimizer: AdamW (beta1=0.9, beta2=0.95, weight_decay=0.1)
scheduler: WSD (warmup=2000, stable=80%, decay=20%)
```

---

## 6. 量化技术

### 6.1 权重量化方法对比

| 方法 | 原理 | 4-bit PPL(LLaMA-3 8B) | 量化时间(70B) | 推理速度 | 特点 |
|:----|:----|:--------------------:|:------------:|:--------:|:----|
| **GPTQ** | 基于 Hessian 的 OBC 逐层补偿 | 7.96 | 数小时 | 快(ExLlama) | 成熟稳定 |
| **AWQ** | 激活显著性的通道缩放 | **7.98** | ~10 分钟 | 快 | **4-bit 最佳平衡** |
| **QuIP#** | Hadamard 变换+向量量化 | 8.73 | 中等 | 中等 | 低位宽鲁棒 |
| **VPTQ** | 向量量化+二阶优化+码本 | — | 较快 | 快 | 2-bit SOTA |
| **LieQ** | 专门优化 2-bit | 8.15 (2-bit!) | — | — | **2-bit 新 SOTA** |
| **bitsandbytes NF4** | 即用量化 | 近 GPTQ | **无需校准** | 中等 | 快速实验 |
| **AutoGPTQ** | GPTQ 封装 | 略高于 AWQ | ~30 分钟 | 快(43.7 tok/s) | 内存更低 |

### 6.2 位宽质量损失分析

| 位宽 | PPL 退化(相对 FP16) | 推荐用途 | 典型工具 |
|:----|:------------------:|:--------:|:--------:|
| **4-bit (Q4_K_M)** | **+0.06~0.13** | ✅ **生产部署** | AWQ/GPTQ/GGUF |
| **3-bit (Q3_K_M)** | +0.19~0.50 | ⚠️ 7B+可接受 | GGUF |
| **2-bit (Q2_K)** | +0.47~2.5+ | ❌ 不推荐 | LieQ/VPTQ |

**Mistral 7B WikiText-2 实测：**

| 方法 | 困惑度 | vs FP16 |
|:----|:-----:|:-------:|
| FP16 | 5.6934 | — |
| Q2_K (2-bit) | 6.1640 | +0.4706 |
| Q3_K_M (3-bit) | 5.8881 | +0.1947 |
| Q4_K_M (4-bit) | **5.7518** | **+0.0584** |
| AWQ 4-bit | **5.7415** | **+0.0481** |

### 6.3 KV-cache 量化

| 方法 | 年份 | 量化位宽 | 效果 | 质量损失 |
|:----|:----:|:--------:|:----:|:--------:|
| **KIVI** | ICML 2024 | 2-bit | 峰值内存减少 2.6x, 吞吐提升 2.35-3.47x | 近无损 |
| **KVQuant** | 2024 | 2-bit | 按通道量化 Key + Pre-RoPE Key 量化 | 近无损 |
| **SKVQ** | 2024 | Key 2-bit / Value 1.5-bit | 滑动窗口量化 | 近无损 |
| **QAQ** | 2024 | 自适应 | 最高 10 倍压缩 | 自适应 |
| **MiniKV** | 2025 | 2-bit | 逐层区分，86% 压缩率 | 近无损 |

### 6.4 动态量化 vs 静态量化

| 维度 | 动态量化 | 静态量化 |
|:----|:--------:|:--------:|
| 校准需要 | 无（推理时即时量化） | 需校准数据集（数分钟到数小时） |
| 推理速度 | 中等（运行时反量化开销） | **最优**（预量化权重直接计算） |
| 精度 | 略低 (NF4) | **更优** (AWQ/GPTQ) |
| 适用场景 | 快速实验、低频使用 | 生产部署、高频推理 |

### 6.5 小结

> **核心结论**：4-bit 量化（AWQ 或 GGUF Q4_K_M）是性价比最高的推理加速手段，可在不损失质量的情况下实现：
> - 内存节省：**4 倍**
> - 推理速度提升：GPU 上 2-3x，CPU 上受内存带宽限制
> - 质量损失：可忽略（PPL 增加 <0.1）

---

## 7. 推理框架与引擎

### 7.1 GPU 推理框架对比

**H100 上 120B 模型吞吐量对比：**

| 框架 | 1 并发 (tok/s) | 50 并发 (tok/s) | 100 并发 (tok/s) | TTFT (1并发) | TTFT (50并发) |
|:----|:--------------:|:---------------:|:----------------:|:------------:|:-------------:|
| **vLLM** | 187 | 2,212 | **4,742** | **53ms** | 7.5s |
| **SGLang** | 231 | **3,109** | 3,222 | 125ms | **3.1s** |
| **TensorRT-LLM** | **243** | 2,163 | 1,943 | 177ms | 4.1s |

**A100 上 Qwen-7B INT4：**

| 框架 | 吞吐量 | 每小时成本 |
|:----|:------:|:---------:|
| SGLang | 152 tok/s | 1.0 元 |
| vLLM | 128 tok/s | 1.3 元 |
| TensorRT-LLM | 95 tok/s | 1.5 元 |

### 7.2 Apple Silicon 框架对比（M2 Ultra）

| 框架 | 吞吐量 (tok/s) | P99 延迟 | 长上下文 |
|:----|:--------------:|:--------:|:--------:|
| **MLX** | **~230** | ~12ms | 良好 |
| **MLC-LLM** | ~190 | ~13ms | **最佳** |
| llama.cpp | ~150(短) | — | 差 |
| Ollama | 20-40 | — | 严重退化 |

### 7.3 各框架核心特性

| 框架 | 核心创新 | 硬件支持 | 优势场景 | 适用本项目 |
|:----|:--------:|:--------:|:--------|:----------:|
| **vLLM** | PagedAttention + 连续批处理 | NVIDIA, AMD, Intel | 高并发交互式 | ⭐ **GPU 推理首选** |
| **SGLang** | RadixAttention (前缀树 KV 重用) | NVIDIA, AMD | 结构化输出、RAG | ⭐ 备选 |
| **TensorRT-LLM** | 编译内核 + 融合算子 + FP8 | NVIDIA（最优） | 低延迟生产 | 次选 |
| **llama.cpp** | GGUF/GGML + CPU 优化 | CPU, GPU 通用 | CPU 推理、边缘部署 | ⭐ **CPU 推理首选** |
| **MLX** | Apple 原生框架 | Apple Silicon | Mac/iOS 部署 | Mac 场景 |
| **MLC-LLM** | TVM 编译 + 全平台 | 全平台 | 跨平台部署 | 备选 |

### 7.4 CPU 推理关键发现

**CPU 推理是内存带宽受限而非计算受限：**

| DDR5 配置 | Mistral 7B (tok/s) | LLaMA 3.1 8B (tok/s) |
|:----------|:------------------:|:--------------------:|
| 4800 MT/s (4 条) | 9.42 | 3.86 |
| 4800 MT/s (2 条) | 9.66 | 4.00 |
| **6000 MT/s (2 条)** | **11.34** | **4.74** |
| 6200 MT/s (2 条) | 11.93 | 4.87 |

**CPU vs GPU 速度对比（RTX 4090 基准）：**

| 模型 | CPU (llama.cpp) | GPU (vLLM) | 倍数 |
|:----|:--------------:|:----------:|:----:|
| Mistral 7B | 11.93 tok/s | 112.23 tok/s | 9.4x |
| LLaMA 3.1 8B | 4.87 tok/s | 55.46 tok/s | 11.4x |

**关键建议：**
- 使用 **2 条而非 4 条** 内存条
- 优先内存速度而非容量
- CPU 仍然比 GPU 慢约 **10-15 倍**
- 对于本项目的小模型 (<500M)，CPU 推理速度有望 >50 tok/s（GGUF Q4_K_M）

### 7.5 小结

> - **GPU 部署**：vLLM — 最广泛采用，社区最大，支持量化最全
> - **CPU 部署**：llama.cpp — 无可争议的 CPU 推理标准
> - **混合方案**：训练用 PyTorch，推理用 vLLM/llama.cpp

---

## 8. 推理加速技术

### 8.1 Speculative Decoding（推测解码）

**EAGLE 系列（SOTA 推测解码）：**

| 方法 | 速度提升 | 发表 | 核心创新 |
|:----|:--------:|:----:|:---------|
| Medusa | ~2.1x | 2024 | 多推测头并行解码 |
| **EAGLE-1** | ~3.0x | ICML 2024 | 特征层面推测（非 token 层面），附加 0.2-1.0B 参数 |
| **EAGLE-2** | ~4.0x | EMNLP 2024 | 动态推测树结构，无需重新训练 |
| **EAGLE-3** | **~5.6x** | NeurIPS 2025 | 多层特征融合 + 训练时测试，68K 对话数据 |

**EAGLE-3 实际模型测试：**

| 模型 | EAGLE-2 | EAGLE-3 | 提升 |
|:----|:-------:|:-------:|:----:|
| LLaMA-3.1-8B | 3.16x | **4.40x** | 1.39x |
| LLaMA-3.3-70B | 2.83x | **4.11x** | 1.45x |
| DeepSeek-R1-Distill-8B | 2.92x | **4.05x** | 1.39x |

**重要警告**：推测解码在消费级 GPU 上的实际效果远不如论文：

| 配置 | 加速比 | 原因 |
|:----|:------:|:-----|
| Qwen 2.5 3B + 0.5B draft | 1.13x (代码) / 0.78x (长上下文) | 缺少融合内核 |
| LLaMA-2 7B BF16 + EAGLE | **0.46x**（反而更慢） | GPU 内存带宽不够 |
| LLaMA-3 8B Q4_K_M + EAGLE-2 | **0.23x** | 量化 + 推测 = 双重开销 |

### 8.2 PagedAttention（vLLM 核心）

**核心思想**：借鉴操作系统虚拟内存分页，将 KV-cache 分为固定大小的块，通过块表映射实现**非连续物理存储**。

**性能数据：**
- 内存浪费：**~4%**（传统系统 20-38%）
- 吞吐量：相比 FasterTransformer/Orca 提升 **2-4 倍**
- 支持写时复制（copy-on-write）共享（并行采样、beam search）

### 8.3 StreamingLLM / Attention Sinks

**核心发现 (ICLR 2024)**：自回归 LM 的注意力机制过度关注初始 token（"注意力沉没"），因为 Softmax 对可见 token 存在偏置。

**解决方案**：
- 保留前 4 个初始 token（sinks）+ 滑动窗口中的最近 token
- 稳定生成超过 **4M token** 的长序列

### 8.4 小结：推理加速选择指南

| 场景 | 推荐方案 | 预期提升 |
|:----|:--------|:--------:|
| **消费级 GPU 部署** | AWQ 4-bit + vLLM | 4x 内存节省，近无损 |
| **CPU 部署** | GGUF Q4_K_M + llama.cpp | 4x 内存节省，依赖内存带宽 |
| **长上下文推理** | Mamba-Hybrid + KIVI KV-cache 量化 | 2-3.5x 吞吐，2.6x 内存节省 |
| **Apple Silicon** | MLX 4-bit | 40-70 tok/s |
| **推测解码（有充足 GPU）** | EAGLE-3 (>=24GB) | 4-5.6x 速度提升 |

---

## 9. 开源训练项目

### 9.1 完整可复现项目对比

| 项目 | 参数量 | 训练数据 | 框架 | 硬件需求 | GitHub | 适合本项目 |
|:----|:------:|:--------:|:----:|:--------:|:------|:----------:|
| **nanoGPT** | ~100M | 小型 | PyTorch | 单 GPU | karpathy/nanoGPT | ⭐⭐⭐ **代码参考** |
| **MiniMind** | 26M-108M | 5B tokens | PyTorch | RTX 4090 | jingyaogong/minimind | ⭐⭐⭐⭐⭐ **最匹配** |
| **TinyLlama** | 1.1B | 3T tokens | LitGPT | 多 GPU | zhang/tinyllama | ⭐⭐ 架构参考 |
| **SmolLM** | 135M-1.7B | 600B-1T tokens | Transformers | 多 GPU | huggingface/smollm | ⭐⭐ 数据参考 |
| **LitGPT** | 灵活 | 灵活 | Lightning | 灵活 | Lightning-AI/litgpt | ⭐⭐⭐ **训练框架** |
| **LLaMA-Factory** | 灵活 | 灵活 | Transformers | 灵活 | hiyouga/LLaMA-Factory | ⭐⭐⭐⭐⭐ **微调首选** |

### 9.2 MiniMind — 项目最佳参考

**MiniMind** 由 jingyaogong 开发，是**与本项目约束最匹配**的开源实现：

| 属性 | 描述 |
|:----|:------|
| 参数量 | 26M / 59M / 108M 三个版本 |
| 训练数据 | 5B tokens（SlimPajama + 自建） |
| 训练硬件 | **RTX 4090 24GB** |
| 训练时间 | **~2 小时**（26M）/ ~7 小时（108M） |
| 架构 | 标准 Decoder-only Transformer + RoPE |
| 推理 | 支持 llama.cpp GGUF 格式导出 |
| 代码量 | ~1000 行纯 PyTorch，极简可读 |

**MiniMind 的训练配置（108M 版本）：**

```yaml
model:
  dim: 768
  n_layers: 12
  n_heads: 12
  vocab_size: 6400
training:
  batch_size: 32
  seq_len: 512
  lr: 5e-4
  total_steps: 50000
  lr_scheduler: cosine
```

**从 MiniMind 可以学到：**
- 极简训练管线（~1000 行 PyTorch 完成预训练到推理）
- 在有限资源下训练小模型的完整流程
- tokenizer 选择（自定义 BPE vs 使用现有）
- 训练监控和损失曲线分析

### 9.3 LLaMA-Factory — 微调第一选择

| 属性 | 描述 |
|:----|:------|
| **定位** | 统一的大模型微调框架 |
| **支持的模型** | 100+（Llama, Qwen, Phi, Gemma, Mistral, etc.） |
| **训练策略** | Full FT / LoRA / QLoRA / GaLoRA / Lora+ |
| **对齐方法** | SFT / DPO / ORPO / SimPO / KTO / PPO |
| **支持的精度** | bf16 / fp16 / fp8 / 4-bit NF4 |
| **单 GPU 支持** | ✅ 完整支持 |
| **配置方式** | YAML 配置文件，无需编码 |

**LLaMA-Factory QLoRA 微调配置示例：**

```yaml
model_name_or_path: Qwen/Qwen2.5-1.5B
stage: sft
do_train: true
finetuning_type: lora
lora_target: all
lora_rank: 16
lora_alpha: 32
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 5.0e-5
num_train_epochs: 3
quantization_bit: 4
quantization_type: nf4
```

### 9.4 小结

> - **从零训练参考**：MiniMind（最匹配本项目的约束和规模）
> - **训练框架参考**：LitGPT / LLaMA-Factory（生产级）
> - **微调首选**：LLaMA-Factory（模型生态最全，配置最简单）
> - **架构参考**：MobileLLM（论文）+ TinyLlama（实现）

---

## 10. 训练工具与库

### 10.1 工具对比

| 工具 | 核心功能 | 适合场景 | 学习曲线 | 单 GPU 友好度 |
|:----|:--------|:--------|:--------:|:-------------:|
| **LLaMA-Factory** | 统一微调框架，100+ 模型 | ⭐ **微调首选** | 低 | ✅✅✅✅✅ |
| **Axolotl** | 灵活的训练配置 | 高级用户 | 中 | ✅✅✅✅ |
| **Unsloth** | LoRA/QLoRA 加速 | **QLoRA 加速** | 低 | ✅✅✅✅✅ |
| **TRL (HF)** | SFT+DPO+PPO | 对齐训练 | 中 | ✅✅✅✅ |
| **OpenRLHF** | 分布式 RLHF | 大规模对齐 | 高 | ✅✅ |
| **HALOs** | DPO/KTO/ORPO | 对齐研究 | 中 | ✅✅✅✅ |
| **Transformers (HF)** | 基础训练框架 | 一切 | 低-中 | ✅✅✅✅✅ |
| **DeepSpeed** | ZeRO 优化 | 大模型分布式 | 高 | ✅✅✅ |
| **PyTorch FSDP** | 分片数据并行 | 单 GPU/多 GPU | 中 | ✅✅✅✅✅ |

### 10.2 Unsloth — QLoRA 加速利器

| 属性 | 描述 |
|:----|:------|
| 加速比 | **2x 训练速度**（相比标准 QLoRA） |
| 内存节省 | **50% 更少** |
| 兼容性 | Llama, Mistral, Qwen, Phi, Gemma 等 |
| 实现方式 | 手动优化的 Triton/CUDA 内核 |
| 安装 | `pip install unsloth` |

### 10.3 PyTorch Compile

```python
model = torch.compile(model)  # A100 上提速 10-20%
```

- **A100 效果**：10-20% 训练加速
- **RTX 4090 效果**：5-15% 训练加速（取决于模型大小）
- **注意**：首次编译有冷启动延迟（几秒到几分钟）

### 10.4 推荐训练栈组合

```
┌─────────────────────────────────────────────────────────┐
│  nanoLLM 训练栈                                           │
├─────────────────────────────────────────────────────────┤
│  底层:    PyTorch 2.x + CUDA 12.x + FlashAttention-2     │
│  精度:    bf16 混合精度                                   │
│  并行:    PyTorch FSDP (FULL_SHARD + CPU offload)         │
│  编译:    torch.compile (可选)                            │
│  微调:    LLaMA-Factory / Unsloth                         │
│  对齐:    TRL (SFT + ORPO)                               │
│  实验:    wandb / tensorboard                             │
│  监控:    nvtop / nvidia-smi                              │
└─────────────────────────────────────────────────────────┘
```

---

## 11. 数据集

### 11.1 预训练数据集对比

| 数据集 | 规模 | 来源 | 特点 | 许可 | 推荐用途 |
|:------|:----:|:----|:----|:----:|:--------|
| **FineWeb** | 15T tokens | Common Crawl | 50+ 过滤策略对比，系统性实验 | 开放 | ⭐ **首选预训练** |
| **FineWeb-Edu** | 1.3T tokens | Common Crawl | 教育内容过滤，MMLU/ARC 大幅提升 | 开放 | ⭐ **高质量预训练** |
| **DCLM-Baseline** | 4.3T tokens | Common Crawl | FastText 分类器过滤，跨任务均衡 | 开放 | 高质量基线 |
| **RedPajama-V2** | 30T tokens | Common Crawl | 大规模，噪声较多，需额外过滤 | 开放 | 配合 PROX 过滤 |
| **SlimPajama** | 627B tokens | RedPajama 去重 | 小规模，高质量 | 开放 | ⭐ **小模型实验** |
| **Cosmopedia** | 30B+ | 合成 | 教科书级高质量，Phi 系列用 | 开放 | ⭐ **合成数据** |
| **StarCoder** | 800B tokens | 代码 | GitHub 代码数据 | 开放 | 代码任务 |
| **Pile** | 800B tokens | 多源 | 经典，质量参差 | 开放 | 参考 |

### 11.2 指令/对齐数据集

| 数据集 | 规模 | 类型 | 特点 |
|:------|:----:|:----|:----|
| **UltraFeedback** | 64K | 偏好数据 | DPO 标准训练数据 |
| **Tulu 3 dataset** | 326K | 指令+偏好 | 全面对齐数据集 |
| **OpenAssistant** | 161K | 多轮对话 | 高质量人工标注 |
| **Alpaca** | 52K | 指令 | 经典的 Self-Instruct 数据 |
| **ShareGPT** | 90K | 对话 | 真实用户与 GPT 对话 |
| **Dolly** | 15K | 指令 | Databricks 人工标注 |

### 11.3 数据处理流水线（推荐）

```python
from datatrove import DataFolder
from datatrove.pipeline.filters import (
    LanguageFilter, LengthFilter, PerplexityFilter, GopherFilter
)
from datatrove.pipeline.dedup import MinHashDedupFilter, ExactSubstringDedupFilter

pipeline = (
    DataFolder("input/")
    | LanguageFilter(("en", "zh", "ja", "ko"))
    | LengthFilter(min_tokens=50, max_tokens=100000)
    | GopherFilter()                     # 移除质量低的文档
    | PerplexityFilter(threshold=1000)   # 移除高困惑度文档
    | MinHashDedupFilter(threshold=0.85) # 模糊去重
    | ExactSubstringDedupFilter(min_length=50)  # 精确去重
)
```

### 11.4 小结：本项目的推荐数据方案

| 阶段 | 数据集 | 规模 | 说明 |
|:----|:------|:----:|:----|
| **预训练** | SlimPajama (主) + FineWeb-Edu 子集 | 5B-20B tokens | 均衡质量与规模 |
| **课程学习** | 先简单后复杂，Decay 阶段用 FineWeb-Edu | — | 参照 WSD + 课程学习 |
| **SFT** | Tulu 3 / UltraFeedback | 50K-100K | 确保多样性 |
| **对齐** | UltraFeedback (DPO/ORPO) | 64K pairs | 标准偏好数据 |

---

## 12. 综合技术栈推荐

### 12.1 推荐方案一览

根据项目约束（单 GPU、一周训练、快速推理），推荐**双轨策略**：

#### Track A：快速验证（1-2 天）

| 维度 | 选择 | 依据 |
|:----|:----|:------|
| **基础模型** | Qwen2.5-1.5B 或 Phi-4-Mini-3.8B | SOTA 小模型，GQA 架构，成熟生态 |
| **训练方法** | QLoRA (Unsloth) | 24GB VRAM 可微调 3.8B，速度 2x 标准 |
| **数据** | Tulu 3 SFT + UltraFeedback | 成熟的开源对齐数据集 |
| **对齐** | ORPO（不需要 reference model） | 节省 ~50% 显存，单阶段完成 |
| **GPU 推理** | vLLM + AWQ 4-bit | 50-110 tok/s，近无损 |
| **CPU 推理** | llama.cpp + GGUF Q4_K_M | 20-50 tok/s（小模型） |
| **工具** | LLaMA-Factory / Unsloth | 配置即用，零编码 |

#### Track B：从零训练（3-5 天）— 核心目标

| 维度 | 选择 | 依据 |
|:----|:------|:------|
| **架构** | MobileLLM 风格 Transformer + GQA | ICML 2024 小模型 SOTA，已验证深度>宽度 |
| **注意力** | Qwen2.5 风格 GQA (7:1 比例) | 2 KV 头，显存高效 |
| **激活** | SwiGLU | 比 GELU/ReLU 更好 |
| **位置编码** | RoPE (NTK-aware) | 生态标准，易于扩展 |
| **参数量** | 125M | 单 A100 4-5 天，单 RTX 4090 7 天 |
| **层数** | 30+（MobileLLM 深而瘦原则） | 深度优于宽度 |
| **Embedding** | 共享输入/输出 | 节省 ~12% 参数 |
| **训练精度** | bf16 混合精度 | 标准选择 |
| **调度器** | WSD | 2024-2025 主流，灵活 |
| **数据** | 10B-50B tokens | SlimPajama + FineWeb-Edu |
| **对齐** | SFT + ORPO | 无参考模型，适合单 GPU |
| **GPU 推理** | vLLM + AWQ 4-bit | 预期 >200 tok/s |
| **CPU 推理** | llama.cpp + GGUF Q4_K_M | 预期 >50 tok/s |

### 12.2 执行路线图

```
第 0 周                    第 1-2 周                   第 3-4 周              第 5+ 周
┌──────────┐             ┌──────────────┐             ┌──────────┐           ┌──────────┐
│ 环境搭建  │    ──→     │  Track A     │     ──→    │  Track B  │   ──→    │ 迭代优化  │
│ 数据准备  │             │  QLoRA 微调  │             │  从零训练  │           │  SFT+对齐  │
│ 代码初始化 │             │  (1-2天)     │             │  (3-5天)  │           │  部署上线  │
└──────────┘             └──────────────┘             └──────────┘           └──────────┘
```

### 12.3 风险评估

| 风险 | 概率 | 影响 | 缓解策略 |
|:----|:----:|:----:|:--------|
| 训练不收敛 | 低 | 高 | 使用 MobileLLM/Qwen2.5 已验证架构，不引入未经验证的新设计 |
| 显存不足 | 中 | 高 | 使用 FSDP + CPU offload + Gradient Checkpointing，缩小 `batch_size` |
| 训练时间超 1 周 | 中 | 中 | 先训 125M 版本，若时间允许再尝试 350M |
| 推理速度不达标 | 低 | 中 | AWQ 4-bit + vLLM，小模型在单 GPU 上几乎不可能慢 |
| 模型质量不理想 | 中 | 中 | Track A 确保可下达的最低质量，Track B 迭代改进 |
| 数据质量问题 | 中 | 中 | 使用 FineWeb-Edu / DCLM 等已验证的高质量数据集 |

---

## 13. 参考文献汇总

### 13.1 论文参考

| 论文 | 作者 | 年份/会议 | 领域 |
|:----|:----|:--------:|:----:|
| **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** | Gu & Dao | 2023 | SSM |
| **Mamba-2: Transformers are SSMs, SSMs are Transformers** | Dao & Gu | 2024 | SSM |
| **Jamba: A Hybrid Transformer-Mamba Language Model** | AI21 Labs | arXiv 2024 | 混合架构 |
| **FlashAttention-3** | Shah, Tri Dao et al. | NeurIPS 2024 | 高效注意力 |
| **DeepSeek-V2 (MLA)** | DeepSeek-AI | 2024 | 注意力优化 |
| **TransMLA** | PKU | 2025.02 | MLA 转换 |
| **MHA2MLA** | — | ACL 2025 | MLA 转换 |
| **GLA (Grouped Latent Attention)** | Princeton/Dao-AILab | 2025.05 | MLA 改进 |
| **MoE-MLA-RoPE** | BabyLM Workshop | ACL 2025 | MoE 小模型 |
| **MH-MoE** | — | 2024.11 | 多头 MoE |
| **DERN** | — | EMNLP 2025 | MoE 剪枝 |
| **SSE: Sparse State Expansion** | ByteDance | 2025.07 | 线性注意力 |
| **Higher-order Linear Attention (HLA)** | Princeton/UCLA | 2025.10 | 线性注意力 |
| **LION** | — | NeurIPS 2025 | 双向线性注意力 |
| **MobileLLM** | Liu et al. (Meta) | **ICML 2024** | 小模型架构 |
| **Phi-4 Technical Report** | Microsoft | arXiv 2024.12 | 小模型训练 |
| **Gemma 3 Technical Report** | Google DeepMind | 2025.03 | 小模型架构 |
| **Qwen2.5 Technical Report** | Alibaba | arXiv 2024.12 | 小模型架构 |
| **BitNet (JMLR 2025)** | Wang, Ma et al. (Microsoft) | **JMLR 2025** | 1-bit LLM |
| **The Era of 1-bit LLMs** | Microsoft | arXiv 2024.02 | BitNet b1.58 |
| **数据质量感知缩放法则** | — | 2025.09 | 缩放法则 |
| **Beyond Chinchilla-Optimal** | Sardana et al. | **ICML 2024** | 缩放法则 |
| **The FineWeb Datasets** | HuggingFace | 2024 | 数据集 |
| **PROX Framework** | Zhou et al. | **ICML 2025** | 数据过滤 |
| **Scaling Laws for Multilingual LMs** | He et al. | 2024.10 | 多语言缩放 |
| **MiniCPM** | — | 2024.04 | WSD 调度器 |
| **Power Scheduler** | IBM | 2024.08 | LR 调度器 |
| **WSM** | — | 2025.07 | Checkpoint 合并 |
| **Schedule-Free (SF-AdamW)** | — | **NeurIPS 2025** | LR 调度器 |
| **WSO vs WSD** | — | **ICLR 2025** | LR 调度器 |
| **AWQ** | — | 2024 | 量化 |
| **VPTQ** | — | 2024 | 量化 |
| **LieQ** | — | 2025 | 2-bit 量化 |
| **KIVI** | — | **ICML 2024** | KV-cache 量化 |
| **EAGLE-1/2/3** | — | ICML'24→NeurIPS'25 | 推测解码 |
| **Kangaroo** | — | 2024 | 自推测解码 |
| **StreamingLLM / Attention Sinks** | — | **ICLR 2024** | 长上下文 |
| **DuoAttention** | — | **ICLR 2025** | KV-cache 优化 |
| **Splitwise** | — | **ISCA 2024** | 分层推理 |

### 13.2 开源项目

| 项目 | 仓库 | 说明 |
|:----|:-----|:------|
| **MiniMind** | [jingyaogong/minimind](https://github.com/jingyaogong/minimind) | 本项目最佳代码参考 |
| **nanoGPT** | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | 最小化 GPT 训练 |
| **LLaMA-Factory** | [hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | 微调首选工具 |
| **LitGPT** | [Lightning-AI/litgpt](https://github.com/Lightning-AI/litgpt) | 官方训练框架 |
| **Unsloth** | [unslothai/unsloth](https://github.com/unslothai/unsloth) | QLoRA 加速 |
| **vLLM** | [vllm-project/vllm](https://github.com/vllm-project/vllm) | GPU 推理框架 |
| **llama.cpp** | [ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp) | CPU 推理框架 |
| **SGLang** | [sgl-project/sglang](https://github.com/sgl-project/sglang) | 高效 GPU 推理 |
| **MLX** | [ml-explore/mlx](https://github.com/ml-explore/mlx) | Apple Silicon 推理 |
| **BitNet** | [microsoft/BitNet](https://github.com/microsoft/BitNet) | 1-bit LLM 推理 |
| **datatrove** | [huggingface/datatrove](https://github.com/huggingface/datatrove) | 数据处理流水线 |
| **TRL** | [huggingface/trl](https://github.com/huggingface/trl) | 对齐训练 |
| **HALOs** | [ContextualAI/HALOs](https://github.com/ContextualAI/HALOs) | DPO/KTO/ORPO |

### 13.3 数据集

| 数据集 | 来源 |
|:------|:-----|
| FineWeb | [HuggingFace](https://huggingface.co/datasets/HuggingFaceFW/fineweb) |
| FineWeb-Edu | [HuggingFace](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) |
| DCLM | [HuggingFace](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) |
| SlimPajama | [HuggingFace](https://huggingface.co/datasets/cerebras/SlimPajama-627B) |
| Cosmopedia | [HuggingFace](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) |
| Ultrachat/UltraFeedback | [HuggingFace](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) |
| Tulu 3 | [HuggingFace](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) |

---

> **文档生成日期**：2026-06-07
> 
> **生成方式**：Claude Code 自动化研究（5 路并行 agent 覆盖架构、训练、推理、开源项目、综合路线图）
> 
> **下一步**：确认 GPU 硬件后，开始 Phase 0 — 环境搭建和项目代码初始化
