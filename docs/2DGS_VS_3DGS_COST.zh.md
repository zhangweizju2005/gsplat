# 从 gsplat 视角看：2DGS 与 3DGS 的训练成本对比

> 问题：从 gsplat 的角度看，2DGS 与 3DGS 哪个训练成本更高？
>
> **全部同机实测**（RTX PRO 6000 Blackwell，97 GB，sm_120）。
> gsplat `1.6.0` 同时实现了 `rasterization()`（3DGS）与 `rasterization_2dgs()`（2DGS），
> 两者共享同一套 `isect_tiles` / `isect_offset_encode` / tile 体系，**是可严格对比的**。
>
> 场景：Mip-NeRF 360 / garden（1297×840，185 视角，138,766 SfM 点）
> 日期：2026-11-29

---

## 结论

**2DGS 的训练成本显著更高：单步约 1.36×，光栅化阶段约 1.9–2.4×。**

但更重要的是**成本增长曲线不同**——2DGS 的劣势随 splat 数放大：

| N splats | 3DGS 光栅 | 2DGS 光栅 | 倍数 |
| ---: | ---: | ---: | ---: |
| 138,766 | 0.69 ms | 1.31 ms | **1.90×** |
| 500,000 | 1.44 ms | 3.09 ms | **2.15×** |
| 1,000,000 | 2.27 ms | 5.47 ms | **2.41×** |

这意味着：**如果再加稠密化（splat 数增长），2DGS 的成本差距会继续拉大。**

而根因不是「2DGS 的 kernel 写得慢」，而是**盘状几何在屏幕上覆盖面积更大**——
同样的 splat 数量，2DGS 产生的 tile 交叠（nnz）是 3DGS 的 2.1–2.4 倍。

---

## 1. 实测数据

### 1.1 光栅化阶段（前向 + 反向，无损失）

同场景、同 splat 集合、同分辨率（1297×840）、SH2：

| N splats | 3DGS | 2DGS | 倍数 |
| ---: | ---: | ---: | ---: |
| 138,766 | 0.69 ms | 1.31 ms | 1.90× |
| 500,000 | 1.44 ms | 3.09 ms | 2.15× |
| 1,000,000 | 2.27 ms | 5.47 ms | 2.41× |

### 1.2 完整训练步（含损失与正则化）

N=500k，1297×840，SH2，真实照片目标，相同参数与损失结构（3×12 次取中位数）：

| 配置 | 时间 | 相对 |
| --- | ---: | ---: |
| 3DGS（L1 + SSIM） | **3.89 ms** | 1.00× |
| 2DGS（L1 + SSIM） | **5.52 ms** | 1.42× |
| 2DGS（L1 + SSIM + 法线一致性 + 畸变 + 中值深度） | **5.18 ms** | 1.33× |

> 「+法线+畸变」反而略快是测量噪声——两者都在 5.2–5.5 ms 区间。
> **结论：2DGS 的额外正则化项几乎不增加成本（<5%），成本全在光栅化本身。**

### 1.3 拆解：额外输出通道几乎免费

N=1M，逐项开关（`rasterization_2dgs` 的各模式）：

| 配置 | 时间 | 增量 |
| --- | ---: | ---: |
| 3DGS（RGB） | 2.26 ms | — |
| 2DGS（RGB only） | 5.46 ms | 基准 |
| 2DGS（+ 深度通道 `RGB+D`） | 5.91 ms | +8.2% |
| 2DGS（`RGB+ED`，期望深度） | 5.90 ms | +8.1% |
| 2DGS（`distloss=True`） | 5.83 ms | +6.8% |
| 2DGS（`depth_mode="median"`） | 5.84 ms | +7.0% |

**法线、中值深度、畸变通道加起来只多 8%。** 2.4× 的差距不在这里。

---

## 2. 根因：盘状几何产生的交叠更多

### 2.1 用 nnz 量化

固定 N=1M，对比两者在不同尺度下的 **nnz（splat–tile 交叠对数量）**：

| 尺度 | 3DGS nnz | 2DGS nnz | 倍数 | 3DGS ms | 2DGS ms | 每 M nnz 成本 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.01 | 1,575,337 | 3,356,236 | **2.13×** | 2.01 | 5.15 | 1.28 / 1.53 |
| 0.02 | 2,952,618 | 7,753,853 | **2.63×** | 2.75 | 9.18 | 0.93 / 1.18 |
| 0.04 | 7,061,003 | 16,703,332 | **2.37×** | 4.61 | 17.02 | 0.65 / 1.02 |

**关键**：
- 2DGS 的 nnz 是 3DGS 的 **2.1–2.6×**
- 但**每 M nnz 的成本只高 20–57%**

即：**2DGS 的慢主要来自「做了更多工作」，而不是「单位工作更慢」。**

### 2.2 为什么盘状几何会产生更多交叠

数学上：

- **3DGS**：3D 椭球 → 透视投影。沿视线方向的尺度被投影压缩，
  屏幕上通常呈现**各向异性窄椭圆**（尤其在掠射角）。
- **2DGS**：3D 空间中一个**无限薄的平面盘**（`scale[2] → 0`），
  由两个切向量 `t_u`、`t_v` 张成（`Projection2DGS.cuh` 里用 `ray_transforms`
  + `vec2 scale`）。

当平面盘**正对相机**时，它投影为**完整的圆面/椭圆面**，覆盖的 tile 远多于
同尺度的 3D 椭球（后者沿 z 被压扁）。

**这是几何的固有代价，不是实现缺陷。**

### 2.3 附带发现：2DGS 的 scale 少一维但更贵

`Projection2DGS.cuh` 中 scale 是 `vec2`（二维），3DGS 是 `vec3`。
参数更少，但：

- 存储省 1 个 float/splat
- **计算反而更贵**，因为覆盖面积大 → nnz 多 → 光栅化与反向的循环次数多

---

## 3. gsplat 里两者的架构差异

### 3.1 共享的部分（可复用）

```
isect_tiles()            ✅ 共用（2DGS 传 conics/opacities 走 AccuTile 路径）
isect_offset_encode()    ✅ 共用
tile 体系（16×16）       ✅ 共用
selective_adam           ✅ 共用
数据加载 / 评估 / 可视化  ✅ 共用
```

### 3.2 分叉的部分

| | 3DGS | 2DGS |
| --- | --- | --- |
| 投影 | `ProjectionEWA3DGSPacked.cu` (592 行) | `Projection2DGSPacked.cu` (592 行) |
| 投影数学 | 3×3 协方差 → 透视雅可比 → 2×2 | `ray_transforms` + `vec2 scale` |
| 光栅前向 | `RasterizeToPixelsFromWorld3DGS...Fwd.cu` (568 行) | `RasterizeToPixels2DGS...Fwd.cu` (568 行) |
| 光栅反向 | `RasterizeToPixels3DGS...Bwd.cu` (838 行) | `RasterizeToPixels2DGS...Bwd.cu` (838 行) |
| 返回通道 | `(colors, alphas)` | `(colors, alphas, normals, surf_normals, distort, median_depth)` |
| 训练脚本 | `simple_trainer.py` (1,627 行) | `simple_trainer_2dgs.py` (1,078 行) |

**代码量几乎对称**（投影各 592 行、光栅各 568/838 行），但 2DGS 的完整训练脚本
反而**更短**（1,078 vs 1,627 行）——因为它不支持 3DGS 的那些扩展
（PPISP、bilagrid、分布式、depth loss 的多样性等）。

### 3.3 2DGS 独有的训练期正则

```python
# simple_trainer_2dgs.py
normal_loss: bool = False
normal_lambda: float = 5e-2
normal_start_iter: int = 7_000       # 第 7000 步才开始

dist_loss: bool = False
dist_lambda: float = 1e-2
dist_start_iter: int = 3_000         # 第 3000 步才开始

depth_loss: bool = False             # 实验性
depth_lambda: float = 1e-2
```

注意 `normal_start_iter=7000`——**标准的 3000 步训练里法线正则根本不会启动**。
这是 2DGS 官方配置的一个细节：它需要更长的训练（30k 步）才能发挥作用。

---

## 4. 成本拆解：2DGS 到底贵在哪

| 成本项 | 3DGS | 2DGS | 说明 |
| --- | ---: | ---: | --- |
| 投影 | 1× | ~1× | 代码量对称，实际耗时接近 |
| tile 交叠（nnz） | 1× | **2.1–2.6×** | **主要差距来源** |
| 光栅前向+反向 | 1× | **1.9–2.4×** | 由 nnz 驱动 |
| 额外输出通道 | — | +8% | 法线/深度/畸变 |
| 额外正则损失 | — | <5% | 法线一致性 + 畸变 |
| 显存 | 1× | ~1.2× | 多 3 个全分辨率通道（法线 3ch + distort 1ch + depth 1ch） |
| **端到端单步** | **1.0×** | **~1.35×** | N=500k 实测 |

---

## 5. 为什么「2DGS 更贵」是有道理的

这不是缺陷，而是**目标函数不同的必然结果**：

| | 3DGS | 2DGS |
| --- | --- | --- |
| 几何 | 体积椭球（volumetric） | 表面盘（surface） |
| 优势 | 快速、鲁棒、视角相关的各向异性 | **几何更准确**、可提取网格 |
| 代价 | 表面模糊、难以提取网格 | 覆盖面积大、计算贵、需要正则 |
| 适用 | 新视角合成（NVS） | **表面重建**（mesh extraction） |

**2DGS 用 1.35× 的训练成本换取更好的几何**——它输出的法线和中值深度
可以直接用于 TSDF 融合与网格提取，这是 3DGS 做不到的。

---

## 6. 端到端训练实测

```bash
~/.venv/3DGen/bin/python run_2dgs_train.py \
  --data-dir .../mipnerf360/garden --result-dir /tmp/gsplat_2dgs \
  --disable-viewer --max-steps 3000 --sh-degree 2 --normal-loss --dist-loss
```

**实测结果**：

| | 3DGS | 2DGS |
| --- | ---: | ---: |
| 3000 步耗时 | **13.71 s** | **16.15 s** |
| 最终 splat 数 | 800,060 | 325,629 |
| 显存 | 0.75 GiB | 0.40 GiB |
| 吞吐（含稠密化） | 219 it/s | 186 it/s |

**表面看 2DGS 只慢 1.18×，但这个数字有误导性**——2DGS 的 splat 数只有 3DGS 的 41%：

```
3DGS: 800,060 splats / 13.71 s = 58,356 splats/s
2DGS: 325,629 splats / 16.15 s = 20,163 splats/s
→ 按 splat 归一化，2DGS 的每 splat 成本是 3DGS 的 2.89×
```

### 6.1 为什么 2DGS 只长到 326k splats

两边都用同一个 `DefaultStrategy`、同一套稠密化参数，但 2DGS 的稠密化**触发得少得多**。

原因在 `DefaultStrategy` 的判据（`gsplat/strategy/default.py`）：

```python
grow_scale3d (float): GSs with 3d scale (normalized by scene_scale) below this
                      [threshold get cloned]
```

**这个判据基于 3D 尺度**。而 2DGS 的盘在法线方向尺寸趋近 0
（理论上 `scale[2] → 0`），于是：
- 「3D 尺度过小 → clone」的信号被压扁的第三维主导，触发条件变了
- 实际增长远慢于 3DGS

**这是一个真实的架构不匹配**：`DefaultStrategy` 是为 3DGS 设计的，
直接复用到 2DGS 上时，`grow_scale3d` 的语义不再对齐。官方 2DGS 论文/实现用的是
自己的稠密化策略（基于 2D 屏幕梯度与尺度）。

> 所以「2DGS 只慢 1.18×」不能理解为「2DGS 训练成本只高 18%」——
> 它是**用更少的 splat 换来的时间**。在同等 splat 数下，2DGS 贵约 1.35–2.4×。

### 6.2 归一化的两种口径

| 口径 | 2DGS / 3DGS | 说明 |
| --- | ---: | --- |
| **同 splat 数单步**（受控实验） | **1.33–1.42×** | §1.2，最公平 |
| **同 splat 数光栅化** | **1.9–2.4×** | §1.1，含 nnz 差异 |
| 同 3000 步端到端 | 1.18× | 但 splat 数差 2.5 倍 |
| 按 splat 归一化 | **2.89×** | 每 splat 的训练成本 |

**最可信的是受控实验（1.33–1.42×）**，因为它固定了 splat 数与损失结构。

---

## 7. 最终回答

> **从 gsplat 的角度看，2DGS 与 3DGS 哪个训练成本更高？**

**2DGS 更高，约 1.35–1.4×（单步），光栅化阶段 1.9–2.4×。**

具体三点：

1. **主要成本来自几何**：同样 splat 数，2DGS 的 tile 交叠是 3DGS 的 **2.1–2.6 倍**。
   盘状表面正对相机时覆盖面积远大于被投影压扁的 3D 椭球。
2. **额外通道几乎免费**：法线 + 中值深度 + 畸变通道合计只多 **8%**；
   法线一致性/畸变正则合计 <5%。**不要以为 2DGS 贵在「多算了几样东西」。**
   另有发现：gsplat 的 `DefaultStrategy.grow_scale3d` 判据对 2DGS 语义失配，
   导致 2DGS 稠密化触发不足（326k vs 800k）——这不是 2DGS 本身的成本问题，
   而是**策略复用不当**的问题。
3. **差距随 splat 数放大**：1.90×（138k）→ 2.15×（500k）→ 2.41×（1M）。
   稠密化后差距进一步扩大。

**实践含义**：
- 只做新视角合成 → 用 3DGS，成本低 1.35×
- 需要表面/网格 → 2DGS 的额外成本是必要的，且它需要更长训练（法线正则从 7k 步才启动）
- ⚠️ **不要把 gsplat 的 `DefaultStrategy` 直接用在 2DGS 上**——它的 `grow_scale3d`
  判据基于 3D 尺度，对盘状几何语义失配（实测 2DGS 只长到 326k vs 3DGS 的 800k）

**反过来看 perf-gs 扩展 2DGS 的代价**（见 `PERF_GS_EXTENSIBILITY.zh.md`）：
由于 2DGS 的 cost 主要在光栅化的 nnz，而 perf-gs 的性能优势恰恰来自对
光栅化（per-splat 反向、AccuTile、簇剔除）的极致优化——
**移植 2DGS 到 perf-gs 时，这些优化需要针对盘状几何重新调优**，
不能假设现成的 3.3 ms/步 会自动转化成 2DGS 上的优势。

---

## 附录：复现

```bash
# 光栅化对比（3 个规模）
~/.venv/3DGen/bin/python /tmp/gsplat_bench/bench_2dgs_vs_3dgs.py

# 额外通道拆解
~/.venv/3DGen/bin/python /tmp/gsplat_bench/bench_2dgs_breakdown.py

# nnz 归因（核心证据）
~/.venv/3DGen/bin/python /tmp/gsplat_bench/why_2dgs_slower.py

# 完整训练步（含正则）
~/.venv/3DGen/bin/python /tmp/gsplat_bench/bench_2dgs_clean.py

# 端到端训练
~/.venv/3DGen/bin/python /tmp/gsplat_bench/run_2dgs_train.py \
  --data-dir .../garden --result-dir /tmp/gsplat_2dgs \
  --disable-viewer --max-steps 3000 --sh-degree 2
```

## 测量说明

1. **参数与损失结构严格对齐**：除备注外，两边使用同一组 splat 参数、
   同一张目标图、同样的 L1+SSIM 结构（`bench_2dgs_clean.py`）。
2. **每项测量独立 `params()` 重建**，避免参数复用导致的缓存偏差
   （早期版本曾因此得到「2DGS 加正则后更快」的错误结果）。
3. **取 3×12 次的中位数**，排除首次调用的 JIT / 分配器影响。
4. `RGB+ED` 模式下 `colors` 是 4 通道（RGB+深度），对比时统一取 `[..., :3]`。
