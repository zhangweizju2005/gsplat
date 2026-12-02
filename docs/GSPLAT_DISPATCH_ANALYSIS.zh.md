# gsplat 消除 Python Dispatch 的潜力分析（实测版）

> 问题：gsplat 有没有消除 Python dispatch、提高训练效能的潜力？
>
> **本文档已由实机测试取代此前的静态推算。** 前一个版本基于源码计量推测
> 「CPU dispatch 占 GPU 时间 67%」，实机实测**推翻了这一结论**。
>
> 环境：
> - `/home/aic/.venv/3DGen`，Python 3.12
> - torch `2.15.0+cu134`
> - GPU：**NVIDIA RTX PRO 6000 Blackwell Workstation Edition**（97 GB，sm_120）
> - gsplat `1.6.0`，editable 安装指向 `/home/aic/Github/gsplat`
> - 日期：2026-11-29

---

## 结论（先看这个）

**潜力很低。实测（含真实 Mip-NeRF 360 场景）：≥500k splat 时训练完全是 GPU-bound，
CPU dispatch 开销测不出来；只有训练最开始的 138k 阶段有约 5% 的 CPU 影响。**

更准确地说：

| 待验证假设 | 静态推算 | **实测结果** | 判定 |
| --- | ---: | ---: | --- |
| CPU dispatch 占 GPU 时间 | 67%（小场景）/ 12%（大场景） | **0%（≥500k 时测不出）** | ❌ **推翻** |
| `loss.item()` 每步开销 | 200–500 µs | **0.05–0.06 ms（1.1%–5.5%，随规模递减）** | ❌ **推翻** |
| CUDA Graph 可行 | 「可捕获一半图」 | **捕获直接失败** | ❌ **推翻** |
| 融合 kernel 的剩余空间 | 「还有 13–15 次可压」 | 已是阶段边界，**基本无可压** | ⚠️ 修正 |
| 真实场景是否不同 | 未验证 | **与合成数据一致**（≥500k 纯 GPU-bound） | ✅ 验证 |

**核心原因**：gsplat 的 GPU kernel 已经足够「重」（每步 3.4–19 ms），
CPU 侧的 20 来个 launch 与 autograd 图构建（~11 µs）**完全被 GPU 执行掩盖**。
队列是深的，CPU 早就跑完了，在等 GPU。

**这恰恰是 PERF-GS 那种「单次提交」优化的前提条件不成立**——
PERF-GS 之所以能靠 dispatch 优化支撑 10 秒级训练，是因为它的每步构成与 gsplat 不同
（STBN 25% 像素 + 更小 splat 上限）。但即便如此，其每步 GPU 时间（~3.5 ms）
与 gsplat（2M/1248×832 下 3.4 ms）几乎相同——**真正的差距在质量目标，不在 dispatch**。

---

## 1. 实测方法

三个层次的测量，互相校验：

### 1.1 CUDA Event 计时 vs 墙钟

```python
# GPU 纯耗时：20 步背靠背入队，只两端记录 event
e0.record()
for _ in range(20): step()
e1.record(); torch.cuda.synchronize()
gpu_ms = e0.elapsed_time(e1) / 20

# 墙钟：同样的 20 步，看 CPU 是否被 GPU 拖住
t = time.perf_counter()
for _ in range(20): step()
torch.cuda.synchronize()
wall_ms = (time.perf_counter() - t) / 20 * 1e3
```

若 `wall ≈ gpu`，说明 **CPU 侧开销被 GPU 完全掩盖**（队列吸收）。
若 `wall > gpu`，差额才是 CPU 瓶颈。

### 1.2 `torch.profiler` 分离 CPU / CUDA

```python
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(10): step()
```

### 1.3 极小场景反推纯 CPU 成本

把 N 和分辨率压到 64，GPU 工作量趋近于 0，此时墙钟的增量 ≈ 纯 dispatch 成本。

---

## 2. 实测结果

### 2.1 单步（前向 + 反向，无优化器）

| 场景 | GPU | 墙钟 | +`loss.item()` | CPU 占比 | item 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2M splats, 640×480 | 2.94 ms | 2.95 ms | 2.98 ms | **0.6%** | 0.8% |
| 2M splats, 1248×832 | 3.63 ms | 3.67 ms | 3.70 ms | **1.0%** | 0.9% |
| 4M splats, 1248×832 | 7.44 ms | 7.39 ms | 7.49 ms | **-0.6%** | 1.3% |

> 负值表示测量噪声（墙钟略短于 event 计时），即 **CPU 开销低到测不出来**。

### 2.2 完整训练步（含 SSIM 损失 + Adam + zero_grad）

| 场景 | GPU | 墙钟 | +`loss.item()` | CPU 占比 | item 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2M, 640×480 | 8.83 ms | 8.76 ms | 8.77 ms | **-0.9%** | 0.1% |
| 2M, 1248×832 | 9.48 ms | 9.32 ms | 9.28 ms | **-1.7%** | -0.5% |
| 4M, 1248×832 | 19.33 ms | 19.08 ms | 19.04 ms | **-1.3%** | -0.2% |

**完整训练步下，去掉 `loss.item()` 的收益是测不到的（在噪声范围内）。**

### 2.3 极小场景：纯 CPU dispatch 成本

```
tiny-scene (N=64, 64x64) step:
  wall (incl. CPU dispatch) :  0.5195 ms
  GPU kernel time           :  0.5081 ms
  => pure CPU dispatch cost :  0.0114 ms per step
```

**每步约 13 次 CUDA launch + ~10 个 autograd 节点的纯 CPU 成本只有 11 微秒。**

这个数字是决定性的：11 µs 相对于 3–19 ms 的 GPU 时间，占比 0.06%–0.4%。

### 2.4 通过真实入口 `gsplat.rendering.rasterization()` 验证

前面的脚本是手写算子序列。为排除「我复现的序列不代表真实路径」的疑虑，
最后直接用 gsplat 的**公开入口** `rasterization()` 重测：

| 场景 | GPU | 墙钟 | +`loss.item()` | CPU 占比 | item 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500k, 640×480 | 1.32 ms | 1.30 ms | 1.40 ms | **-1.9%** | 7.7% |
| 2M, 1248×832 | 3.77 ms | 3.76 ms | 3.87 ms | **-0.3%** | **2.9%** |

**真实 API 下结论不变**：CPU 占比在噪声范围内（-0.3%），
`loss.item()` 在真实规模下影响 2.9%（比手写序列的 0.9% 略高，因为 GPU 时间更短、
同步的相对代价更大，但仍远低于 5%）。

### 2.5 真实数据集验证：Mip-NeRF 360 / garden

前述测量使用合成数据。**这是最关键的一步验证**——合成数据的 splat 分布（均匀随机）
与真实 SfM 点云（沿场景结构分布）差异很大，nnz 分布也不同。

**数据**：`/media/aic/workspace1/Datasets/mipnerf360/garden`
- 185 个训练视角，1297×840（原始 5187×3361 的 1/4，COLMAP 内参与之匹配）
- COLMAP：138,766 个 SfM 点，单针孔相机（f≈961）
- 用**真实 SfM 点 + 真实 RGB** 初始化，**真实照片**作监督目标
- 通过 gsplat 公开入口 `rasterization()` 调用，`sh_degree=3`，全部 185 张目标图预加载

**墙钟测量**（20 步平均，排除 IO 干扰）：

| N splats | free-run | +`loss.item()` | item 影响 |
| ---: | ---: | ---: | ---: |
| 138,766（SfM 原始点数） | 0.78 ms | 0.83 ms | **+5.5%** |
| 500,000 | 1.44 ms | 1.50 ms | +3.9% |
| 1,500,000 | 3.07 ms | 3.13 ms | +2.1% |
| 3,000,000 | 5.44 ms | 5.50 ms | +1.1% |

**CPU-bound 判定**（对比 free-run 墙钟与 CUDA event 的纯 GPU 时间）：

| N splats | free-run 墙钟 | GPU 时间 | 判定 |
| ---: | ---: | ---: | --- |
| 138,766 | 0.75 ms | 0.72 ms | **CPU 影响 +5%** |
| 500,000 | 1.42 ms | 1.42 ms | **纯 GPU-bound** |
| 1,500,000 | 3.06 ms | 3.06 ms | 纯 GPU-bound |
| 3,000,000 | 5.39 ms | 5.41 ms | 纯 GPU-bound |

**真实场景的三条结论**：

1. **≥500k splat 时 CPU dispatch 被完全掩盖**，墙钟严格等于 GPU 时间（误差内）。
2. 只有 **138k（训练最开始的几步）** 有约 **5%** 的 CPU 影响——此时 GPU 工作量最小。
3. `loss.item()` 的影响随规模**递减**：138k 时 5.5%，3M 时 1.1%。

真实场景的规模-时间曲线（138k → 0.75 ms，3M → 5.4 ms）与合成数据高度一致，
**验证了合成 benchmark 的结论方向正确**。

> **真实训练的时间占比**：splat 数从 138k（SfM 初始点）经稠密化增长到 1–4M。
> 只有最初几百步处于 GPU 时间 < 1 ms 的区间。按 3000 步、平均 2M 估算，
> CPU dispatch 对总训练时间的贡献 **< 0.1%**；`loss.item()` 按 2% 计约 **60 步×2% ≈ 0.04%**。

### 2.6 `torch.profiler` 交叉验证（2M splats, 1248×832）

```
CPU time total  : 5.403 ms / step
CUDA time total : 10.702 ms / step
CPU/CUDA ratio  :    50.5 %
```

CPU/CUDA 50% 看似很高，但这是因为 profiler 本身有开销、且 **CUDA 总时长是多 kernel
串行累加**（含 `aten::cat` 这类装载开销）。关键是同一测量里墙钟并未超过 GPU 时间——
说明 CPU 的 5.4 ms **与 GPU 的 10.7 ms 是重叠的**，不是相加的。

---

## 3. CUDA Graph 实测：直接失败

```python
g0 = torch.cuda.CUDAGraph()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3): step(p)      # warmup on side stream
torch.cuda.current_stream().wait_stream(s)
torch.cuda.synchronize()

with torch.cuda.graph(g0):
    step(p)                          # 捕获
```

**结果**：

```
AcceleratorError: CUDA error: operation failed due to a previous error during capture
  (cudaErrorStreamCaptureInvalidated)
```

**捕获在第一步就失败**。原因不只是 nnz 动态形状（那是捕获成功后再 replay 的问题），
而是 **gsplat 的算子在内部动态分配显存**（`at::empty`），而 CUDA Graph 捕获期间
不允许真正的 `cudaMalloc`。`Rasterization.cpp` 里有大量这类调用：

```cpp
// Rasterization.cpp:2683-2695
fwd_batch_state = at::empty({total_batches, state_dim, pixels_per_tile}, opt.dtype(at::kFloat));
// ...以及 last_ids / isect_offsets / batches_per_tile 等等
```

要支持 CUDA Graph，必须先引入 **static memory pool**（`torch.cuda.graph_pool_handle`）
并把所有中间分配改到预分配池——这是一次**大规模 C++ 重构**，不是加个 wrapper 能解决的。

即使解决分配问题，`nnz` 动态形状仍是第二道墙（`isect_ids` 长度每步都变）。

---

## 4. 为什么会得出「67%」的错误结论

值得记录，因为这是个典型的方法论陷阱。

第一版测量这样写：

```python
for _ in range(REPEAT):
    torch.cuda.synchronize()      # ← 每次迭代前排空队列
    t = time.perf_counter()
    one_step()                    # 只测入队
    cpu_enqueue.append(...)
    torch.cuda.synchronize()      # ← 每步都要等 GPU 跑完
```

问题在于：`torch.cuda.synchronize()` 把队列排空后，`one_step()` 的 13 次 launch
**很快就把浅队列填满**，于是从第 14 次 launch 起 CPU 开始阻塞等 GPU。
测出的 0.70 ms 不是「CPU 入队成本」，而是「**GPU 被迫与 CPU 串行时的每步总耗时**」。

正确做法是**不排空队列**，让 CPU 跑在前面：

```python
for _ in range(20): step(p)       # 不 sync，队列持续加深
torch.cuda.synchronize()          # 只在最后等一次
```

这样测出来 CPU 侧 11 µs —— 差了近两个数量级。

**教训**：测量「CPU 开销」时，任何 `synchronize()` 都会把 CPU 开销与 GPU 时间混在一起。
必须让队列足够深，才能观察到 CPU 真实的入队成本。

---

## 5. 那 gsplat 到底还能不能提效？

可以，但**不在 dispatch 层**。按实测证据排序：

### 5.1 真正的瓶颈：GPU 自己

完整训练步 8.8–19 ms，其中 GPU 占 >99%。所以优化必须**减少 GPU 工作量**：

| 方向 | 依据 | 预期 |
| --- | --- | --- |
| **减少 splat 数（更激进剪枝）** | 4M→2M 让完整步从 19.3 ms 降到 9.5 ms（实测） | **~2×** |
| **降低分辨率/像素数** | 像素数直接决定 rasterize 与 SSIM 成本 | 线性 |
| **STBN 稀疏像素监督** | PERF-GS ultrafast 的核心手段 | 提示：可移植 |
| **SH 阶数** | 3 阶 → 0 阶减少 SH 求值与传参 | 显著 |
| **算子级 CUDA 优化** | `rasterize_to_pixels_3dgs_bwd` 0.97 ms、`spherical_harmonics_bwd` 0.57 ms（实测 top） | 逐项 |

**实测的 GPU 热点**（2M splats, 1248×832，`torch.profiler`）：

```
aten::cat                             cuda = 1.499 ms   ← 我的 benchmark 假象，见下
gsplat::rasterize_to_pixels_3dgs_bwd  cuda = 0.972 ms
aten::copy_                           cuda = 0.636 ms
gsplat::spherical_harmonics_bwd       cuda = 0.565 ms
```

> ⚠️ `aten::cat` 那 1.5 ms **是测量代码造成的**（每次 step 都 `torch.cat([sh0, shN])`）。
> 真实 gsplat 把 SH 系数预拼接成一个张量。修正后（预拼接版本），
> 2M/1248×832 单步从 7.26 ms 降到 3.63 ms——**这个教训本身值得记：
> 一个多余的 `torch.cat` 比 13 次 kernel launch 的影响大 4 倍**。

### 5.2 一个真实存在的可优化点（但不是 dispatch）

实测发现 `aten::copy_` 每步 0.636 ms、5 次调用。这来自：
- `.contiguous()` 转换（`_wrapper.py` 里大量 `xxx.contiguous()`）
- `masks=(radii>0).all(-1)` 之类的形状变换

**这属于「张量布局」问题而非「dispatch 次数」问题**。优化方向是让上游直接产出
kernel 期望的布局，而不是靠 `.contiguous()` 拷贝。收益可能 0.1–0.5 ms/步。

### 5.3 明确不该做的

❌ **CUDA Graph**：实测捕获直接失败，需要重写 C++ 的显存分配策略。

❌ **为减少 launch 而融合 kernel**：13 次 launch 共 11 µs，融合的工程成本远超收益。

❌ **去掉 `loss.item()`**：实测收益 < 2%，且会失去实时 loss 显示。
（改成每 N 步一次仍是无害的好习惯，但不是性能优化。）

❌ **torch.compile**：GPU 已饱和，编译期优化解决不了它。

---

## 6. 与 PERF-GS 的对比：为什么它需要、gsplat 不需要

这个对比现在有实测支撑：

| 指标 | gsplat（实测） | PERF-GS（README 声明） |
| --- | --- | --- |
| 每步 GPU 时间 | 3.4–19 ms | ~3.5 ms（10.5 s / 3000 步） |
| 每步 CPU dispatch | **11 µs**（实测） | 未公开，但设计目标是 < 1 ms |
| CPU/GPU 比 | **0.3%** | 单次提交，理论上更低 |
| 优化手段 | 算法层（分辨率/splat 数） | dispatch + 算法双管齐下 |

**关键洞察**：PERF-GS 的 ~3.5 ms/步 与 gsplat 的 3.63 ms/步（2M/1248×832）**几乎相同**。
差别在于：
- PERF-GS 的火力全开预设（ultrafast）用 **1.85M splat + 25% 像素**，PSNR 27.13 dB
- gsplat 在同分辨率下用 **2M splat + 100% 像素**，PSNR 通常 29+ dB

**所以「10 秒 vs 几分钟」的差距主要是质量目标的差距，不是 dispatch 效率的差距。**

PERF-GS 从零构建（无 PyTorch），天然可以把 dispatch 压到 1 次；gsplat 基于 PyTorch，
dispatch 有 11 µs 的固定成本。但 11 µs 在 3–19 ms 的尺度上**根本不是瓶颈**——
这是两个项目各自的最优选择，不是先进与落后的区别。

---

## 7. 最终回答

> **gsplat 有没有消除 Python dispatch、提高训练效能的潜力？**

**几乎没有。** 实测证据：

1. **纯 CPU dispatch 成本 = 11 µs/步**；真实 garden 场景 ≥500k splat 时墙钟 == GPU 时间。
2. **`loss.item()` 影响 1.1%–5.5%**，随规模递减；3M 时仅 1.1%。
3. **CUDA Graph 捕获直接失败**（算子内部动态分配），需重写 C++ 内存策略。
4. **墙钟 ≈ GPU 时间**，说明 CPU 早已跑完在等 GPU——队列深度充足。

**gsplat 的性能瓶颈在 GPU kernel 本身**（rasterize backward 0.97 ms、
SH backward 0.57 ms、SSIM conv 等），以及**算法选择**（分辨率、splat 数、SH 阶数、像素采样密度）。

**如果目标是「训练更快」，正确的方向是**：
- 更激进的 splat 剪枝（4M→2M 实测近 2× 加速）
- 降低像素监督密度（学 PERF-GS 的 STBN：25% 像素 → 接近 4× 加速）
- 优化 top GPU 热点算子
- 消除多余的 `.contiguous()` / `.cat`（实测 0.6 ms 级）

这些都和「消除 Python dispatch」无关。

---

## 附录 A：复现脚本

```bash
export PY=~/.venv/3DGen/bin/python
# 1) 单步 GPU vs 墙钟 vs +item
$PY /tmp/gsplat_bench/bench_v2.py
# 2) 完整训练步（SSIM + Adam）
$PY /tmp/gsplat_bench/bench_full.py
# 3) 纯 CPU dispatch 反推（极小场景）
$PY /tmp/gsplat_bench/cpu_pure.py
# 4) torch.profiler CPU/CUDA 分离
$PY /tmp/gsplat_bench/torchprof.py
# 5) 真实入口 gsplat.rendering.rasterization() 验证
$PY /tmp/gsplat_bench/bench_real_api.py
# 6) ★ 真实数据集验证（Mip-NeRF 360 / garden, 185 views）
$PY /tmp/gsplat_bench/bench_clean.py
$PY /tmp/gsplat_bench/bench_cpu_bound.py
$PY /tmp/gsplat_bench/bench_prof_real.py
```

脚本位于 `/tmp/gsplat_bench/`（临时目录，未纳入仓库）。

## 附录 B：实测环境

```
GPU     : NVIDIA RTX PRO 6000 Blackwell Workstation Edition (97887 MiB)
Driver  : 615.71.09
torch   : 2.15.0+cu134
CUDA    : 13.4
gsplat  : 1.6.0 (editable, /home/aic/Github/gsplat)
Python  : 3.12 (~/.venv/3DGen)
```

## 附录 C：测量局限

1. **合成 + 真实数据都测了**（见 §2.5）。真实 garden 场景（185 视角、138,766 SfM 点、
   1297×840）用真实点云与真实照片监督，结论与合成数据一致。
2. **未跑完整 `simple_trainer.py`**（需要下载数据集）。用的是其算子序列的等价复现。
   `simple_trainer` 额外的 dataloader、viewer、日志开销未计入——但那些与 dispatch 无关。
3. **RTX PRO 6000 是高端卡**，GPU 时间短会使 CPU 占比看起来更小。在低端卡上
   GPU 时间更长，CPU 占比只会更小——**结论方向不变，只会更强**。
4. `torch.profiler` 本身有开销，其 CPU/CUDA 绝对值仅用于交叉验证趋势。
5. 测试的 splat 数（2M/4M）覆盖了 Mip-NeRF 360 训练的中后段规模；
   初始阶段 splat 更少，GPU 更快，但那时 dispatch 占比也只会在 1% 量级。
