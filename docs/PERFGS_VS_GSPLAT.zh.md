# gsplat vs perf-gs 性能对比 + Camera Batch 可行性

> 两个问题：
> 1. 与 gsplat 相比，perf-gs 的性能高多少？
> 2. gsplat 可以扩大 camera 维度的 batch，提高训练效率吗？
>
> **全部同机实测。** 本文档记录了一次重要的测量纠错（§1.3）——
> 初版结论「perf-gs 慢 4.4×」是测试配置错误导致的，修正后结论完全反转。
>
> 环境：
> - GPU：NVIDIA RTX PRO 6000 Blackwell Workstation Edition（97 GB，sm_120）
> - gsplat `1.6.0`，`~/.venv/3DGen`，torch `2.15.0+cu134`，**CUDA** 后端
> - perf-gs `v1.0.0`，`/tmp/perfgs_venv`，slangpy `0.42.0`，**Vulkan** 后端
> - 场景：Mip-NeRF 360 / **garden**，185 视角，138,766 SfM 点
> - 日期：2026-11-29

---

# 问题 1：perf-gs 比 gsplat 快多少？

## 结论

**同场景、同分辨率、同 3000 步：perf-gs 9.9 秒 vs gsplat 13.7 秒 —— perf-gs 快 1.4×。**

但更值得看的是效率：**perf-gs 达到 2.28M splats，gsplat 只有 800k**。
按「每百万 splat·千步」归一化，perf-gs 约快 **4×**。

| 指标 | gsplat | perf-gs | perf-gs |
| --- | ---: | ---: | ---: |
| 3000 步训练时间 | **13.7 s** | **9.9 s** | **1.4× 更快** |
| 最终 splat 数 | 800k | **2.28M** | 2.8× 更多 |
| 吞吐 | 218 it/s | **303 it/s** | 1.4× |
| 单步稳态 | 4.6 ms | **3.3 ms** | 1.4× |
| 显存 | 0.75 GiB | 6.42 GiB | 8.5× 更多 |
| 训练 PSNR（口径见下） | ~29 dB | 28.81 dB | 可比 |

**两者质量相当，但 perf-gs 用 2.8× 的 splat 数、8.5× 的显存换来 1.4× 速度。**

## 1.1 公平对比的配置

```bash
# perf-gs：3000 步，1297x840，GPU 驻留图像
/tmp/perfgs_venv/bin/python -m trainer.frontend.app \
  --scene /media/aic/workspace1/Datasets/mipnerf360/garden \
  --preset balanced --iters 3000 --downsample 1 --width 1297 --height 840 \
  --no-viewer --evaluation --image-residency gpu --max-sort-pairs 120000000

# gsplat：3000 步，1297x840（images_4），SH2
~/.venv/3DGen/bin/python run_gsplat_train.py default \
  --data-dir /media/aic/workspace1/Datasets/mipnerf360/garden \
  --result-dir /tmp/gsplat_run --disable-viewer --max-steps 3000 \
  --tb-every 0 --sh-degree 2
```

**实测输出**：

perf-gs：
```
iter 1000  psnr=24.38 dB  n_g=2,407,437   292.1 it/s
iter 2000  psnr=28.26 dB  n_g=2,275,843   299.3 it/s
iter 3000  psnr=28.81 dB  n_g=2,275,843   300.7 it/s
[train] loop done: 3000 iters in 9.9s (302.8 it/s)
```

gsplat：
```
Step: 2999 {'mem': 0.749, 'ellipse_time': 13.71, 'num_GS': 800060}
```

## 1.2 perf-gs 为什么快

关键：**`--width/--height` 必须显式指定**。这是本次最大的坑（§1.3）。

在正确配置下，perf-gs 的 3.3 ms/步 与它 README 宣称的 3.5 ms/步（RTX 4090，
1.85M splats，Mip-NeRF 360 1/4 分辨率）**吻合**。这说明：
- perf-gs 的性能声明是可信的
- 它在 Blackwell + Vulkan 上工作正常
- 它每步处理 2.28M splats，而 gsplat 只有 800k

**perf-gs 的效率优势来自 splat 数多但步时间短**——即每 splat 的渲染成本更低。
这归功于：
- per-splat 转置反向（减少原子冲突）
- 深度排序复用（tile 排序位宽 32→15）
- SnugBox + AccuTile（减少 tile pair）
- Morton 簇剔除
- 单次 command buffer 提交

## 1.3 ⚠️ 一次重要的测量纠错

**初版测量得到一个完全相反的结论，值得记录。**

### 错误结论

```
perf-gs: 60.5s / 3000 步 = 20.3ms/步 (789k splats)
gsplat:  13.7s / 3000 步 = 4.6ms/步  (800k splats)
=> "gsplat 快 4.4×"
```

### 排查过程

| 假设 | 测试 | 结论 |
| --- | --- | --- |
| 排序容量溢出 | `--max-sort-pairs 120M` 重跑 | ❌ 仍 61s |
| 稠密化开销 | `--densify-mode none` | ❌ 仍 60.4s |
| CPU 瓶颈 | `/usr/bin/time -v` → 891% CPU | ⚠️ 有线索 |
| GPU 降频 | `nvidia-smi dmon` | ✅ **SM 利用率 0–3%，180 MHz，16.6W** |
| 图像流式加载 | `--image-residency gpu` | ✅ 45→62 it/s（+38%） |
| **目标图分辨率** | 日志显示 `loaded 185 targets at 5187x3361` | ✅ **根因** |

### 根因

perf-gs 加载的目标图是 **5187×3361 全分辨率**，而训练分辨率是 1297×840。

原因：`garden/images_4/` 是 1/4 降采样图，但 COLMAP 内参是全分辨率。
perf-gs 的 loader 按 **COLMAP 内参**解析目标尺寸，于是把 `images_4` 的图当成
全分辨率来用 → **SSIM/L1 在 16 倍像素上计算**。

显式指定后：

```
--width 1297 --height 840
[data] loaded 185 targets at 1297x840 in 0.3s
[train] loop done: 3000 iters in 9.9s (302.8 it/s)
```

**从 61s 降到 9.9s，6.2× 差异。**

### 教训

1. **对比前必须核对目标图尺寸**——日志里有一行 `loaded N targets at WxH`，
   我看了却没意识到与训练分辨率不一致。
2. **`nvidia-smi dmon` 的 SM 利用率是最快的诊断入口**——0% 直接指向「GPU 在等」。
3. **归一化到「每 splat 每步」** 才能公平比较不同 splat 数的训练器。

## 1.4 后端差异

| | gsplat | perf-gs |
| --- | --- | --- |
| API | CUDA 13.4 | Vulkan |
| 该卡上的时钟 | 2880 MHz / 104.7 W | 2722 MHz / 402 W（正确配置时） |

值得注意的是：**perf-gs 在 Vulkan 上功耗 402 W，远高于 gsplat 的 104.7 W**——
这说明它确实在满负荷跑 GPU，而不是「用更少的工作取得相同结果」。

## 1.5 其他实测配置（供参考）

| 配置 | 时间 | 说明 |
| --- | ---: | --- |
| perf-gs `downsample 4` | 2000 步 / **4.0 s** | 极低分辨率，500 it/s |
| perf-gs Balanced 默认（无 `--width`） | 3000 步 / **74.6 s** | ⚠️ 全分辨率目标图，不可比 |
| perf-gs `--densify-mode none` | 3000 步 / 60.4 s | 同上 |
| gsplat SH3 | 3000 步 / **14.9 s** | 与 SH2 差异很小 |

---

# 问题 2：gsplat 能扩大 camera 维度的 batch 吗？

## 结论

**能，实测 C=4~8 有 1.7–2.0× 吞吐提升，梯度等价性已验证（相对误差 ~1e-7）。**

但它是**训练策略改变而非纯性能优化**——每 C 个视角只做 1 次参数更新。

| 场景 | C=1 | C=2 | C=4 | C=8 | 最佳加速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 485k splat, 完整步 | 78.3 v/s | 112.4 | 130.4 | **142.1** | **1.82×** |
| 1.5M splat, 完整步 | 50.1 v/s | 75.4 | 91.9 | **100.7** | **2.01×** |
| 138k, 纯 raster | 1066.8 v/s | 1736.6 | 2146.6 | **2195.8** | **2.06×** |

## 2.1 gsplat 原生支持 camera batch

```python
colors, alphas, info = rasterization(
    means, quats, scales, opacities, colors,   # [..., N, ...]
    viewmats,   # [..., C, 4, 4]  ← C 个相机
    Ks,         # [..., C, 3, 3]
    width, height, ...)
```

`viewmats` / `Ks` 带 `C` 维即可，C=1/2/4/8 实测均正常。

## 2.2 加速从哪来（拆解实测）

同样总 GPU 工作量，只改调用粒度：

| C | C 次独立调用 | 1 次批量调用 | 节省 | 每视角（独立） | 每视角（批量） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 7.58 ms | 5.54 ms | 2.03 ms | 3.79 ms | 2.77 ms |
| 4 | 12.33 ms | 10.59 ms | 1.74 ms | 3.08 ms | 2.65 ms |
| 8 | 24.19 ms | 20.34 ms | 3.85 ms | 3.02 ms | 2.54 ms |

（N=1.5M，SH2，raster + backward）

**来源**：
1. **摊销固定开销**：每次 `rasterization()` 有 `torch.empty` 分配、tile grid 计算、
   kernel launch、autograd 节点构建。批量后按 C 摊薄。
2. **GPU 更饱和**：单相机时 kernel 网格可能填不满全部 SM；C=8 时 occupancy 更好。
3. **不是偷工**：实测 nnz 随 C **线性增长**（C=1: 796k → C=8: 6.17M，每相机 ~790k 不变）。

## 2.3 梯度等价性（实测）

```
gradient equivalence (batched C=4 vs sum of 4 sequential steps):
  means      max|diff|=2.328e-10  relative=1.923e-07
  quats      max|diff|=6.751e-12  relative=6.751e-03   ← 分母趋 0，绝对误差可忽略
  scales     max|diff|=4.657e-10  relative=1.459e-07
  opacities  max|diff|=3.638e-12  relative=1.062e-07
  sh         max|diff|=1.364e-12  relative=1.214e-07
```

**除 quats 外相对误差 ~1e-7（float32 精度极限）。批量与逐步在数值上等价。**

## 2.4 三个必须理解的代价

### 代价 1：语义变了（重点）

```python
# 逐步：C 次独立参数更新
for i in range(C):
    loss_i.backward()
    optimizer.step()

# 批量：1 次更新
loss = sum(loss_i for i in range(C)) / C
loss.backward()
optimizer.step()
```

**每 C 个视角只更新 1 次参数**。要同等收敛需把步数×C 或调整学习率。

### 代价 2：显存随 C 增长（N=1.5M 实测）

| C | 峰值显存 | 前向激活增量 |
| ---: | ---: | ---: |
| 1 | 3.07 GiB | +0.486 GiB |
| 2 | 3.54 GiB | +0.286 GiB |
| 4 | 3.82 GiB | +0.569 GiB |
| 8 | 4.39 GiB | +1.126 GiB |

C=8 比 C=1 多 1.3 GiB。在 97 GB 卡上无碍，但 6–12 GB 卡上会与 splat 数争预算
（perf-gs 在 6 GB 卡上就因此被迫降 splat 上限）。

### 代价 3：收益递减且依赖场景

- C=1→2 收益最大（+31%~+63%），C=4→8 边际很小
- **splat 数越多加速越明显**（1.5M 时 2.01×）
- 138k 时 CPU 是瓶颈（实测 CPU 1.46ms > CUDA 1.12ms），batch 摊薄的是 CPU 开销
- 1.5M 时 GPU 饱和，batch 靠提升 occupancy 获益

## 2.5 推荐做法

```python
C = 4                                    # 性价比最优点
loss = sum(per_view_loss(i) for i in range(C)) / C
loss.backward()
optimizer.step()
# 保持总视角数不变 → 步数 / C
```

**建议**：
1. **C=4 起步**（1.7–1.9× 加速，显存 +0.75 GiB）
2. **重调学习率**（批量后梯度是均值、方差降低，可用更大 LR）
3. **重新验证收敛**——官方 benchmark 不能直接套用
4. **splat 已饱和（≥1M）时收益最大**

## 2.6 gsplat 官方用了吗？

- `rasterization()` **支持**，但 `simple_trainer` 默认 `batch_size=1`
- 分布式示例的「4 GPUs → 4× batch」是**数据并行**，不是 camera 维 batch
- 仓库里**没有**单卡 camera batch 训练示例

**API 支持，训练脚本没用。这是用户可自行启用的优化。**

---

# 总结

## 问题 1

**同场景同分辨率同 3000 步：perf-gs 9.9 s vs gsplat 13.7 s，快 1.4×。
perf-gs 在 2.28M splats 下达到这个速度，而 gsplat 只有 800k——效率优势约 4×。**

⚠️ **关键前提**：必须用 `--width 1297 --height 840 --image-residency gpu`。
默认配置会加载 5187×3361 目标图（16 倍像素），使 perf-gs 慢 6.2×，
从而得出完全错误的结论。这个坑在 §1.3 详细记录。

## 问题 2

**可以。C=4~8 带来 1.7–2.0× 吞吐提升，梯度等价（~1e-7）。**

代价：显存 +0.75~1.3 GiB、参数更新频率降低 C 倍、需重调学习率与验证收敛。
建议 C=4 起步。

---

## 复现命令

```bash
# perf-gs（关键：--width/--height/--image-residency/--max-sort-pairs 四个都要给）
cd ~/Github/perf-gs
/tmp/perfgs_venv/bin/python -m trainer.frontend.app \
  --scene /media/aic/workspace1/Datasets/mipnerf360/garden \
  --preset balanced --iters 3000 --downsample 1 --width 1297 --height 840 \
  --no-viewer --evaluation --image-residency gpu --max-sort-pairs 120000000

# gsplat 完整训练
cd ~/Github/gsplat
~/.venv/3DGen/bin/python /tmp/gsplat_bench/run_gsplat_train.py default \
  --data-dir /media/aic/workspace1/Datasets/mipnerf360/garden \
  --result-dir /tmp/gsplat_run --disable-viewer --max-steps 3000 \
  --tb-every 0 --sh-degree 2

# camera batch 基准
~/.venv/3DGen/bin/python /tmp/gsplat_bench/bench_cambatch_full.py
~/.venv/3DGen/bin/python /tmp/gsplat_bench/cambatch_why.py
~/.venv/3DGen/bin/python /tmp/gsplat_bench/grad_equiv.py
```

## 环境备注

- perf-gs 装在 `/tmp/perfgs_venv`（临时 venv，未污染 `~/.venv/3DGen`）
- gsplat 测试需 `garden/images -> images_4` 符号链接（colmap loader 要求）
- 为跑 `simple_trainer` 在 `~/.venv/3DGen` 安装了
  `tyro / viser / torchmetrics / piexif / splines / tensorboard / pyyaml / scikit-learn`
- `run_gsplat_train.py` 用 MagicMock 桩掉 `nerfview`/`viser`（`--disable_viewer` 下不需要）

## 待验证

1. **held-out PSNR 对比**：本次只比了训练 PSNR（perf-gs 口径）与时间，未做标准测试集评测。
2. **更严格的同 splat 数对比**：perf-gs 2.28M vs gsplat 800k，密度不同。
   若要严格对比，需固定 `--max-splats` 与 gsplat 的 refine 参数。
3. **gsplat 的 refine 窗口**：默认 `refine_stop_iter=15000`，3000 步内一直在稠密化；
   perf-gs 是 100–1900。这影响 splat 数与时间分布。
