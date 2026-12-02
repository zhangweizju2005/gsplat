# 大场景 2DGS 实验复现手册（garden / rubble）

> 本文汇总本会话的全部实验过程、结论、数据集分析方法与可复现条件。
> 与 `GARDEN_EXPERIMENTS.zh.md`（garden 数值总表）互补：那份记录**结果**，
> 这份记录**怎么做、为什么这么做、哪些做法已被证伪**。
>
> 精度声明：文中 PSNR 保留到测量时的位数。val 只有 11–24 帧，单 seed 噪声带
> 约 0.1–0.3 dB，小于该量级的差异不应作为结论。

---

## 0. 环境

| 项 | 值 |
|---|---|
| GPU | RTX PRO 6000 Blackwell，95 GB |
| python | `~/.venv/3DGen/bin/python`（torch 2.15.0+cu134；裸 `python` 无 torch） |
| 前馈模型 | Scal3R，checkout `~/Github/Scal3R`（HEAD `f82fec9`） |
| 多视图几何 | pycolmap 4.3.0（含 CUDA） |
| 训练框架 | `surfel`（本 repo），gsplat 1.6.0 `rasterization_2dgs` |

---

## 1. 数据集与预处理

### 1.1 garden（Mip-NeRF 360）

| 项 | 值 |
|---|---|
| 路径 | `/media/aic/workspace1/Datasets/mipnerf360/garden` |
| 可用分辨率 | **只有 `images_4`，1297×840**（`images/`、`images_2/` 不存在），即本机最大原图 |
| 帧数 | 185（文件名 **大写 `.JPG`**） |
| COLMAP | `sparse/0`，模型网格 5187×3361，fx=3844.9，138,766 点 |
| 轨迹跨度 | 12.4458 |
| Scal3R 产物 | `518×322` EXR，fx≈377.7–379.9（随运行而异，**不可跨运行复用常数**） |
| sim.s（Scal3R→COLMAP） | 本机 5.5526（残差 0.509%）；文档记录 5.1309（0.300%） |

### 1.2 rubble（Mega-NeRF）

| 项 | 值 |
|---|---|
| 路径 | `/media/aic/workspace1/Datasets/Mega-NeRF/rubble-pixsfm` |
| 来源 | `rubble-pixsfm.tgz`（9.2 GB）解包 |
| 帧数 | 1678（train 1657 / val 21，`i % 83 == 0` 为 val） |
| 原生分辨率 | **4608×3456**；实验用 1/2 = 2304×1728、1/4 = 1152×864 |
| PixelSfM 产物 | `train|val/metadata/NNNNNN.pt`：`c2w`(3×4)、`intrinsics`(1-D)、`distortion` |
| 内参 | fx=fy=**2977.5**、cx=2304、cy=1728；畸变 ≈ 0（k1=−0.002） |
| **无稀疏点云** | 归档只有单帧 metadata，没有 COLMAP 稀疏模型 |
| **无 EXIF** | 原始 JPG 被剥掉 EXIF（0 个 tag） |
| `coordinates.pt` | `origin_drb=[1.8723,-7.8372,60.6031]`、`pose_scale_factor=150.0` |

### 1.3 ⚠️ PixelSfM 位姿用 OpenGL 相机坐标系

**本数据集上一切异常的总根源。** `metadata/*.pt` 的 `c2w` 确实是 camera-to-world，
**但相机系是 OpenGL（−Z 光轴、+Y 向上）**，不是 OpenCV（+Z 光轴、+Y 向下）。
字段名与摄影惯例都指向 OpenCV，因此极难察觉。

**判定方法**：用 COLMAP 几何验证后的 SIFT 内点（20,432 条、25 对），逐对三角化，
统计落在**两个相机前方**的比例。唯一正确的组合应几乎全在前方：

| 组合 | 点落在相机后 |
|---|---|
| **c2w + OpenGL(−Z) + K 缩到工作分辨率** | **1.1%** ✓ |
| w2c + OpenCV(+Z) | 8.7% |
| w2c + OpenCV，K 未缩放 | 12.7% |
| c2w + OpenCV(+Z) | 39.5% |
| **c2w + OpenCV + K/4（最初的实现）** | **98.9%** ✗ |

**复核**：修正后三角化重投影误差中位 **0.10 px**、p90 0.42 px；
DGI 点云投影 front 比例 **14% → 97%**；光轴平均 `(+0.712,+0.039,+0.033)` 沿 X 轴
（下视），与 `coordinates.pt` 分析一致。

**正确转换**：

```python
c2w_opencv = c2w_stored @ diag(1, -1, -1, 1)
K_render   = K_native * (render_W / 4608)      # 各向同性，fx == fy
```

**尺度含义**：`C_metric = C_normalised * 150 + origin_drb` 给出真实航迹
**248 m × 206 m、高约 65 m**；最小方差轴是 **X（std 0.9 m）**，即 X 为"上"，
无人机在 Y-Z 平面做下视蛇形扫描。

**这个 bug 曾造成的连锁误判**（全部作废）：

| 现象 | 当时的错误结论 | 真实原因 |
|---|---|---|
| DGI 云覆盖 10–25%、颜色相关 0.03 | "Scal3R 深度与 PixelSfM 位姿几何不相容" | 位姿朝后，反投影到相机背后 |
| 混合 gauge 训练卡在 13.86 dB | "混合 gauge 本身不成立" | 同上 |
| 三角化 99% 点跑到相机背后 | "PixelSfM 位姿不可信" | 同上 |
| ff 云 0% 可见、rot 差 176.9° | "两套 SfM 无一致相似变换" | 把 OpenGL 当 OpenCV 后又翻了一次 |
| 深度↔图像灰度相关 ≈ 0 | "深度图与图像无关" | 深度是几何量、图像是反照率，本就不该相关 |

### 1.4 Scal3R 运行：必须用 backend，且 VRAM 常驻

`python -m scal3r.run` 只转发 `InferenceRequest` 声明的字段，
`--state_device` / `--state_dtype` **到不了 backend**。必须直接调：

```bash
OPENCV_IO_ENABLE_OPENEXR=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m scal3r.pipelines.backend \
  --input_dir <imgs> --result_dir <out>/scal3r \
  --config configs/models/scal3r.yaml \
  --block_size 60 --overlap_size 20 \
  --state_device cuda --state_dtype bf16 --test_use_amp \
  --save_dpt 1 --save_xyz 0 --pgo_workers 16 \
  --max_align_points_per_frame 2000 \
  --streaming_state 0 --offload_batches 0 --offload_outputs 0
```

| 配置 | 结果 |
|---|---|
| 默认（host 常驻） | 1678 帧被内核 **OOM 杀死**（RSS ~60 GB，机器 62 GB） |
| `--streaming_state 1`（磁盘） | 能跑完，但**慢 35%**、显存一分不省、写出 **134 GB** offload |
| **`--state_device cuda --state_dtype bf16`** | **1678 帧 178 s、峰值 75.6 GB 显存、无 OOM**；900 帧实测 1.68× 加速、ATE +0.03pp |

**overlap 比例必须 ≥30%**：`60/20`（33%）可用；`64/16`（25%）与 `40/10`（25%）
的 block 链式对齐会崩（median ATE 17.6% / 31.6% vs 6.5%）。

**已知局限**：全量 1678 帧上 Scal3R 存在 **51% 的尺度漂移**（分段拟合 s 从 0.480
单调漂到 0.724），单一全局 Sim(3) 无法同时对齐首尾。分段内 ATE 只有 3–10%。

---

## 2. 构造规则（混合 gauge 与 DGI）

### 2.1 混合 gauge（Scal3R 深度 + 参考位姿）

以参考位姿（COLMAP / PixelSfM）为基准：

1. **位姿原样使用**，`Sim3.apply_to_reference_poses` 会在目标不是参考系时抛错，
   防止把 Scal3R→参考系的相似变换误加到参考位姿上（这个错误曾产生 12.29 dB 的臂）
2. **深度乘 `sim.s`** 进入参考 gauge
3. **DGI 反投影用深度网格自身的 K**，绝不用渲染 K
4. **渲染 K 由参考内参缩放**到渲染分辨率
5. `s_norm = 1/trajectory_span`（**不是** `1/camera_extent`）
6. `scene_scale` = 归一化后点云深度的 p99

### 2.2 ⛔ 不要用 `parse_feedforward` 复建混合 gauge

该 parser 假设 bundle 内深度与位姿**同 gauge**，只把归一化因子乘到深度上，
从不乘 Scal3R→参考系的 `sim.s`。实测：经它处理的混合 gauge 输入，
DGI 点云被压向相机 **sim.s 倍**（kNN 间距 1.257e-3 vs 正确 7.0e-3，比值 5.57 ≈ sim.s）。
混合 gauge 必须走 §2.1 的显式构造。

### 2.3 crop offset：Scal3R 深度网格是"缩放到 cover 后中心裁剪"

bundle 记录 `depth_resample="cover"` 与 `depth_crop_offset=[left, top, resized_w, resized_h]`。
rubble 是 `[0, 7, 518, 392]`（garden 是 `518×322`）。两处都会静默出错：

- **分母用 `resized`（392）而不是裁剪后的 `378`**。用 378 会把裁掉的 14 行折进尺度，
  使 `fx/fy` 从正确的 1.0085 变成 0.9725（各向异性）
- **主点要先加回裁剪偏移**：深度像素 `(u,v)` 位于 resized 的 `(u+left, v+top)`

实现见 `surfel/data/resolution.py::scale_K_to_grid(resample="cover")`。

---

## 3. 训练配置

### 3.1 标准 2DGS loss（全部实验相同）

| 项 | 值 |
|---|---|
| 光度 | L1 + SSIM，`ssim_lambda=0.2` |
| 畸变 | `dist_weight=0.1`，`dist_start_iter=3000` |
| 法向 | `normal_weight=0.05`，`normal_start_iter=2000` |
| GT 深度监督 | **全部关闭**（纯 RGB） |
| `sh_degree` / `packed` | 3 / false |

### 3.2 几何与稠密化

| 项 | 值 |
|---|---|
| `means_per_spacing` | 0.01（kNN spacing/step，gauge 无关；绝对 lr = 0.01 × spacing） |
| `grow_grad2d` / `grow_scale3d` | 2e-4 / 0.003 |
| `prune_scale3d` / `prune_opa` | 0.1 / 0.005 |
| refine | `[500, max_steps]`，每 100 步；`reset_every=3000` |
| `decay_means` | **false**（true 会掉 0.37 dB） |
| `spatial_lr_scale` | 1.0 |

### 3.3 数据划分

- garden：`test_every=8` → 161 train / 24 val
- rubble：归档自带划分 `i % 83 == 0` → 889 train / 11 val（900 帧子集）

### 3.4 初始点云密度

| 场景 | 上限 | 每帧点数 |
|---|---|---|
| garden | 1.5 M | 8,100 |
| rubble 900 帧 | 3 M | 3,300 |
| rubble 实验（最优） | **12 M** | 13,300 |

**密度对照（rubble，已否证一个假设）**：

| 初值 | 训练 loss(1800) | 稠密化超阈率 | 最终 val PSNR |
|---|---|---|---|
| 12 M | 0.157 | 0.2–3.6% | **21.81** |
| 2 M | **0.137** | 5.8–7.1% | 21.54 |

2 M 让训练中 loss 更低、稠密化更活跃，**但终值反而低 0.27 dB**。
"初值过密抑制稠密化 → 限制上限"这个假设**不成立**。教训：**训练 loss 不能推断终值**。

---

## 4. rubble 实验结果

统一条件：900 帧子集、7000 步、标准 2DGS loss、batch 6、无 CameraOpt、无 GT 深度。

| 臂 | 分辨率 | 初值 | 训练位姿 | PSNR | SSIM | GS 终值 |
|---|---|---|---|---|---|---|
| **ref** | 1152×864 | DGI 12 M | **PixelSfM** | **21.81** | **0.594** | 6.55 M |
| ref | 1152×864 | DGI 2 M | PixelSfM | 21.54 | 0.569 | 6.11 M |
| ref | 2304×1728 | DGI 12 M | PixelSfM | 20.98 | 0.489 | 6.19 M |
| ff | 1152×864 | DGI 12 M（前馈位姿建云） | PixelSfM | 21.06 | 0.574 | 7.64 M |
| sfm | 1152×864 | **SfM 三角化 40 k 点** | PixelSfM | 20.96 | 0.519 | 4.77 M |
| same-gauge | 1152×864 | DGI 3 M | **Scal3R** | 16.68 | 0.306 | 4.51 M |

### 因子分解

| 因子 | 幅度 | 依据 |
|---|---|---|
| **位姿源**（Scal3R→PixelSfM） | **+5.13 dB** | 16.68 → 21.81 |
| 建云位姿（前馈→参考） | +0.75 dB | 21.06 → 21.81 |
| 分辨率（1/2→1/4） | +0.83 dB | 20.98 → 21.81 |
| 初值密度（12 M→2 M） | −0.27 dB | 21.81 → 21.54 |

**结论**：位姿源是决定性因素；Scal3R 深度可用（配好位姿即 21.8 dB）；
21.81 距 garden 的 25.64 仍有 3.8 dB，与"不开 CameraOpt 上不了 25"一致。

---

## 5. 评价协议（重要）

### 5.1 CameraOpt 场景下 val@raw 无效

`CameraOptModule` 只覆盖 train 帧。训练后几何已适配**修正后**位姿，val 帧仍站在
原始位姿上 → 两者不在同一 gauge。必须报两个数：

| 口径 | 含义 |
|---|---|
| `val@raw` | val 用原始位姿渲染（历史口径，CameraOpt 场景下**无效**） |
| **`val@transplant`** | val 右乘**最近邻训练帧**的 delta（**真实口径**） |

**伪影幅度**（garden，同一几何、同一批 delta）：

| 口径 | PSNR |
|---|---|
| train @ raw | 19.778 |
| train @ 修正位姿 | **22.513**（+2.74，几何确实跟着位姿动了） |
| val @ raw | 19.700 |
| **val @ transplant** | **21.229**（+1.53） |

### 5.2 三方各管一件事

| 指标 | 管什么 | 盲区 |
|---|---|---|
| train loss / PSNR | 自洽性、训练健康度 | **对错误盆地全盲**（反例：train@corr 28.09 最高的一臂，GT 残差最差、val 最差） |
| val@transplant | 同 gauge 下对留出帧的泛化 | 依赖"新帧位姿可被校正"这一部署假设 |
| GT 误差 | 盆地漂移报警（仅监控，**永不进 loss**） | — |

### 5.3 指标符号

`n/p` = 每帧净位移 ÷ 累计路径（1 = 完全定向，0.03–0.08 = 震荡主导）；
`残差` = 训练帧对 GT 的平移误差中位（训练 gauge，×100 = %span）。

---

## 6. CameraOpt（garden，结论**仅限混合 gauge**）

### 6.1 修正后的基线

| 项 | 值 |
|---|---|
| 基线（Scal3R 位姿 + 自建云，7k） | 20.444 / 0.4045 |
| 上界（COLMAP GT 位姿 + 同一深度云，doc13） | **25.644 / 0.8165** |
| 联合 CameraOpt + val@transplant（7k） | 21.229 |
| 联合 CameraOpt + val@transplant（30k） | **21.453** |

### 6.2 三个已裁决的机制

1. **震荡主导**：恒定 lr 下位姿 net/path = 0.081（92% 位移自我抵消），
   且与 weight_decay 无关（reg=0 实测 net/path 0.080 不变）。
2. **锚定均衡**：photometric 均衡点偏离 GT 约 1.5e-3（≈1.6 px），
   且**对 lr / reg / 启动时刻全部不敏感**。把云重建到修正位姿上后，均衡原地钉住
   （GT 曲线全程平坦，位姿再优化无收益）。4.3 dB 缺口是**盆地差**，不是步长不够。
3. **游走税**：在完美 GT 位姿上仅开 CameraOpt，净漂移仅 0.098% span 但累计游走
   ~4% span，val 掉 **2.6 dB**。

### 6.3 推荐的 CameraOpt 配置（来自 E 系列）

```yaml
train.pose_opt: true
train.pose_opt_lr: 1.0e-3          # × sqrt(batch)
train.pose_opt_lr_final: 1.0e-5    # 几何衰减到此后保持
train.pose_opt_horizon: 7000       # 绝对步数，不随 max_steps 拉伸
train.pose_opt_accum: 25           # 位姿梯度累积
train.pose_opt_reg: 1.0e-6
```

| 臂 | 配置 | val@transplant | 游走税 |
|---|---|---|---|
| R 参考 | 恒定 5e-5 | 21.229 | 2.62 dB |
| E1 | 衰减 2e-4→2e-6 | 21.341 | 1.66 |
| E2 | 累积 25 | 21.105 | 0.65 |
| E3 | L2 罚 1e-2/1e-3 | 21.321 | 2.66（剂量不足，无效） |
| **E12** | **累积 25 + lr 1e-3→1e-5** | **21.376** | **0.47** |

**地平线教训**：把 100× 衰减摊满 `max_steps` 会让 30k 预算下的 LR 在 churn band
停 15k 步 → 震荡回归（net/path 0.194→0.059）、train 过拟合而移植泛化崩掉。
**horizon 必须是绝对步数。**

### 6.4 位姿误差扫描（iid 噪声）

在完美位姿上注入 iid SE(3) 噪声，扫 σ ∈ {0, 0.1, 0.25, 0.5, 1.0} %span：

- 误差越大 CameraOpt 修得越多（s100: 0.996%→0.444%，train@corr +1.5 dB）
- **但 val@raw 全面低于 frozen**（−0.08~−0.78），移植在 iid 场完全失效
  （相邻帧噪声不相关）
- **iid 模型下不存在"有用阈值"**；真实 Scal3R 误差是平滑场（SLAM 漂移），移植才有效

---

## 7. SfM 稀疏点云构建

归档无稀疏点云，需自行三角化。**不要用 pycolmap 的 `triangulate_points`**：
它要求 Reconstruction 由 COLMAP 自己建立，手工构造的 Image 缺 rig/frame/data_id
关联，导致 imported `points2D` 的 y 落在 [0,20]（应为 [0,864]）。

正确路线（`scripts/` 外的 `triangulate_matches.py` 实现）：

1. 从 database 读 keypoints + **`two_view_geometries`**（几何验证内点）
2. 每对独立三角化（DLT），按重投影/视角过滤
3. 按半径融合重复点，保留 ≥3 票

**产物**：40,269 点、重投影 0.10 px、融合半径 0.00135、场景范围 0.34。

**四个坑**：

| 坑 | 后果 |
|---|---|
| COLMAP `pair_id` = `image_id1 * 2147483647 + image_id2`（2³¹−1，**不是** 2³²） | 解码错 → 关键点索引全部越界 |
| 用 `matches`（原始匹配）而非 `two_view_geometries`（内点） | 99.97% 被重投影检验否掉 |
| 全局 union-find 串 track | 一个错误链会污染整条 track，78k track 只出 8 点 |
| pycolmap 4.x API 变更 | `Image.cam_from_world` 只读（位姿在 Frame 上）、`extraction_options.sift`、`Database` 不可构造 |

**对照**：SfM 40k 点 20.96 vs DGI 12M 点 21.81 —— 稀疏但精确的种子没有胜出，
稠密化能补上，但补不回 DGI 的密度优势。

---

## 8. 已证伪的做法（不要重复）

| 做法 | 实测结果 |
|---|---|
| `parse_feedforward` 复建混合 gauge | 点云被压 sim.s 倍（5.57×） |
| Scal3R 位姿当 COLMAP 位姿用（双重相似变换） | 12.29 dB |
| 把 OpenGL 相机系当 OpenCV | 98.9% 点跑到相机背后 |
| `decay_means=true` | −0.37 dB |
| CameraOpt 用 val@raw 评价 | 伪影 −1.53 dB，结论方向都错 |
| CameraOpt 衰减地平线随 `max_steps` 拉伸 | 30k 下震荡回归，val 反而降 |
| CameraOpt 用 Adam `weight_decay` 抑震荡 | reg=0 与 1e-6 无差别 |
| CameraOpt 延迟启动 / 线性 warmup | 更差（残差 2.50e-3 vs 1.65e-3），早期移动是高产的 |
| 用训练 loss 推断最终 val | 2M 初值 loss 更低但 val 低 0.27 dB |
| Scal3R `--streaming_state 1` 当默认 | 慢 35%、无显存收益、写 134 GB |
| 深度图与图像灰度做相关性检验 | 深度是几何量、图像是反照率，本就不该相关 |

---

## 9. 复现命令

### 9.1 garden（本 repo 内）

```bash
PY=~/.venv/3DGen/bin/python

# 三份实测配方（推荐入口）
$PY -m surfel.train.run --list-recipes
$PY -m surfel.train.run --recipe garden_2_sfm_dgi_nocamopt --dry-run
$PY -m surfel.train.run --recipe garden_3_scal3r_dgi_camopt

# doc13 复现（混合 gauge，需先跑预处理）
GARDEN_DATA=/path/to/garden GARDEN_SCAL3R=/path/to/ff/scal3r \
  $PY scripts/repro_garden_doc13.py --arm doc13
```

### 9.2 rubble

```bash
# 1. Scal3R 推理（必须 backend + VRAM 常驻，见 §1.4）
# 2. 建 DGI 云（混合 gauge 与同 gauge 各一朵）
# 3. 训练
$PY train_4cells.py --cloud ref --divisor 4 --steps 7000 --max-points 12000000
$PY train_s3r_samegauge.py --divisor 4 --steps 7000
```

> rubble 的实验脚本位于 git 仓库之外（`/home/aic/rubble_repro/`），
> 按项目约定不入库。本文 §1–§8 的条件足以从零重建。

---

## 10. 待办

- [ ] rubble 1678 帧全量（当前只跑 900 帧子集）
- [ ] CameraOpt 在**修正后**的 PixelSfM 位姿上重测（Scal3R 位姿上的结论不可直接沿用）
- [ ] 真正的 MVS 稠密点云（当前只有 40k 稀疏点；pycolmap PatchMatch 可试）
- [ ] Scal3R 的分段对齐修正（51% 尺度漂移，分段 ATE 3–10% 但全局不可用）
