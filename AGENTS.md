# 项目记忆（AGENTS.md）

> 每次会话自动加载。**只放"不知道就会犯错"的东西和指针**，不放过程记录。
> §2 是判据，§3 是生成新判据的原则。数据集专属的数值与经过见被指向的文档。

---

## 0. 这是什么项目

`gsplat` 上游 + `surfel/` 配套包，用于在**大场景航拍/城市块**上训练 2DGS。
数据来自前馈模型（Scal3R）或 SfM（COLMAP / PixelSfM），支持混合 gauge
（A 的深度 + B 的位姿）。

```bash
~/.venv/3DGen/bin/python -m surfel.train.run --list-recipes   # 裸 python 无 torch
```

---

## 1. 开新数据集之前

**必读** `docs/DATASET_CHECKLIST.zh.md`（阶段 A–G，带可判定的门禁）。
**阶段 A 任一失败就不要开始训练**——A 阶段是唯一能在花掉 GPU 时间之前
发现"数据本身不支持这个任务"的地方。

配套：`LARGE_SCENE_REPRO_MANUAL.zh.md`（各数据集经过、已撤回的说法）、
`GARDEN_EXPERIMENTS.zh.md`（数值总表）、`SURFEL_2DGS_LARGE_SCENE.zh.md`
（实现契约）、`surfel/config/configs/README.md`（配方与实测数字）。

已验证配方（实测 PSNR 是**该分辨率/划分下**的数，不可跨条件引用）：

| 配方 | 模式 |
|---|---|
| `matrixcity_gtpose_s3rdepth` | GT pose + DGI(前馈 depth)，混合 gauge |
| `garden_3_scal3r_dgi_camopt` | 前馈 pose + DGI(前馈 depth) + CameraOpt |
| `garden_2_sfm_dgi_nocamopt` | 参考 pose + DGI(前馈 depth)，须 harness |

---

## 2. 八条不可违反的不变量

每条的写法是**「规则 → 为什么看不见 → 怎么查」**。判据不依赖具体数据集。

### R1. 前馈模型自报的 K 不是标定值

**规则**：深度反投影与渲染都用**参考 K 按前馈的 resize+crop 几何换算**后的值。
**为什么看不见**：K 错时训练视角自洽闭环，训练 loss 与正确臂几乎相同，
只有验证视角崩——它是**相机模型误差**，训练无法修正。
**怎么查**：`surfel.data.feedforward.check_depth_intrinsics(K_front, K_ref, depth_grid)`
返回三种裁决，**不可混为一谈**：

| 裁决 | 含义 | 处置 |
|---|---|---|
| `agrees` | 一致 | 无 |
| `front_end_misfit` | 前馈**重估了整个相机** | 用参考 K，不是 bundle bug |
| `crop_geometry_suspect` | 主点偏且前馈未落在置中默认值 | **bundle 的裁剪几何记错了**，抛错 |

> ⚠ **"`cx/cy` 精确" 不是几何正确的证据。** 前馈的主点默认就是**输出网格中心**。
> 当参考 K 换算后也恰好落在中心时，两者无法区分（此时 `cx/cy` 恒等成立，
> 但焦距仍可能偏）。判据必须问"前馈是否落在置中默认值"，而不是只看残差大小。

### R2. 反投影 K 与渲染 K 必须同源

`Camera.depth_K`（DGI 反投影）与 `Camera.K`（渲染）来自同一套光学。
一个用参考值一个用前馈值会让点云与相机错配，误差叠加而非抵消。

### R3. 参考位姿是 gauge 的参考系，绝不对它施加相似变换

`Sim3.apply_to_reference_poses` 断言方向——不要绕过。
处方的做法是**把尺度乘进深度**，不是乘进位姿。

### R4. 尺度必须真的写进深度值，不能只记在元数据里

**验收**：`cloud_median_depth` 与同源参考臂差 **0.01% 量级**。
差几倍 = 漏乘；差几个百分点 = 尺度用错层级（见 R5）。
parser 不会替你检查——它的"深度与位姿同 gauge"假设由调用方保证。

### R5. 前馈尺度在 run / 段 / 帧三个层级都可能漂移

**诊断顺序不可颠倒**：①先排 K → ②逐帧算尺度 → ③9 帧中值残差 < 1% 才逐帧修正。

**为什么顺序重要**（两类估计器对 K 的敏感度不同）：

| 估计器 | K 的影响 | 顺序颠倒的后果 |
|---|---|---|
| 恒定高度/去平面拟合 | 只是**全局乘子** | 不影响帧间相对量，结论仍成立 |
| 逐帧重投影深度比 | 进入**每一环** | 链条逐环偏斜，结论失真 |

修正不了就退回分段常数，并把"未达到逐帧门限"写进结论——不要假装它是逐帧的。

### R6. 位置残差看不见旋转失败

**怎么查**：三个量，缺一不可。

```
signed_axis = mean(optical_axis · world_down)      # 正下视应 ≈ +1；≈ −1 是整体翻转
residual_axis_dot = |axis(rel_rotation) · optical_axis|   # ≈1 纯 roll，≈0 纯翻转
position_residual_pct = RMS / trajectory_span      # 只排除平移失败
```

> ⚠ **不要用 `up` 轴 std 判 roll。** 航向覆盖 360° 时（多方向航线），up 列本身
> 就铺满水平面，std 恒 ≈1，对 roll 没有判别力。反过来，`optical_axis · world_down`
> 的**符号**能直接分开"翻转"与"自转"。

前馈位姿失败时：**只用于建云，训练必须用参考位姿**。

### R7. 单变量归因

**规则**：任何归因之前先做单变量对照矩阵；引用任何数字前**确认它有对应的输出行**
（中断的臂只有过程量）。成本约一小时一次训练，收益是省掉一条错误结论。

**跨数据集/跨臂出现矛盾时优先查那个矛盾**——它是唯一能打破
"本数据集内部自洽的错误模型"的力量。

### R8. 诊断量不是判据

一个量若**同时随被测缺陷之外的因子变化**，它就不能当阈值。

| 量 | 它实际反映 | 触发条件 |
|---|---|---|
| `footprint` | 采样比例（随 `max_init_points` 变） | 只在 `< 0.5 px`（`radius_clip` 会丢）或 `nan`（gauge 故障）时看 |
| `scene_scale` | 归一化后的世界尺度 | 判据是**各臂互相接近**，不是 `≈1` |
| 训练 loss | 训练视角的拟合度 | 训练健康度信号，**不是**质量信号（见 R1） |
| 深度 `p99/p1` | 场景自身的起伏 | 正下视的**平坦地面本就给常数 z**，不是近常数场 |
| 高斯数 | 稠密化在追什么 | 初值合理时应温和增长；暴涨 = 在拟合噪声 |

---

## 3. 五条生成判据的原则（遇到没见过的数据集时用）

§2 是已知失效模式的封存；这一节是**下次出现新失效模式时**的推导方法。

1. **分离测量框架与被测对象。** 分辨率、gauge、train/val 划分、位姿源、
   初值点数、loss 权重组——这些一变，PSNR 就不可比。报数必须带全条件，
   跨条件比较无意义。

2. **自洽的错误对定义自洽的指标不可见。** 指标若由同一批数据在同一假设下
   算出，它就看不见这个假设本身错了。**每个门禁都必须引入一个独立来源**
   （外部公制参照、GT、另一套标定、LiDAR、另一条航线的重访）。

3. **用与被测故障正交的信号检测它。** 位置残差 ⊥ 旋转；训练 loss ⊥ K；
   `scene_scale` ⊥ 深度质量；点数 ⊥ 覆盖。选错了信号，故障率是零检出。

4. **一次只改一个变量。** 两个同时变的对照不能归因，无论结果多"合理"。

5. **默认值编码了另一类场景的假设。** 上游默认（分辨率、refine 窗口、
   阈值、`decay_means`）都为物体级/小场景标定。换到航拍大场景时，
   先假设它们全错，逐个验证。

---

## 4. 默认配置（改动前先读 §2）

```yaml
data.init_points:           depth         # DGI；稀疏点仅在无深度且可靠时
data.dgi_stride:            按内存预算定   # total × 24 B < RAM
train.lr.means_per_spacing: 0.01          # 唯一 gauge 依赖的 LR
train.lr.decay_means:       false
train.spatial_lr_scale:     1.0
train.pose_opt:             false         # 默认为真=负收益；开启条件见 checklist 阶段 D5
density.grow_grad2d:        0.0002
density.grow_scale3d:       0.003
density.prune_scale3d:      0.1           # 必须与 scene_scale 配对
density.refine_start_iter:  500
density.refine_stop_iter:   = max_steps   # 否则 7k 预算下从不停
density.reset_every:        3000
loss.dist_weight:           0.1 @ 3000
loss.normal_weight:         0.05 @ 2000
loss.ssim_lambda:           0.2
data.depth.enabled:         false         # 混合 gauge 默认关
```

**排错顺序：`means` LR → 稠密化阈值，不能反**（坏 LR 下换阈值只是噪声）。
**±0.1 dB 以内不算显著**（单 seed 噪声带）。

---

## 5. 环境事实

| 项 | 值 |
|---|---|
| python | `~/.venv/3DGen/bin/python`（torch 2.15.0+cu134）；裸 `python` 无 torch |
| GPU | RTX PRO 6000 Blackwell 95 GB；主机 RAM 62 GB |
| Scal3R | `~/Github/Scal3R`；**必须直接调 `scal3r.pipelines.backend`**——`scal3r.run` 不转发 `--state_device`/`--state_dtype` |
| Scal3R 显存 | 随**总帧数**增长，不是 block 数；95 GB 卡单次 **≤1200 帧** |
| 数据集根 | `/media/aic/workspace1/Datasets/` |
| 实验记录 | git 外：`/home/aic/dataset_repro/`（`build_bundle.py` 混合 gauge 构造 + 内参门控） |
| 图像格式 | 读入前先审计通道数：4 通道 PNG 会让前馈崩 |

---

## 6. 写代码时的约定

- `surfel/` 与上游 `gsplat/` 平级，不侵入上游 tree
- 混合 gauge **不要**把原始前馈深度直接喂 `parse_feedforward`：先把尺度
  逐帧乘进深度值再写 bundle（详见 manual §2.2）
- 可复用的判据放进 `surfel/`（带测试），不要只留在 git 外的脚本里——
  脚本里的判据不会被回归测试保护
- 任何"看起来能跑但结果不对"的新 bug：先写单变量对照验证归因，再改文档/参数
- 文档里撤回的结论要留**撤回声明**，不要直接删
