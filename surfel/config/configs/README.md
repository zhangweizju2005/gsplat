# Garden 三模式配方（recipes）

对应外部 team 的 Garden 实验系列。每份 YAML 的头部注释记录了该模式的实测数字、
构造规则和已知陷阱；这里做横向对照与选用指引。

**配方是首选入口。** 一个配方是一份完整的 YAML，钉住某条实测臂用过的每一个值，
包括 profile 不设的那些。不要用 `--profile` 加一串 `--set` 去拼：
那些 flag 只会留在 shell history 里，而 run 会静默地不再匹配它声称复现的臂。

```bash
python -m surfel.train.run --list-recipes                 # 列出可用配方
python -m surfel.train.run --recipe garden_3_scal3r_dgi_camopt            # 复现
python -m surfel.train.run --recipe garden_1_sfm_sparse --dry-run         # 只校验
python -m surfel.train.run --recipe garden_3_scal3r_dgi_camopt \
    --set train.pose_opt_accum=1        # 在配方上做单变量实验
```

`--recipe` 接受名字或 `.yaml` 路径；与 `--config` 是同一层，同时给会被拒绝。
配方里的 `profile:` 键会**作为底层真正应用**，YAML 自身的键覆盖它。

| 配方 | 模式 | `pose_opt` | gauge | 实测 val PSNR | 能否 CLI 直跑 |
|---|---|---|---|---|---|
| `garden_1_sfm_sparse` | SfM pose + sparse points | off | extent | — | 是 |
| `garden_2_sfm_dgi_nocamopt` | SfM pose + DGI(Scal3R depth) | off | extent | **25.644** | **否**（须 harness） |
| `garden_3_scal3r_dgi_camopt` | Scal3R pose + DGI(Scal3R depth) | on | depth_p99 | 20.444（frozen） | 是 |
| `matrixcity_gtpose_s3rdepth` | **GT pose + DGI(Scal3R depth)** | off | depth_p99 | **28.062** | 是（需先跑 `build_bundle.py`） |

### MatrixCity 配方的两条特别说明

1. **它是「内参必须交叉验证」的实证**：同一份 Scal3R 深度，用前馈自报的 K
   只有 22.823 dB，换成参考 K 后 **28.062 dB** —— 差 5.24 dB。详见
   `docs/LARGE_SCENE_REPRO_MANUAL.zh.md` §2.2.1。

2. **它不经过 `parse_feedforward` 的"原始前馈深度"陷阱**：`sim.s` 已在构建
   bundle 时逐帧乘进深度值，所以该 parser 的"同 gauge"假设成立。这与
   `garden_2` 必须走 harness 的情形不同（见下 §2）。

## 1. 三者是什么关系

- **配方 2 是上界**：COLMAP 位姿（准确）+ Scal3R 深度（稠密）。25.644。
- **3 是真实管线**：位姿与深度同源自洽，但位姿有 0.39% span / 0.38° 误差。
  基线只有 20.444，**5.2 dB 的差距全部来自位姿误差本身**。
- **1 是纯 SfM 对照**：无深度参与，initial 云只有 138k 稀疏点。

配方 3 + cameraopt 的目的就是把 20.444 往上拉；实测回收 1.0 dB（19.4%），
到 ~21.4 触顶。剩余差距需要改输入源（把残差压到 ~1e-3 以下），不是调位姿旋钮。

## 2. 两个必须知道的限制

### 配方 2 不能被 CLI 表达

混合 gauge（深度来自 A 源、位姿来自 B 源）**必须**走
`scripts/repro_garden_doc13.py::build_scene(pose_source="colmap")` 的显式构造。
仓库文档 `docs/GARDEN_EXPERIMENTS.zh.md` §0.1 已写死原因：`parse_feedforward`
假设 bundle 内深度与位姿同 gauge，只乘归一化因子、从不乘 `sim.s`。
把"Scal3R 深度 + COLMAP 位姿"喂给它，DGI 点云会被压 `sim.s` 倍（实测比值 5.57），
且**不报错**。该配方因此是参数记录，不是可独立运行的复现单元。

### 配方 3 现已是完整定稿配置

台账 §12.1 定稿的 cameraopt 需要四件事，配方与代码现在都实现了：

| 旋钮 | 值 | 作用 |
|---|---|---|
| `pose_opt_lr` | 1e-3 | 起点；trainer 再乘 `sqrt(batch)` |
| `pose_opt_lr_final` | 1e-5 | 指数衰减终点（20× 提高补偿累积变慢） |
| `pose_opt_horizon` | 7000 | **绝对**步数，之后保持；绝不随 `max_steps` 拉伸 |
| `pose_opt_accum` | 25 | 位姿梯度累积，n/p 0.081→0.401，税 2.62→0.65 dB |
| `pose_opt_reg` | 1e-6 | Adam weight_decay；实测非关键（reg=0 无差别） |

`pose_opt_horizon` 必须是绝对值是一个**实测教训**，不是风格选择：
把 100× 衰减摊满 30k 会让 lr 在 5k–20k 长期停在 2e-5..5e-5 的游走区，
震荡回归（n/p 0.059）、train 过拟合（28.09）而 val 不涨；固定 7k 地平线
则保住动力学（残差 2.05e-3、rot 0.131°，均为历史最优）。

## 3. 选型建议

| 你想回答的问题 | 用哪个 |
|---|---|
| 深度是否值得引入 | 1 vs 2 |
| 位姿误差值多少 dB | 2 vs 3（同深度源） |
| cameraopt 能否救前馈位姿 | 3（完整配方） |
| 上界在哪 | 2 |

## 4. 评估口径（三份共用）

只能报 `val@transplant`：把最近邻训练帧的位姿 delta 右乘到 val 帧。
`val@raw` 一律无效 —— val 帧没有 delta，位姿一移动几何就失配，读数随位姿
单调下降。历史上"CameraOpt 有害/单调负收益"就是该口径的伪影
（同一批 delta：val@raw 19.700 vs val@tr 21.229，差 1.53 dB）。

checkpoint 现在存 `pose_deltas`，`--eval-only` 可以据此做移植评估；
以前只能在训练进程内跑该口径，CLI 报的是无效的 `val@raw`。

另外 `train@corr` 对正确性是盲的（`corr(Δloss, ΔGT) ≈ 0.003`），
只能看训练健康度，不能用来判优劣。

## 5. 换 Scal3R run 时必须重测的三个常数

`sim.s`、`f_depth`、Sim(3) 残差都是 **per-Scal3R-run** 的。
实测跨 run 差 +8.2% / 0.6% / 0.3%→0.51%。配方 2 的构造直接依赖前两个。
