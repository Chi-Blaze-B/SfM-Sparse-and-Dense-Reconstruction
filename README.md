<h1 align="center"><strong>SfM Sparse &amp; Dense Reconstruction</strong></h1>

<p align="center">
  <!-- 项目 -->
  <img src="https://img.shields.io/badge/🌟_SfM_Reconstruction-Sparse_%26_Dense-FF6F00?style=flat-square&logo=github&logoColor=white" alt="Project">
  <br><br>
  <!-- 核心依赖 -->
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <br><br>
  <img src="https://img.shields.io/badge/NumPy-1.24.0%2B-4DABCF?style=flat-square&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/SciPy-1.10.0%2B-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy">
  <img src="https://img.shields.io/badge/scikit--learn-1.3.0%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/OpenCV-headless_%7C_4.8.0%2B-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/PySide6-6.5.0%2B-41CD52?style=flat-square&logo=qt&logoColor=white" alt="PySide6">
  <img src="https://img.shields.io/badge/Matplotlib-3.7.0%2B-11557C?style=flat-square&logo=matplotlib&logoColor=white" alt="Matplotlib">
  <img src="https://img.shields.io/badge/psutil-5.9.0%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="psutil">
  <img src="https://img.shields.io/badge/joblib-1.3.0%2B-FFB000?style=flat-square" alt="joblib">
  <img src="https://img.shields.io/badge/pyceres-2.6.0%2B-00A98F?style=flat-square" alt="pyceres">
  <br><br>
  <!-- 核心功能 -->
  <img src="https://img.shields.io/badge/GUI-PySide6-41CD52?style=flat-square&logo=qt&logoColor=white" alt="GUI">
  <img src="https://img.shields.io/badge/SfM-ORB_%7C_SIFT_%7C_RootSIFT-00A98F?style=flat-square" alt="SfM">
  <img src="https://img.shields.io/badge/MVS-SGBM-FF4500?style=flat-square" alt="MVS">
  <br><br>
  <!-- 兼容性与许可证 -->
  <img src="https://img.shields.io/badge/Platform-Windows_%7C_Linux_%7C_macOS-0078D4?style=flat-square&logo=windows&logoColor=white" alt="Platform">
  <img src="https://img.shields.io/badge/License-Apache_2.0-1E90FF?style=flat-square&logo=apache&logoColor=white" alt="License">
  <br><br>
  <!-- 社区动态 -->
  <a href="https://github.com/Chi-Blaze-B/SfM-Sparse-and-Dense-Reconstruction/stargazers">
    <img src="https://img.shields.io/github/stars/Chi-Blaze-B/SfM-Sparse-and-Dense-Reconstruction?style=flat-square&color=yellow&logo=github" alt="Stars">
  </a>
  <a href="https://github.com/Chi-Blaze-B/SfM-Sparse-and-Dense-Reconstruction/network/members">
    <img src="https://img.shields.io/github/forks/Chi-Blaze-B/SfM-Sparse-and-Dense-Reconstruction?style=flat-square&color=blue&logo=github" alt="Forks">
  </a>
  <a href="https://github.com/Chi-Blaze-B/SfM-Sparse-and-Dense-Reconstruction/issues">
    <img src="https://img.shields.io/github/issues/Chi-Blaze-B/SfM-Sparse-and-Dense-Reconstruction?style=flat-square&color=red&logo=github" alt="Issues">
  </a>
  <a href="https://github.com/Chi-Blaze-B/SfM-Sparse-and-Dense-Reconstruction/commits">
    <img src="https://img.shields.io/github/last-commit/Chi-Blaze-B/SfM-Sparse-and-Dense-Reconstruction?style=flat-square&color=green&logo=github" alt="Last Commit">
  </a>
</p>

把一段视频或一个图片集目录，变成稀疏点云或稀疏 + 稠密点云。输入原始素材，输出可直接用 MeshLab / CloudCompare 浏览的模型。

**纯 Python + OpenCV，自带增量式 SfM 与 SGBM 稠密重建，不依赖 COLMAP 等外部二进制，不需要 GPU、PyTorch 或 CUDA。**

---

## ✨ 特性

- **自研增量式 SfM**：ORB / SIFT / RootSIFT 特征，自动选择最佳初始帧对，逐帧注册并做局部与全局光束法平差；支持回环检测与位姿图优化。
- **稠密重建**：相邻帧对 SGBM 立体匹配 + 深度过滤 + 体素降采样，输出带 RGB 的点云。
- **智能采样**：均匀 / 光流驱动 / 两阶段三种抽帧策略，避免冗余帧。
- **断点续跑**：已完成的抽帧 / 位姿阶段可整体复用；稠密帧对支持逐对续跑。抽帧或位姿阶段一旦中断，该阶段需从头重算。
- **暗色 GUI**：轨迹与点云可视化、帧预览、日志输出，主要重建开关可在界面调整。
- **无 GPU 依赖**：纯 CPU 即可跑完稀疏与稠密全流程。

---

## 📦 安装

- 推荐 Python 3.11（64 位 Windows），无 GPU 要求；预编译加速模块对应 CPython 3.11 / win-amd64，其他环境自动回退纯 Python。
- OpenCV 必须用 `headless` 版本，避免与 GUI 的 Qt 库冲突。

```bash
conda create -n sfm python=3.11
conda activate sfm
pip install -r requirements.txt

# 或手动安装
pip install numpy scipy opencv-python-headless scikit-learn joblib pyceres PySide6 matplotlib "psutil>=5.9.0"
```

| 库 | 用途 |
|---|---|
| numpy / scipy | 矩阵运算、点云、位姿与空间近邻查询 |
| opencv-python-headless | 抽帧、特征、匹配、光流、PnP、SGBM |
| scikit-learn | 回环词袋聚类 |
| joblib | 特征提取多进程 |
| pyceres | 光束法平差与位姿图优化 |
| PySide6 / matplotlib | GUI 与可视化（仅 GUI 需要） |
| Pillow | 读取 EXIF 焦距（matplotlib 已依赖） |
| psutil | CPU 亲和性与硬件探测 |

> CLI 不会导入 PySide6 / matplotlib，但仍会通过 `poses.py` 顶层导入 scikit-learn / joblib / pyceres，因此这些依赖即使不用对应功能也必须安装。

<details>
<summary><b>可选：预编译加速模块（点此展开）</b></summary>

仓库自带 `sfm_accel.pyd`（CPython 3.11 / win-amd64），无需 Cython 和编译器。环境不匹配时自动回退纯 Python，**结果完全一致**，只是慢约 1/3。
- 确认是否启用：启动日志中的 `[加速] Cython 内核: 已启用`
- 关闭：CLI 加 `--no-accel`，或 GUI「性能 → 启用 Cython 加速」取消勾选（结果一致，慢约 1/3）
- 自行重编：`pip install cython && python build_accel.py`（需 gcc / MinGW-w64）
</details>

---
装好后直接运行：

```bash
# 视频 → 稀疏点云
python cli.py --video input.mp4 --output-dir ./sfm_output

# 稀疏 + 稠密
python cli.py --video input.mp4 --output-dir ./sfm_output --mode dense
```

结果在 `./sfm_output/sparse_points.ply`；图片集输入把 `--video` 换成 `--image-dir ./images`。

---

## 🖥️ 使用方式


### 图形界面（GUI）

```bash
python gui.py
```

- 视频 / 图片集输入切换，输出目录与工作目录选择
- 运行模式（稀疏 / 稀疏 + 稠密）、采样策略、帧率、缩放、帧数范围
- 特征描述子、初始焦距猜测、回环 / PGO / 全局匹配开关
- 内参来源：自动（默认勾选「初始焦距猜测」时用 1.0×长边，约 53° FOV，会覆盖 EXIF；取消勾选后图片优先读 EXIF 的 35mm 等效焦距，无 EXIF 则用 1.2×长边启发）或手动指定相机矩阵（可同时给畸变系数；只给畸变系数会被忽略并回退自动）
- 自标定与残余 k1 迭代、位姿校验阈值、旋转约束权重、PnP 失败探针（只读诊断）
- 稠密参数（仅 dense 模式可见）、帧缓存上限、Cython 加速、BA 线程数、特征提取并行度
- 帧缩略图预览、轨迹与点云俯视图、日志输出、中断保存

> **默认值差异**：CLI 默认 `sparse` / `orb`，回环与 PGO 默认开启，全局匹配与焦距猜测默认关闭；视频缩放默认 0.5，图片集默认 1.0。GUI 默认「稀疏重建」/「ORB」，回环、PGO、焦距猜测默认开启，全局匹配默认关闭；**画面缩放随输入类型切换：视频 0.5、图片集 1.0**（图片集 1.0 时直接引用原图，不写 `workdir/frames/`）。两边帧缓存上限均为 1500 MiB；Cython 加速默认开启，BA 线程数默认 1，特征提取并行度默认自动，PnP 探针默认关闭。

### 命令行（CLI）

```bash
# 稀疏 + 稠密
python cli.py --video input.mp4 --mode dense

# 图片集输入
python cli.py --image-dir ./images --output-dir ./sfm_output

# 图片集 + 已知标定（OpenCV 4/5/8 值畸变，或 COLMAP 12 值 THIN_PRISM_FISHEYE）
python cli.py --image-dir scene/images --camera-matrix K.npy --dist-coeffs dist.npy

# 低纹理 / 弱光：SIFT + 全局匹配
python cli.py --video input.mp4 --feature-type sift --enable-global-matching

# 短序列 / 纯前向：关回环与 PGO，速度优先
python cli.py --video input.mp4 --no-loop --no-pgo
```

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--video` / `--image-dir` | 输入视频或图片集目录（二选一） | 必填其一 |
| `--output-dir` | 输出目录 | `./sfm_output` |
| `--workdir` | 工作 / 缓存目录 | `./workdir` |
| `--mode` | `sparse` / `dense` | `sparse` |
| `--sampling-mode` | `uniform` / `smart` / `two-stage`（仅视频） | `uniform` |
| `--fps` | 采样帧率（仅视频） | `15.0` |
| `--scale` | 画面缩放 `0<scale≤1`；会改变帧分辨率，已给的内参不会自动跟随缩放 | 视频 `0.5`，图片集 `1.0` |
| `--min-frames` / `--max-frames` | 帧数范围；图片集下 `max-frames` 为 0 表示全部 | 视频 `30` / `200`，图片集 `2` / `0` |
| `--camera-matrix` | 3×3 内参 `.npy`；须对应当前处理后的帧分辨率 | 无 |
| `--dist-coeffs` | 畸变系数 `.npy`；4/5/8 值走 OpenCV，12 值走 COLMAP THIN_PRISM_FISHEYE（前 4 个值须与内参一致）；**给畸变系数时必须同时给 `--camera-matrix`**，只给畸变系数会直接报错退出 | 无 |
| `--feature-type` | `orb` / `sift` / `rootsift` | `orb` |
| `--use-focal-guess` | 用 1.0×长边作初始焦距（约 53° FOV），覆盖 EXIF | 关闭 |
| `--no-loop` | 关闭回环检测 | 开启 |
| `--no-pgo` | 关闭位姿图优化 | 开启 |
| `--enable-global-matching` | 启用全局词袋检索匹配，更稳但更慢 | 关闭 |
| `--no-self-calibrate` | 关闭无标定输入时的径向畸变自标定 | 开启 |
| `--self-calib-iter` | 仅在自动自标定进入第二遍时生效：再估一次残余 k1，显著时跑第三遍（中心可能改善、旋转可能变差，+22% 耗时） | 关闭 |
| `--rot-edge-weight` | 最终 BA 中两视图旋转约束权重；0 关闭 | `100` |
| `--pose-outlier-deg` | 位姿校验阈值（与邻居的相对旋转偏差）；0 关闭 | `12` |
| `--ba-threads` | Ceres 求解线程数；Python 回调下单线程最快，>1 更慢且结果可能不同 | `1` |
| `--feat-workers` | 特征提取并行进程数；0 按物理核与可用内存自动 | `0` |
| `--no-accel` | 关闭 Cython 加速内核，全部走纯 Python（结果一致，慢约 1/3） | 关闭（加速默认开启） |
| `--pnp-probe` | PnP 失败帧只读诊断探针（`[pnp-probe]` 日志，不改变结果） | 关闭 |
| `--dense-downscale` | 稠密帧降采样倍数 | `2` |
| `--dense-max-pairs` | 稠密最多处理帧对数 | `60` |
| `--dense-voxel-ratio` | 稠密体素大小 / 场景尺度 | `0.005` |
| `--dense-min-views` | 稠密融合所需最少帧对数；2 可去重但更稀疏 | `1` |
| `--frame-cache-mb` | 帧图像内存缓存上限（MiB）；0 禁用 | `1500` |
| `--reuse-dir` | 复用该目录的中间产物，只补缺失步骤；给出时优先并取代 `--workdir` | 无 |

**图片集模式约定**

- 图片按**文件名自然排序**（`DSC_2` 在 `DSC_10` 之前）。
- 顶层没有图片时自动递归子目录，可直接指向 ETH3D 的 `<scene>` 或 `<scene>/images`。
- CLI 图片集模式 `--scale 1.0`（默认）直接引用原图，不复制、不写缩放帧；`<1` 时才缩放并写入 `workdir/frames/`。导入阶段不解码图片，但 CLI 会读首帧确认分辨率，后续特征提取照常读取原图。
- 图片集模式下 `--sampling-mode` / `--fps` / `--min-frames` 不生效；`--max-frames > 0` 表示均匀抽取该数量。
- **内参必须对应当前处理后的帧分辨率**：`--scale<1` 只缩放帧、不缩放 `--camera-matrix`。图片集请保持 `--scale 1.0`（默认）；视频默认 `0.5`，需按缩放比例同步缩放 `fx/fy/cx/cy`，或改用 `--scale 1.0`（`--dist-coeffs` 无量纲，不受影响）。CLI 与 GUI 都会用主点反推内参对应的分辨率，与实际帧尺寸不符时打印警告，但不会中止运行。

**焦距与内参来源**（优先级从高到低）

| 来源 | 何时生效 | 说明 |
|---|---|---|
| `--camera-matrix`（有畸变时同时给 `--dist-coeffs`） | 至少给出相机矩阵；给畸变系数时必须同时给矩阵 | 最好，且省掉自标定的第二遍；只给 `--dist-coeffs` 会报错 |
| `--use-focal-guess` | 显式要求 | 1.0×长边，约 53° FOV，会覆盖 EXIF |
| 图片 EXIF 的 35mm 等效焦距 | 默认，图片带 EXIF 时 | 在 south-building 数据集上实测焦距误差约 −3% |
| 内置启发（1.2×长边） | 无 EXIF（视频抽帧 / 截图） | 约 41mm 等效，仅作兜底 |

> **有标定一定要给**：相机模型（尤其径向畸变 k1）对轨迹精度的影响大于任何其他参数，前提是内参对应当前处理分辨率。只给 `--camera-matrix` 可以（按无畸变处理）；**若给 `--dist-coeffs`，必须同时给 `--camera-matrix`**，否则 CLI 直接报错退出。

**径向畸变自标定**：完全没有内参输入时，会自动估计 k1；若估计显著且注册帧足够多，会用去畸变后的特征重跑一遍，代价是耗时约翻倍。

GUI 手动内参模式若只给畸变系数，会丢弃它并回退自动内参。两侧都不会再产生稀疏按针孔、稠密按畸变校正的模型不一致。

`--self-calib-iter` 只在「完全没有内参输入、自动自标定进入第二遍」这条路径上生效；显式提供内参或加 `--no-self-calibrate` 时无效（CLI 不提示）。它再估一次残余 k1，显著时以合成 k1 重跑第三遍：中心 / 环形误差可能改善（实测中心中位 16.66%→9.01%），但会放大相邻帧相对旋转、累积成约 12° 全局漂移（实测旋转中位 2.13°→11.97°），耗时约 +22%，默认关闭。

---

## 📋 输入数据要求

| 维度 | 建议 |
|---|---|
| 视角数 | 稀疏 ≥ 30 帧（推荐 50–60）；稀疏 + 稠密 ≥ 60 帧（推荐 100–200） |
| 帧间重叠 | 相邻帧像素重叠 ≥ 70%；`--fps` 过高会引入冗余帧、拖慢 SfM |
| 分辨率 | 特征匹配 ≥ 480p；稠密对分辨率更敏感 |
| 曝光 / 白平衡 | 建议锁定；自动跳变会干扰匹配与 BA |
| 环绕度 | 单面可见只能重建单面；360° 建议每 ~30° 一个机位 |
| 场景 | 需为静态场景；反射 / 镜面表面重建效果差 |

---

## 🎯 特征描述子选择

| 特征 | 命令 | 适用场景 |
|---|---|---|
| ORB（默认） | `--feature-type orb` | 纹理丰富，速度最快 |
| SIFT | `--feature-type sift` | 纹理不足或短序列，更稳健但慢 |
| RootSIFT | `--feature-type rootsift` | 对曝光变化更鲁棒；**阈值未在新管线标定，暂无优势数据** |

- 不确定时先用默认 ORB；低纹理 / 室内弱光优先 SIFT。
- 匹配困难、回环易误检：SIFT + `--enable-global-matching`。

---

## 🌐 全局匹配

`--enable-global-matching` 会在相邻帧之外，从历史关键帧中检索共视候选做匹配，提升宽基线、长序列与回环场景的稳定性。

> 该功能复用回环的词袋：关闭回环后不会生效（GUI 中会自动置灰）。词袋需累计 15 个关键帧才开始训练，短序列上可能全程不触发。日志出现 `[global] 全局匹配开始生效` 才表示真正启用。

| 场景 | 建议 |
|---|---|
| 短序列（< 60 帧）、纯前向拍摄 | 关闭（默认），速度优先 |
| 长序列（≥ 200 帧）或大回环 | 开启 |
| 低纹理 / 匹配数偏低 | 开启，并配合 SIFT |

---

## 🧠 稠密重建参数建议

| 参数 | 作用 | 建议 |
|---|---|---|
| `--dense-downscale` | 帧降采样倍数 | 1 = 精度最高，2 = 平衡，4 = 极快 |
| `--dense-max-pairs` | 最多处理帧对数 | 60–120；越多覆盖越高，耗时线性增长 |
| `--dense-voxel-ratio` | 体素大小 / 场景尺度 | 0.003–0.01；越小越密也越慢 |
| `--dense-min-views` | 体素至少被多少个帧对命中才保留 | 默认 1；2 可去掉重复点 |

- 稠密基于相邻帧对，视差不足时深度不准；纯前向拍摄效果有限，建议环绕拍摄。
- 有关键帧且数量 ≥ 2 时只用关键帧相邻对，否则用全部相邻帧对；超过 `max_pairs` 时均匀截断。

---

## 💾 缓存复用与断点续跑

```bash
python cli.py --video input.mp4 --reuse-dir ./workdir
```

工作目录内容：

| 文件 / 目录 | 内容 |
|---|---|
| `frame_paths.txt` | 帧路径列表 |
| `frame_meta.json` | 抽帧参数，用于判断缓存是否失效 |
| `intrinsics.npy` / `poses.npy` / `sparse_points.npy` | 内参、位姿、稀疏点云 |
| `sfm_meta.json` | 关键帧 / 回环 / 帧状态 / 畸变系数 / 位姿参数 |
| `frames/` | 抽帧结果 |
| `dense_pairs/` | 稠密帧对缓存与指纹 |

- **稀疏阶段**：`frame_paths.txt` 存在且其中每个帧路径仍存在才复用；图片集 `scale=1.0` 时路径直接指向原图，不会创建 `frames/`。`intrinsics` + `poses` + `sparse_points` 齐全则跳过位姿估计。抽帧参数变化会自动作废下游缓存。
- **稠密阶段**：正常完成不写帧对缓存（仍写出 `dense_points.ply`）；用户中断（Ctrl+C / 停止按钮）时批量落盘。下次启动跳过已完成帧对，只补缺失的。若要重算失败帧对，删除 `dense_pairs/` 或修改参与指纹的参数。
- 稠密模式开始时会先删除输出目录中旧的 `dense_points.ply`；中断或失败时不会留下新的 `dense_points.ply`（只保留缓存）。CLI 退出码：用户中断为 **130**，其他稠密失败（含 `dense.py` 无法导入）为 **2**；稀疏结果仍会正常导出，`sfm_report.json` 的 `num_dense_points` 在中断 / 失败时为 0。
- 参数指纹覆盖降采样、视差范围、块大小、场景尺度、帧数、首末帧 mtime 与内参 / 位姿内容哈希；后处理参数（体素比例、融合最小帧对数、离群点、点数上限）不参与指纹。
- 抽帧 / 位姿阶段没有增量落盘，Ctrl+C 会丢弃该阶段已算的全部工作；`kill -9` 或断电还会丢失内存中未落盘的稠密帧对。

### 输出文件

| 文件 | sparse | dense | 说明 |
|---|:---:|:---:|---|
| `sparse_points.ply` | ✓ | ✓ | 仅 XYZ，无 RGB |
| `dense_points.ply` | — | 成功完成时 | XYZ + RGB；稠密开始时会删除旧文件，中断 / 失败不生成 |
| `cameras.txt` | ✓ | ✓ | 每行 `frame_index tx ty tz qx qy qz qw`，无效帧整行跳过 |
| `intrinsics.json` | ✓ | ✓ | 内参 |
| `sfm_report.json` | ✓ | ✓ | 统计报告（帧覆盖明细、未注册清单、重投影分位） |

---

## ⚙️ 常用组合

| 场景 | 推荐参数 |
|---|---|
| 快速预览 | `--scale 0.5 --max-frames 60 --no-loop --no-pgo` |
| 高质量稠密 | `--mode dense --dense-downscale 1 --dense-max-pairs 120 --dense-voxel-ratio 0.003` |
| 长序列 / 大回环 | `--sampling-mode two-stage --enable-global-matching` |
| 低纹理 / 室内 | `--feature-type sift --enable-global-matching` |
| 内存吃紧 | `--scale 0.25 --frame-cache-mb 0` |

---

## 📝 注意事项与限制

- 通常 100–200 帧效果较好；长序列建议两阶段采样，避免冗余帧。
- 动态场景 / 运动物体会产生重影；反射 / 镜面表面重建不理想；SGBM 视差范围有限，超远距离深度会截断。
- 初始化自动选最佳帧对，不固定第 0 帧；`keyframes[0]` 不一定为 0。
- 关键帧过多时会移除共视度过高的旧关键帧以控制 PGO 规模，其观测仍参与 BA。
- 无效帧（LOST / INVALID）在 `poses.npy` 中以 NaN 行表示，下游自动跳过。
- 性能参考（评测配置：south-building 128 张，长边 1600，SIFT，全局匹配开启，焦距取 EXIF）：稀疏约 22–26 分钟（默认两遍自标定；实测 22.6 分钟，注册 104/128）；`--no-self-calibrate` 单遍约 10 分钟（估计值，无 128 张完整实测记录）。实际随硬件、分辨率与内存变化。
- 启动时把 CPU 亲和性设为全部逻辑核心，纯 CPU 运行；实际并行度按阶段自适应：特征提取按物理核与可用内存决定 worker 数（可用 `--feat-workers` 覆盖），BA 默认单线程（`--ba-threads 1`）。
- 纯旋转或平移不足（例如三脚架原地转）会因找不到满足视差的初始帧对而初始化失败，CLI 以退出码 1 结束且不产出点云；需要素材有足够平移。
- 默认配置下 PGO 可能因位姿发散门限被整段放弃（默认配置下两遍均放弃），此时回环不改变最终位姿；不依赖回环时可加 `--no-pgo` 跳过。

---

## 📄 许可证

Apache-2.0，欢迎自由使用和修改。

仓库自带的预编译 `sfm_accel.pyd` 由同目录 `sfm_accel.pyx` 编译产生，适用同样许可；它只依赖 Windows 自带的 UCRT，不附带 GPL 运行时库。

## 🙏 致谢

OpenCV、SciPy、NumPy、scikit-learn、PySide6、matplotlib 等优秀开源库。

如有问题，欢迎提 Issue 或 PR。Happy Reconstructing!
