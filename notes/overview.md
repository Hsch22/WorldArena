# WorldArena Benchmark 测评说明

## 1. 总览

WorldArena: A Unified Benchmark for Evaluating Perception and Functional Utility of Embodied World Models 是一个面向具身世界模型的统一测评框架。

这里的“具身世界模型”主要指能生成机器人操作场景视频，或能把机器人操作场景作为内部世界表征来辅助动作规划的模型。代码中主要围绕 RobotWin/桌面机器人操作场景展开，例如机械臂接触、抓取、推动、点击、调整物体等任务。

这个 benchmark 不是只看单帧画质，而是同时测两类能力：

- Perception / Video Quality：模型生成的视频是否真实、稳定、符合文本和物理直觉。
- Functional Utility / Embodied Task：世界模型是否能作为下游机器人任务的数据引擎或动作规划器，产生可用于机器人执行的动作序列。

从代码结构看，仓库分成两个主要模块：

- `video_quality/`：评估生成视频质量。包含自动指标、VLM 裁判、JEPA/JEDi 相似度、结果聚合脚本。
- `embodied_task/`：评估具身任务功能。基于 Wan2.2-TI2V 视频模型特征训练动作预测 policy，并在 RobotWin 风格数据上生成动作标注。

README 中提到 WorldArena 关注三个层面：

- 视频感知质量：通过多种自动指标和 VLM 指标评价视频本身。
- 具身任务功能：评价世界模型作为 synthetic data engine、policy evaluator、action planner 的能力。
- 人类评价和 EWMScore：README 中提到有 overall quality、physics adherence、instruction following、head-to-head win rate 和综合 EWMScore；但当前仓库代码主要实现的是自动视频指标、VLM 裁判、JEPA 相似度和 embodied action planning 流程，未看到完整的人类评测执行代码或 EWMScore 公式实现。

## 2. 整体测评流程

### 2.1 视频质量测评流程

视频质量测评入口主要在：

- `video_quality/run_evaluation.sh`
- `video_quality/run_action_following.sh`
- `video_quality/run_VLM_judge.sh`
- `video_quality/run_evaluation_JEPA.sh`
- `video_quality/evaluate.py`
- `video_quality/WorldArena/__init__.py`

输入数据通常包括：

- 生成视频目录：例如 `modelname_test/`，里面放生成的 `.mp4`。
- `summary.json`：每条样本包含 `gt_path`、`image`、`prompt` 等信息。
- `config/config.yaml`：配置 GT 路径、生成数据路径、输出路径和各指标所需模型权重。

`summary.json` 的典型结构如下：

```json
[
  {
    "gt_path": "/path/to/gt_video/episode40.mp4",
    "image": "/path/to/gt_frames/episode40.png",
    "prompt": [
      "Lift the narrow-necked bottle using the right arm and hold upright"
    ]
  }
]
```

标准视频指标的流程是：

1. `preprocess_datasets.py` 读取 `summary.json`。
2. 根据 GT 路径解析 task 和 episode id。
3. 把 GT 视频拆帧，写入 `data/gt_dataset/{task}/{episode}/video/frame_*.jpg`。
4. 把生成视频拆帧，写入 `data/generated_dataset/{task}/{episode}/1/video/frame_*.jpg`。
5. `video_resize.py` 把生成帧统一到 640x480。
6. `detection_tracking.py` 用 SAM3 检测 robot arm、end effector、gripper，生成 gripper 轨迹 `traj/traj.npy`。
7. `evaluate.py` 调用 `WorldArenaBenchmark.evaluate()`，按指定 `dimension` 逐项计算指标。
8. 结果写入 `output/generated_results.json`。

Action Following 指标需要额外的视频变体。`preprocess_datasets_diversity.py` 会读取三个生成目录：

- `modelname_test`
- `modelname_test_1`
- `modelname_test_2`

并把它们整理成：

```text
data_action_following/generated_dataset/{task}/{episode}/1/video/
data_action_following/generated_dataset/{task}/{episode}/2/video/
data_action_following/generated_dataset/{task}/{episode}/3/video/
```

这说明 action following 不只是比较一个生成视频和 GT，而是比较同一初始条件下，不同动作 prompt 生成的视频是否表现出足够不同的动作结果。

VLM 裁判流程独立运行：

1. `run_VLM_judge.sh` 激活 `WorldArena_VLM` 环境。
2. `VLM_judge.py` 从每个视频均匀采样 16 帧。
3. 使用 Qwen3-VL 读取视频帧和文本 instruction。
4. 让模型输出 JSON，包含 Interaction_Quality、Perspectivity、Instruction_Following 三项 1-5 分。
5. 代码把分数除以 5，得到 `score_normalized`。

JEPA/JEDi 相似度也独立运行：

1. `run_evaluation_JEPA.sh` 进入 `video_quality/JEDi`。
2. `batch.py` 在真实视频目录和生成视频目录中按 `.mp4` 文件名 stem 匹配成对视频。
3. 每个视频均匀采样 16 帧并 resize 到 224x224。
4. `JEDiMetric` 提取 V-JEPA 特征并计算距离。
5. 代码用 `exp(-0.4 * distance)` 把距离转成相似度，越高越好。

最后，`csv_results/aggregate_results.py` 会把自动指标、VLM 指标和 JEPA 指标汇总到一个 CSV 中。

### 2.2 具身任务测评流程

具身任务部分主要在 `embodied_task/`。它的核心问题是：

给定机器人操作任务的首帧和语言指令，世界模型特征能不能支持一个 policy 预测接下来的机器人动作序列。

代码假设数据集目录类似：

```text
{task}/
  aloha-agilex_clean_50/
    aloha-agilex_clean_50/
      video/
        episode0.mp4
      instructions/
        episode0.json
      states/
        episode0.npy
      actions/
        episode0.npy
```

整体流程是：

1. `scripts/generate_metadata.py` 扫描所有 `episode*.mp4`，统计每个视频的帧数，生成 `robotwin_metadata.json`。
2. `step1_prepare_latent_wan.py` 根据 metadata 构造滑动窗口 chunk。每个 chunk 包含首帧、文本 instruction、states、actions。
3. 预处理阶段调用 Wan2.2-TI2V 的 `TVP_encoder._preprocess_for_i2v()`，把首帧和文本编码成：
   - `z`：首帧 latent。
   - `context`：文本条件 embedding。
   - `context_null`：空文本/负向条件 embedding。
   - `noise`：视频扩散过程中的初始噪声。
   - `actions`：对应窗口内的真实机器人动作。
4. 这些预处理结果保存为 `predata_vidar/episode*_chunk*_vidar.pth`。
5. `step2_train_action_robotwin_wan.py` 读取这些 `.pth`，训练 `VPP_Policy`。
6. `VPP_Policy` 冻结 Wan 视频模型，把中间扩散特征送入 `Video_Former`，再用 `GCDenoiser` 作为动作 diffusion decoder 预测动作序列。
7. `policy_evaluation/wan_single_chunk.py` 加载训练好的动作模型，对每个 chunk 生成预测 actions。
8. 推理输出保存为 JSON，包含：
   - `instruction`
   - `actions`：预测动作
   - `states`：代码中实际保存的是原始动作数组，字段名叫 states
   - `first_frame`：对应首帧路径

因此，`embodied_task/` 测的是功能性：世界模型能否为机器人 action planning / action annotation 提供有用表征，而不是只生成看起来不错的视频。

## 3. 视频感知质量：测哪些能力、如何测

`WorldArenaBenchmark.build_full_dimension_list()` 中定义了默认支持的自动指标：

```text
action_following
trajectory_accuracy
semantic_alignment
depth_accuracy
aesthetic_quality
background_consistency
dynamic_degree
flow_score
photometric_smoothness
motion_smoothness
image_quality
subject_consistency
```

此外代码还支持：

- `psnr`
- `ssim`
- VLM 指标：Interaction Quality、Perspectivity、Instruction Following
- JEPA Similarity

下面按能力维度说明。

### 3.1 Subject Consistency：主体一致性

测什么：

生成视频中的主体是否在时间上保持一致，例如机器人、物体、桌面场景是否稳定，不应每帧改变外观或身份。

如何测：

1. 读取生成视频所有帧。
2. 用 DINO 模型提取每帧图像特征。
3. 对第 t 帧，同时计算：
   - 与上一帧特征的 cosine similarity。
   - 与第一帧特征的 cosine similarity。
4. 两者取平均，得到当前帧的主体一致性。
5. 对整段视频求平均。
6. 代码还用 RAFT 估计 dynamic degree。如果视频几乎不动，则主体一致性会乘以较低的 motion score，避免“完全静止”得到过高分。

分数越高，说明主体越稳定。

### 3.2 Background Consistency：背景一致性

测什么：

生成视频的背景是否稳定、连贯，不应出现桌面、墙面、物体背景频繁闪烁或变形。

如何测：

1. 读取视频帧。
2. 用 CLIP image encoder 提取每帧图像特征。
3. 对每帧计算与上一帧、第一帧的 cosine similarity。
4. 求平均作为背景一致性。
5. 同样使用 RAFT dynamic degree 做静止惩罚。

分数越高，说明背景越稳定。

### 3.3 Image Quality：图像技术质量

测什么：

单帧图像的清晰度、噪声、压缩伪影、整体技术质量。

如何测：

1. 读取每个视频的所有帧。
2. 使用 MUSIQ 模型对每帧打图像质量分。
3. 对一段视频内所有帧求平均。
4. 代码中最后会除以 100，得到归一化尺度。

分数越高，图像质量越好。

### 3.4 Aesthetic Quality：审美质量

测什么：

画面是否有较高的感知审美质量。它更偏向视觉美观程度，而不是任务正确性。

如何测：

1. 使用 CLIP ViT-L/14 提取每帧特征。
2. 使用 LAION aesthetic predictor 的线性头输出 aesthetic score。
3. 代码把 aesthetic score 除以 10。
4. 对视频内帧取平均。

分数越高，审美质量越高。

### 3.5 Dynamic Degree：动态程度

测什么：

视频是否真的有运动，而不是几乎静止。

如何测：

1. 使用 RAFT 计算相邻帧光流。
2. 对光流 magnitude 排序，取 top 5% 像素的平均运动强度。
3. 根据视频尺寸设置阈值。
4. 用 sigmoid 形式把运动强度映射到 0-1。
5. 对所有相邻帧求平均。

分数越高，说明视频运动越明显。

### 3.6 Flow Score：光流运动强度

测什么：

视频整体的平均运动强度。

如何测：

1. 使用 RAFT 对每对相邻帧估计 optical flow。
2. 计算每个像素的 flow magnitude。
3. 对整帧求平均。
4. 对所有相邻帧求平均。

它和 Dynamic Degree 都基于光流，但 Flow Score 更直接反映平均运动幅度。

### 3.7 Photometric Smoothness / Photometric Consistency：光度平滑与一致性

测什么：

连续帧之间的光度变化是否平滑、自洽。它主要检测闪烁、局部跳变、前后帧运动关系不一致等问题。

如何测：

1. 使用 SEA-RAFT 估计相邻帧正向光流 `frame_t -> frame_t+1`。
2. 再估计反向光流 `frame_t+1 -> frame_t`。
3. 做 forward-backward cycle consistency。
4. 计算 End-Point Error，也就是经过正向再反向 warp 后，像素位置回不到原点的误差。
5. 原始 EPE 越小越好；代码中实际使用 `1 / EPE` 作为得分，因此输出分数越高越好。
6. 如果 dynamic degree 太低，也会乘以 motion score 做静止惩罚。

### 3.8 Motion Smoothness：运动平滑度

测什么：

视频中的运动是否时间连续、平滑，不应出现一帧跳跃、卡顿或不合理的中间状态。

如何测：

1. 把视频帧分成偶数帧和奇数帧。
2. 使用 VFIMamba 视频插帧模型，根据相邻偶数帧预测中间帧。
3. 把预测中间帧和真实奇数帧做 SSIM。
4. 同时计算两端帧的 raw difference，避免完全静止导致虚高。
5. 最终分数为 `SSIM * log1p(raw_diff)` 的平均值。

分数越高，说明真实中间帧更容易由前后帧预测出来，运动更平滑。

### 3.9 Depth Accuracy：深度一致性

测什么：

生成视频的 3D 深度结构是否与 GT 视频一致。

如何测：

1. 对生成视频和 GT 视频均匀采样最多 40 帧。
2. 使用 Depth-Anything 模型分别估计生成视频和 GT 视频的深度图。
3. 用中位数做 scale alignment。
4. 计算 AbsRel 误差：

```text
abs(pred_depth - gt_depth) / gt_depth
```

5. 原始误差越小越好。
6. 代码在结果归一化时对 depth_accuracy 做 invert，因此归一化后越高越好。

### 3.10 Trajectory Accuracy：机器人轨迹准确性

测什么：

生成视频中机器人 gripper/end-effector 的运动轨迹是否接近 GT。

如何测：

1. `detection_tracking.py` 用 SAM3 在每帧检测 robot arm、end effector、gripper。
2. 根据检测框中心点的 x 坐标，把目标分成 left gripper 和 right gripper。
3. 把中心点归一化到 `[0, 1]` 坐标，保存为：

```text
traj/traj.npy
```

形状大致为：

```text
[num_frames, 2, 2]
```

其中第二维是左右 gripper，最后一维是 `(x, y)`。

4. `trajectory_accuracy.py` 对缺失轨迹做插值。
5. 选择 GT 中空间位移最大的 gripper 轨迹作为主要评估对象。
6. 使用 FastDTW 计算生成轨迹和 GT 轨迹的动态时间规整距离。
7. 代码返回 `ndtw = 1 / average_dtw_distance`。

分数越高，说明生成视频中机器人末端运动轨迹越接近真实轨迹。

### 3.11 Semantic Alignment：语义对齐

测什么：

生成视频表达的任务语义是否和 GT 视频一致。

如何测：

1. `caption.py` 用 Qwen2.5-VL 分析视频。
2. 对每个视频输出 JSON，包含：
   - `General`：总体描述。
   - `Events`：动作事件序列。
   - `Logical_Constraints`：关键逻辑约束。
   - `Overall_Constraints`：逻辑是否满足。
3. `semantic_alignment.py` 当前主要取 `General` 字段。
4. 使用 CLIP text encoder 分别编码生成视频描述和 GT 视频描述。
5. 计算两个文本 embedding 的 cosine similarity。

分数越高，说明生成视频和 GT 视频在语义描述上越接近。

此外，`WorldArenaBenchmark.evaluate()` 会把 `Overall_Constraints` 额外写入 `results_dict['logics']`，用于记录逻辑约束是否满足。

### 3.12 Action Following：动作跟随与动作可控性

测什么：

同一个初始条件下，模型是否能根据不同动作指令生成不同的动作结果。

注意：从代码看，这个指标不是直接比较“生成动作是否等于某条 GT 动作”，而是衡量不同 action-guided videos 之间的 CLIP 特征差异。它更像是动作可控性/多样性指标。

如何测：

1. 需要准备三个生成视频目录：
   - 原始 prompt 结果：`modelname_test`
   - 修改动作 prompt 结果：`modelname_test_1`
   - 另一个修改动作 prompt 结果：`modelname_test_2`
2. `preprocess_datasets_diversity.py` 把三个视频放到同一 episode 下的 `1/`、`2/`、`3/`。
3. `action_following.py` 对每个视频所有帧提取 CLIP image feature。
4. 对一段视频内所有帧 feature 求平均，得到 video feature。
5. 对同一 episode 下不同 gid 的 video feature 两两计算 cosine similarity。
6. 使用 `1 - cosine_similarity` 作为 cost。
7. 对所有 pair 求平均。

分数越高，说明不同动作指令引导下生成的视频差异越明显，动作控制更有效。

### 3.13 PSNR / SSIM：像素级相似度

测什么：

生成帧和 GT 帧在像素层面的相似度。

如何测：

1. `basic_metrics.py` 读取 GT 和生成视频拆出的帧。
2. 如果生成帧尺寸和 GT 不同，则 resize 到 GT 尺寸。
3. 每帧计算 PSNR 或 SSIM。
4. 对整段视频求平均。

这类指标适合衡量重建式任务，但对开放式生成任务可能不一定和感知质量完全一致。

### 3.14 VLM Interaction Quality：交互质量

测什么：

机器人和物体之间的接触、力学关系、操作过程是否合理。

如何测：

1. `VLM_judge.py` 从视频均匀采样 16 帧。
2. 构造 Qwen3-VL prompt，明确要求只根据可见画面判断。
3. 让 VLM 从 1 到 5 打分：
   - 1：物体穿模、没有合理接触。
   - 2：有接触但物理不真实。
   - 3：大体合理但有小问题。
   - 4：接触物理基本真实。
   - 5：几乎和真实机器人操作无差别。
4. 保存原始分数和 `score_normalized = score / 5`。

### 3.15 VLM Perspectivity：三维视角一致性

测什么：

视频是否有稳定的 3D 结构、相机几何和遮挡关系。

如何测：

1. 同样由 Qwen3-VL 读取采样帧。
2. 根据 prompt 中的 rubric 对 3D consistency 和 camera geometry 打 1-5 分。
3. 重点观察：
   - 物体是否漂浮。
   - 尺度是否变化。
   - 遮挡关系是否正确。
   - 相机视角是否稳定。

分数越高，说明空间结构越可信。

### 3.16 VLM Instruction Following：指令遵循

测什么：

生成视频是否严格执行给定文本 instruction。

如何测：

1. 从 `summary.json` 读取该视频对应的 instruction。
2. 把 instruction 写入 VLM prompt。
3. Qwen3-VL 对动作、目标物体、场景和结果是否符合 instruction 打 1-5 分。
4. prompt 中明确规定：如果视频出现 human hands 而不是 robotic arms，instruction following 分数必须不高于 2。

分数越高，说明任务执行越符合文本要求。

### 3.17 JEPA Similarity：高层视频表征相似度

测什么：

生成视频和真实视频在高层时空表征上是否相似。

如何测：

1. `JEDi/batch.py` 在 real_dir 和 gen_dir 中按 `.mp4` 文件 stem 匹配视频。
2. 每个视频采样 16 帧。
3. 使用 JEDiMetric 提取 V-JEPA 特征并计算生成/真实分布距离。
4. 代码把距离转成：

```text
score = exp(-0.4 * distance)
```

分数越高，表示生成视频越接近真实视频分布。

## 4. 具身任务功能：测哪些能力、如何测

`embodied_task/` 评估的不是传统视频质量，而是世界模型对机器人任务是否有用。它主要体现两类能力：

- Action Planning：给定首帧和语言任务，预测后续机器人动作序列。
- Data Engine：生成可用于训练或评估 policy 的动作标注和首帧数据。

### 4.1 Action Planning：动作规划能力

测什么：

世界模型的中间特征是否包含足够的任务、场景、物体和未来动态信息，使得下游 policy 能预测机器人动作。

如何测：

1. `TextVideoDataset` 读取 episode 视频、instruction、states、actions。
2. 每个 episode 被切成长度为 `obs_seq_len + act_seq_len - 1` 的滑动窗口。
3. 当前配置常用：
   - `obs_seq_len = 1`
   - `act_seq_len = 45`
   - `action_dim = 14`
4. 每个样本只给 policy 一张首帧和文本指令。
5. Wan2.2-TI2V 的 diffusion model 负责把首帧和文本转成视频生成过程中的中间特征。
6. `Video_Former` 聚合这些时空特征。
7. `GCDenoiser` 作为 action diffusion decoder，预测未来 45 步、每步 14 维的动作。
8. 训练时用真实动作计算 diffusion action loss。

如果训练后的模型能够低损失地预测动作，说明该世界模型表征对动作规划有功能价值。

### 4.2 Data Engine：动作数据生成能力

测什么：

世界模型和动作 policy 能否从首帧和指令自动生成动作 annotation，作为后续机器人 policy 训练或评估数据。

如何测：

1. `policy_evaluation/wan_single_chunk.py` 加载动作模型 checkpoint。
2. 对每个 chunk 执行 `model.step(chunk)`。
3. `VPP_Policy.step()` 会重新调用 `TVP_encoder._preprocess_for_i2v()`，用首帧和 instruction 构造 Wan 的 latent/text/noise 输入。
4. `eval_forward()` 从世界模型特征中预测动作序列。
5. 输出：

```text
OUTPUT_DIR/
  {task}/...
    episode*_chunk*.json
  first_frames/
    episode*_chunk*.png
```

JSON 中包含预测动作和首帧路径，可作为自动生成的数据标注。

### 4.3 任务范围和数据约束

代码中当前 embodied task 部分对任务有硬编码筛选：

- `step1_prepare_latent_wan.py` 中允许 `adjust_bottle`、`click_bell`。
- `wan_single_chunk.py` 中默认只允许 `adjust_bottle`。
- `TensorDataset` 里也默认筛选 `adjust_bottle`。

因此，如果要扩展到更多 RobotWin 任务，需要修改这些 `allow_task`。

此外，代码强校验动作维度：

```text
actions.shape[1] == 14
```

说明该流程默认面向 14 维机器人动作空间。

## 5. 指标输出和汇总

自动指标输出主要是 JSON：

```text
video_quality/output/generated_results.json
video_quality/output_action_following/generated_results.json
video_quality/output_VLM/{model_name}/{model_name}_summary_val_all_intern.json
video_quality/output_JEDi/results.json
```

`aggregate_results.py` 会把它们汇总成 CSV，列包括：

- Subject Consistency
- Aesthetic Quality
- Image Quality
- Background Consistency
- Dynamic Degree
- Interaction Quality
- Perspectivity
- Instruction Following
- Semantic Alignment
- Action Following
- Flow Score
- Depth Accuracy
- Trajectory Accuracy
- Photometric Consistency
- Motion Smoothness
- JEPA Similarity

其中部分原始指标不是天然 0-1 分数，`WorldArenaBenchmark` 中用经验上下界做 per-video normalized score：

- `photometric_smoothness`
- `motion_smoothness`
- `trajectory_accuracy`
- `flow_score`
- `depth_accuracy`

其中 `depth_accuracy` 的原始值是误差，越低越好；代码归一化时会 invert，使归一化分数越高越好。

## 6. 使用和解释时的注意事项

1. 这个仓库是研究型 benchmark，不是开箱即用的普通 Python 包。很多路径仍是 `"your absolute path"`，需要手动改 `config.yaml`、shell 脚本和部分 Python 文件中的 ROOT。

2. 视频质量评测依赖大量外部模型权重，包括 CLIP、RAFT、SEA-RAFT、VFIMamba、MUSIQ、DINO、Depth-Anything、SAM3、Qwen2.5-VL、Qwen3-VL、JEDi/V-JEPA 等。

3. `video_quality/` 拆成多个环境：
   - `WorldArena`：基础自动指标和 action following。
   - `WorldArena_VLM`：Qwen3-VL 裁判。
   - `WorldArena_JEPA`：JEDi/V-JEPA 相似度。

4. `embodied_task/` 依赖 GPU、Wan2.2-TI2V 权重、finetuned Wan video 权重和动作模型权重，计算成本较高。

5. 一些指标会惩罚静止视频。例如 subject/background consistency 和 photometric smoothness 都会结合 dynamic degree，避免“完全不动但很稳定”的视频得到不合理高分。

6. VLM 指标本质上是模型裁判分数，能覆盖交互质量、视角一致性和指令遵循，但它仍取决于 Qwen3-VL 的判断稳定性。

7. Action Following 当前实现更像“动作指令可控性/差异性”指标，而不是逐帧动作准确率。它通过不同动作 prompt 生成视频之间的 CLIP 特征距离来判断模型是否响应了不同动作指令。

8. 具身任务部分当前主要输出动作预测和数据标注。代码没有在该目录中实现完整的真实机器人执行成功率统计，因此解释功能性分数时应区分“动作预测/数据生成流程”和“真实环境任务成功率”。
