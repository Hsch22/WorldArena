# WorldArena WorldScore 运行说明

## 当前状态

当前说明对应本仓库，而不是旧的独立 `/share/project/husicheng/WorldScore` 项目。

- 项目目录：`/share/project/husicheng/WorldArena`
- 运行环境入口：`/share/project/husicheng/WorldArena/worldarena_runtime_env.sh`
- Base 环境：`/share/project/husicheng/WorldArena/.venv_worldarena`
- VLM 环境：`/share/project/husicheng/WorldArena/.venv_worldarena_vlm`
- JEPA 环境：`/share/project/husicheng/WorldArena/.venv_worldarena_jepa`
- Embodied 环境：`/share/project/husicheng/WorldArena/.venv_worldarena_embodied`
- CUDA：`/usr/local/cuda`
- 完整 `WorldArena_WorldScore` 数据集已下载并解压完成。

已存在的解压完成标记：

```text
/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/extracted/.dataset.tar.gz.complete
/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/extracted/.test_dataset.tar.gz.complete
/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/extracted/.val_dataset.tar.gz.complete
/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/extracted/.track2_data_engine_test.tar.gz.complete
/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/extracted/.track2_data_engine_validation.tar.gz.complete
```

当前本地数据规模核对：

```text
main fixed_scene_task: 1000 hdf5 / 1000 first_frame / 1000 instruction
track2_data_engine_validation: 200 hdf5
track2_data_engine_test: 250 hdf5
```

## 常用环境变量

先加载统一运行环境：

```bash
cd /share/project/husicheng/WorldArena
source worldarena_runtime_env.sh
```

关键路径：

```text
WORLDARENA_DATA_ROOT=/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/extracted
WORLDARENA_DATA_SNAPSHOT=/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/modelscope_snapshot
WORLDARENA_TRACK2_TEST_DATA=/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/extracted/track2_data_engine_test
WORLDARENA_TRACK2_VALIDATION_DATA=/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/extracted/track2_data_engine_validation
WORLDARENA_MODELS=/share/project/husicheng/WorldArena/models
WORLDARENA_EMBODIED_MODELS=/share/project/husicheng/WorldArena/embodied_task/models
```

## 数据位置

完整数据集在：

```text
/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore
```

原始压缩包快照：

```text
modelscope_snapshot/
  dataset.tar.gz
  test_dataset.tar.gz
  val_dataset.tar.gz
  track2_data_engine_test.tar.gz
  track2_data_engine_validation.tar.gz
```

解压后的主数据：

```text
extracted/
  data/fixed_scene_task/
  first_frame/fixed_scene_task/
  instructions/fixed_scene_task/
  instructions_1/fixed_scene_task/
  instructions_2/fixed_scene_task/
  dataset/images/fixed_scene_task/
  dataset/states/fixed_scene_task/
  dataset/actions/fixed_scene_task/
  dataset/instructions/fixed_scene_task/
```

Track2 data engine 数据：

```text
extracted/track2_data_engine_validation/
  adjust_bottle/
  blocks_ranking_rgb/
  click_bell/
  open_laptop/
  pick_dual_bottles/

extracted/track2_data_engine_test/
  adjust_bottle/
  blocks_ranking_rgb/
  click_bell/
  open_laptop/
  pick_dual_bottles/
```

每个 Track2 task 下面通常包含：

```text
fixed_scene_task/
  data/          # episode*.hdf5
  first_frame/   # episode*.png
  instructions/  # episode*.json
```

## 视频质量评估

视频质量评估入口在 `video_quality/`。待测模型需要先准备：

- 生成视频目录：例如 `<MODEL_NAME>_test/`，内部放生成的 `.mp4`。
- `summary.json`：包含 GT 视频路径、首帧路径和 prompt。
- 如需 action following，还要准备 `<MODEL_NAME>_test_1/` 和 `<MODEL_NAME>_test_2/` 两组动作变体视频。

标准指标：

```bash
cd /share/project/husicheng/WorldArena/video_quality
bash run_evaluation.sh <MODEL_NAME> <GEN_VIDEO_DIR> <SUMMARY_JSON> "image_quality,photometric_smoothness,motion_smoothness,subject_consistency,semantic_alignment,depth_accuracy"
```

Action following：

```bash
cd /share/project/husicheng/WorldArena/video_quality
bash run_action_following.sh <MODEL_NAME> <GEN_VIDEO_DIR> <SUMMARY_JSON>
```

VLM judge：

```bash
cd /share/project/husicheng/WorldArena/video_quality
bash run_VLM_judge.sh <MODEL_NAME> <GEN_VIDEO_DIR> <SUMMARY_JSON>
```

JEPA/JEDi 相似度。当前脚本需要同时传生成视频目录和 GT 视频目录：

```bash
cd /share/project/husicheng/WorldArena/video_quality
bash run_evaluation_JEPA.sh <GEN_VIDEO_DIR> <GT_VIDEO_DIR>
```

聚合结果：

```bash
cd /share/project/husicheng/WorldArena/video_quality
../.venv_worldarena/bin/python csv_results/aggregate_results.py \
  --model_name <MODEL_NAME> \
  --base_dir . \
  --csv_name aggregated_results.csv
```

主要输出：

```text
video_quality/output/generated_results.json
video_quality/output_action_following/generated_results.json
video_quality/output_VLM/<MODEL_NAME>/<MODEL_NAME>_summary_val_all_intern.json
video_quality/output_JEDi/results.json
video_quality/csv_results/aggregated_results.csv
```

## 具身任务/Track2

具身任务代码在 `embodied_task/`。benchmark 侧常用模型路径如下：

```text
embodied_task/models/Wan2.2-TI2V-5B/
embodied_task/models/clip-vit-base-patch32/
embodied_task/models/wan_video/wan_video.pt
embodied_task/models/wan_adjust_bottle/adjust_bottle.pt
embodied_task/models/wan_click_bell/wan_click_bell.pt
```

迁移清理后，本机已移除 Wan 基础模型和本地 Wan/action 权重。若需要复跑官方 Wan action model 链路，需要按 `embodied_task/Readme.md` 从 HuggingFace/ModelScope 重新下载或恢复这些权重。

如果只做被测模型提交/评估，通常不需要重新训练这些 IDM/action model 权重；按任务要求生成对应视频或动作结果即可。

Track2 validation/test 输入数据路径：

```bash
source /share/project/husicheng/WorldArena/worldarena_runtime_env.sh
echo "$WORLDARENA_TRACK2_VALIDATION_DATA"
echo "$WORLDARENA_TRACK2_TEST_DATA"
```

`embodied_task/scripts/evaluate_wan_single.sh` 是官方 Wan action model 的生成脚本模板。使用前需要按 README 修改脚本中的 `DATASET_PATH`、`METADATA_FILE`、`ACTION_MODEL_PATH` 和 `OUTPUT_PATH`，并确保输入数据符合脚本期望的 RobotWin/video metadata 结构。

## 重新下载

当前完整数据集已下载，正常复跑不需要重新下载。只有在清理数据或换机器后才需要重新执行下载脚本：

```bash
cd /share/project/husicheng/WorldArena
bash logs/dataset_download/download_worldarena_needed_modelscope.sh
```

历史下载日志：

```text
logs/dataset_download/worldarena_needed_modelscope_20260428T060852Z.log
logs/dataset_download/worldarena_robotwin_dataset_20260428T053932Z.log
logs/dataset_download/worldarena_worldscore_modelscope_20260428T055206Z.log
```

## 注意

- 评估前先 `source worldarena_runtime_env.sh`，避免 Python、模型和数据路径不一致。
- `video_quality/config/config.yaml` 已指向当前 repo 下的本地模型权重。
- `run_evaluation_JEPA.sh` 当前需要 `<GEN_VIDEO_DIR>` 和 `<GT_VIDEO_DIR>` 两个参数。
- 视频质量评估读取的是待测模型输出；完整数据集只提供 GT、首帧、指令、状态/动作等基准数据。
- 如果只是复跑当前机器上的评估，不要删除 `embodied_task/data/WorldArena_WorldScore/modelscope_snapshot/`，它是已下载压缩包快照。
