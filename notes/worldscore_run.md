# WorldScore 运行说明

## 当前状态

WorldScore 环境已在本机验证通过。

- 项目目录：`/share/project/husicheng/WorldScore`
- Python 环境：`/share/project/husicheng/WorldScore/.venv`
- CUDA：`/usr/local/cuda-12.8`
- GPU：H100，可用
- 安装/验证日志：`/share/project/husicheng/WorldScore/logs/env_setup_20260427_140930.log`
- 已验证结果：`/share/project/husicheng/WorldScore/models/CogVideoX_5b_i2v/worldscore_output/worldscore.json`

验证时已完整跑通：

```bash
python worldscore/run_evaluate.py --model_name cogvideox_5b_i2v --num_jobs 1
```

验证输出：

```text
Worldscore-Static: 55.77
Worldscore-Dynamic: 59.19
```

## 一键启动评估

在任意终端复制运行下面整段。默认评估 `cogvideox_5b_i2v`；要评估其他模型，只改第一行 `MODEL_NAME`。

```bash
MODEL_NAME=cogvideox_5b_i2v
cd /share/project/husicheng/WorldScore
SESSION=worldscore_${MODEL_NAME}_$(date +%Y%m%d_%H%M%S)
LOG=logs/run_${MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log

tmux new-session -d -s "$SESSION" "cd /share/project/husicheng/WorldScore && \
source .venv/bin/activate && \
export CUDA_HOME=/usr/local/cuda-12.8 && \
export TORCH_CUDA_ARCH_LIST=9.0 && \
export PYTHONPATH=/share/project/husicheng/WorldScore:/share/project/husicheng/WorldScore/worldscore/benchmark/metrics/third_party:/share/project/husicheng/WorldScore/worldscore/benchmark/metrics/third_party/SEA-RAFT:\${PYTHONPATH:-} && \
export \$(grep -v '^#' .env | xargs) && \
python worldscore/run_evaluate.py --model_name $MODEL_NAME --num_jobs 1 2>&1 | tee -a $LOG"

echo "tmux session: $SESSION"
echo "log: /share/project/husicheng/WorldScore/$LOG"
echo "attach: tmux attach -t $SESSION"
```

## 查看进度

```bash
tmux attach -t <SESSION>
```

或直接看日志：

```bash
tail -f /share/project/husicheng/WorldScore/logs/run_<MODEL_NAME>_*.log
```

## 输出位置

评估完成后结果写到：

```text
/share/project/husicheng/WorldScore/models/<MODEL_NAME>/worldscore_output/worldscore.json
```

## 注意

- 评估前要确保对应模型的生成结果已经放在 `models/<MODEL_NAME>/worldscore_output` 下。
- 如果换模型，确认 `config/model_configs/<MODEL_NAME>.yaml` 存在。
- 当前 checkpoint 已下载在 `worldscore/benchmark/metrics/checkpoints`，正常复跑不需要重新下载。
- 如果后续新机器或清缓存导致需要联网下载，再设置可用代理后启动。
