# 使用 25k 权重推理和续训

这是 BlueROV2 Heavy、Alpha5 机械臂和 Hand-E 夹爪的 50 Hz 水下动作跟踪策略。发布的是演示与闭环评估使用的第 25,000 步快照。策略接收艇体和机械臂的参考运动，输出 8 个推进器、4 个臂关节和 1 个夹爪动作。

| 目标 | 需要下载 | 运行环境 |
|---|---|---|
| 用自己的观测和参考做前向推理 | 权重包 | Python、PyTorch，支持 CPU |
| 在 Stonefish 跟踪测试轨迹 | 权重包、参考轨迹包中的测试集 | 完整仿真环境、接收方获准使用的 Alpha5 网格 |
| 从演示权重继续训练 | 权重包、参考轨迹包中的训练集 | 同上，常规规模使用 GPU |

## 1. 解压权重

在项目仓库根目录操作。将收到的压缩包放进 `data/downloads/`。

```bash
git clone https://github.com/fxyfengxiaoyi/rovmimic.git
cd rovmimic
mkdir -p data/downloads
# 将 rovmimic_weights_25k.tar.gz 放入 data/downloads 后执行
tar -xzf data/downloads/rovmimic_weights_25k.tar.gz
```

解压得到 `data/weights/it_0025000/`。其中 `policy.ts` 可独立推理，`actor.pt` 是带归一化统计的原始策略，`world_model.pt` 和 `critic.pt` 来自同一训练快照。`config.json` 记录训练时的环境和网络配置。

## 2. CPU 上做一次策略推理

在装有 PyTorch 的环境运行下面的命令。发布时使用 PyTorch 2.14.1 验证。零输入用于检查模型能否加载，预期输出为 `(1, 13) True`。

```bash
python - <<'PY'
import torch

policy = torch.jit.load("data/weights/it_0025000/policy.ts", map_location="cpu").eval()
with torch.inference_mode():
    obs = torch.zeros(1, 36)
    goal = torch.zeros(1, 230)
    action = policy(obs, goal)
print(tuple(action.shape), torch.isfinite(action).all().item())
PY
```

接入自己的控制程序时，将 `obs` 换成传感器观测和上一步动作，将 `goal` 换成未来 0.9 秒的参考窗口。输入均为 float32，归一化由网络完成。用 `ROVPolicy.goal` 从参考运动和测量位姿构造窗口，用 `to_sim_command` 将 13 维动作转换为 Stonefish 的 15 维指令。坐标系和各列定义见[方法说明第 1 节](pipeline.md)。

## 3. 在 Stonefish 中运行闭环推理

按[安装说明第 1、2 节](../README.md)准备依赖、编译 Stonefish 与 sfenv，并在获得 Reach 授权后准备 Alpha5 网格。按[数据集说明](DATASET.md)将参考轨迹解压到仓库。以下命令在仓库根目录执行。

```bash
conda activate rovmimic
export OMP_NUM_THREADS=1
python -I rovmimic/eval.py --policy data/weights/it_0025000 \
  --refs data/refs/usim_test_v1 --device cpu --num-clips 2 --num-workers 2 \
  --max-seconds 2 --save-clips 2 --out data/eval/25k_quick
python -I tools/visualize_eval.py data/eval/25k_quick --clips 0 1
```

结果在 `data/eval/25k_quick/`，包括 `metrics.json`、逐片段的 `per_clip.csv`、`rollouts.npz` 和 `vis/` 下的图。要复现演示的评估口径，将片段数改为 256、时限改为 60 秒，并使用一个新的输出目录。演示记录中，带扰动的跟踪完成率为 256/256，艇体与夹爪末端位置误差的片段中位数分别约为 8.1 cm 和 7.7 cm。

## 4. 从已有权重继续训练

```bash
conda activate rovmimic
export OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 python -I rovmimic/train.py \
  --runner.warm-start data/weights/it_0025000 \
  --env.refs-dir data/refs/usim_train_v1 --env.num-workers 20 \
  --runner.max-iterations 25000 --task-id ROVMimic-warm25k
```

这会读入同一快照的策略、世界模型和价值网络及其归一化统计，随后继续采样、更新网络。使用已发布权重时，默认网络结构与快照匹配。上面的 25,000 是本次新增的仿真步数。新日志与权重写入 `data/runs/logs/ROVMimic-warm25k/` 下以时间命名的目录。

原始快照保存的是网络权重。优化器动量、回放缓存、随机数状态、运行步数和环境状态在新运行中重新初始化，因此后续轨迹可能与当时不中断训练得到的轨迹不同。自己的训练也可以把 `--runner.warm-start` 指向新运行中某个完整的 `checkpoints/it_XXXXXXX` 目录；若自行改过网络尺寸，请使用对应快照的配置。
