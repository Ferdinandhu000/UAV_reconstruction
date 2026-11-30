# UAV-only 山地风场重建与共享 PPO

研究问题：在**同一个已训练并冻结的路径规划策略**下，给 UAV 历史测风加入相对时间，能否改善未测区域的风场重建，并提高 CFD 模拟中的任务表现？实验使用稳态 CFD，不研究阵风跟踪、未来风预测或真实飞行安全。

| 主实验 | 策略输入中的风源 | 历史测风的时间通道 |
| --- | --- | --- |
| Baseline | `set`：`B(x,b) + Δ_set(x,b,M)` | 常数零 |
| Ours | `time`：`B(x,b) + Δ_time(x,b,M)` | 归一化测量年龄 |

两行均加载同一份 PPO 权重、同一观测归一化与同一任务清单。两个重建器共享冻结背景 `B`、架构、trunk 类型、初始权重和训练样本；空历史直接返回 `B`。`b` 是数据坐标系中的共同来流假设与配置参考速度，不是固定站测风，也不从测试标签估计。PPO 是训练连续动作路径策略的方法；规划时执行的是训练好的策略，不在每个测试工况重新求解或更新 PPO。

## 快速开始

需要 Python 3.10+。先在服务器环境安装与 GPU 驱动匹配的 PyTorch，再在项目根目录安装项目：

```bash
python -m pip install -e .
python -m uavrec train --data-root /data/mountain --profile server --device cuda --out runs/mountain
python -m uavrec evaluate --run runs/mountain --classical
```

`--data-root` 必填，不回退到 demo。`--device cuda` 只用于风模型，SB3 的 PPO 采用 CPU。要使用 demo，把路径设为 demo 数据根目录：

```bash
python -m uavrec train --data-root /data/demo_dataset --profile smoke --device cpu --out runs/smoke
python -m uavrec evaluate --run runs/smoke
python -m pip install -e '.[test]'
python -m pytest -q
```

`smoke` 只取每个非空划分的首个工况及短预算，用于检查接口和文件，不用于比较模型表现。高分辨率服务器预处理、划分和实验轴 1 入口分别见 [convert_highres_dataset.py](scripts/convert_highres_dataset.py)、[prepare_server_data.py](scripts/prepare_server_data.py)、[run_axis1.py](scripts/run_axis1.py) 与 [server_axis1_v100.json](config/server_axis1_v100.json)。

## 训练和评估

1. `cfd`：在训练工况的 CFD 局部探针上训练一个 PPO，先短航程、再长航程。
2. `background` / `histories`：训练并冻结共同背景；固定训练工况的几何与 CFD-PPO 已执行测风日志，验证和测试各用独立固定几何日志。若一条预训练航迹在首次采样前即失败，不伪造读数。
3. `set` / `time`：使用同一采样种子、日志前缀、噪声和未测节点监督。两组同样的训练预算，各自在验证集按重建误差存最优权重。训练日志文件名注明 `geometry` 或 `cfd-ppo` 来源。
4. `shared`：从 CFD PPO 权重出发，每对训练 episode 使用同一任务、轮换 `set` / `time`；按两风源验证可行到达率选唯一 checkpoint，同分比较可行航次平均能耗。
5. `evaluate`：先评估固定日志下未测点重建误差和耗时，再运行配对闭环。起终点、初始地速、计时和噪声种子相同。轨迹分叉后，两组只采样各自已飞过的位置。测试中完整 CFD 只用于模拟读数、执行检查和计分，不作为正式策略的风观测。

`uavrec/wind/` 负责 `B`、UAV 残差算子与 `query(xyz, history, decision_time)`。`--trunk` 可选 `mlp`（默认）、`transolver`、`fno2d`、`fno3d`、`afno2d`、`afno3d`；`fno`、`afno` 是 3D 别名。单次运行两组使用同一个类型。几何缓存和非局部 trunk 上下文按工况复用，PPO 只解码六个局部探针的插值邻点。

`uavrec/planning/` 负责 Gymnasium 环境、PPO 与独立经典规划器。观测含相对目标、地速、剩余时间及当前位置/前/左/右/上/下六处的 AGL、三分量估计风和掩码。动作是目标朝向坐标系内的三维地速指令，由限加速度的理想跟踪器执行。奖励含距离进展、CFD 能耗、时间、到达及失败；时间和能耗按参考巡航时间与参考功率归一。CFD 真风影响空速、推力、功耗和失败判定，不直接改变理想跟踪的地速轨迹。相关设计见 [PPO 实现](https://stable-baselines3.readthedocs.io/en/v2.7.0/modules/ppo.html)、[GustPilot](https://arxiv.org/html/2603.19966v1) 和本项目注明的 GeoWind2Plan 气动模型来源；并非复现这些论文的实验。

| 产物 | 内容 |
| --- | --- |
| `experiment.json` / `missions.json` / `stages.json` | 解析后的配置、工况划分、配对任务和 checkpoint 哈希 |
| `evaluation/reconstruction.csv` | 固定历史前缀下的未测节点 RMSE、样本数和推理耗时 |
| `evaluation/missions.csv` / `summary.json` | 所有任务、失败类型、可行率、共成功航次配对能耗与飞行时间、端到端墙钟时间 |
| `evaluation/flight_*.npz` | 逐航次测风日志与已执行轨迹，编号对应 `missions.csv` 数据行 |
| `evaluation/classical.csv` | 可选补充实验：同一任务上的 Dijkstra、A*、CFD 风感知 A*，不混入主表 |

图搜索使用仓库原规划器的航点跟踪和 CFD 复核，它们的飞行模型与 PPO 环境不同；风感知 A* 还拥有特权 CFD，所以只做单独参考。没有共成功任务时，配对能耗为 `null`，失败仍留在分母。`--cfd-only` 是冻结预训练权重的诊断，不是第三个主基线。旧固定传感器、双阶段融合和基于两阶段差值的风险 MPC 已移除；旧融合权重不能迁移。历史记录保留于 `docs/` 和 `walkthrough.md`。
