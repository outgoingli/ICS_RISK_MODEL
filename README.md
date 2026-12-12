# ICS_RISK_MODEL

工业控制场景下的离线条件风险建模代码。当前主模型是 **M3：GRU 时序编码 + 关系图消息传递 + 轨迹预测头**，先预测未来液位、压力和出口流量，再由网络外的固定规则计算后果与 CCI。

仓库只发布模型、离线处理代码、配置和测试；不包含真实数据、原始采集轨迹、训练结果或模型权重。代码可运行不表示泛化能力或现场仿真服务已经得到验证。

## 当前模型

| 部分 | 当前实现 |
| --- | --- |
| 历史窗口 | 默认 30 过程秒，61 个时刻，每时刻 88 列 |
| 88 列组成 | 22 个工程值、22 个值掩码、22 个 `log1p` 回复年龄、22 个年龄掩码 |
| 候选请求 | 9 维，区分 LevelSP / PressureSP 及其单位、新旧值和有效性 |
| 工程事实 | 仅用训练侧冻结节点、关系、侧信息布局和类别词表；历史缺席节点与边显式屏蔽 |
| 时序与图编码 | 单层 GRU，隐藏宽度 64；单层关系图编码，宽度 32 |
| 预测输出 | `[B, 240, 3]`，未来 120 过程秒、0.5 秒一格的液位 / 压力 / 出口流量 |
| 输出约束 | 液位、压力采用当前值加预测残差；流量使用 Softplus 保持非负 |
| 学习目标 | 掩码轨迹 MSE + 带符号后果摘要 SmoothL1，默认摘要权重 1 |

M0–M3 共用轨迹输出和损失合同：M0 读取当前状态，M1 加入历史，M2 加入展开的工程事实，M3 使用相同工程事实进行关系图消息传递。M2 / M3 同时检查信息对等与参数容量差异不超过 10%。关系图层由原生 PyTorch 实现，无需 PyG 或 DGL。详见[架构说明](docs/model_architecture.md)。

**直接评分头与面向请求的小图剪枝尚未实现。** 当前模型没有直接输出事故概率或风险等级的头；图节点缺席掩码也不等于小图剪枝。

## 环境与纯代码验收

使用 Python 3.10 或以上版本，在仓库根目录运行。CPU 环境依赖见 `requirements.txt`：

```bash
python -m pip install -r requirements.txt
python -B -m src.condition_risk_v3.offline_runner --help
python -B -m unittest discover -s tests -p 'test_condition_risk_v3_*.py' -v
```

测试使用合成输入和临时文件；缺少本地真实数据时，依赖该数据的测试会跳过。测试集包含一个使用临时合成数据执行两轮优化并验证模型锁定流程的测试，不读取真实训练数据。这条测试命令与真实数据训练是不同的验收范围。

RTX 5090 Linux 服务器使用 `requirements-linux-cu128.txt`，其中固定 PyTorch 2.7.1 的 CUDA 12.8 构建和 NumPy 2.1.2：

```bash
python -m pip install -r requirements-linux-cu128.txt
```

服务器仍需提供兼容的 NVIDIA 驱动和本地数据；依赖文件本身不完成 GPU 可用性验证。

## 本地数据与离线入口

CPU 配置为 `configs/condition_risk_v3_offline.json`，Linux CUDA 配置为 `configs/condition_risk_v3_linux_cuda.json`。路径按配置文件所在目录解析。真实数据须另行提供，且满足配置中的发布清单及 SHA256 校验要求。

离线数据合同包括训练 / 验证 / 测试 NPZ、分区与分组清单、来源索引、原始后果标签，以及逐条归档的共同工程事实。若归档路径已迁移，可用带固定 SHA256 的 `engineering_manifest` 映射工程事实文件；无效映射会失败，不会自动补造数据。不得通过随意更换指纹绕过版本核验。

```bash
# 需要本地数据：只检查接口，写出验收报告，不创建优化器或更新参数
python -B -m src.condition_risk_v3.offline_runner check --config configs/condition_risk_v3_offline.json

# 有本地数据后，验收完整 M3 的前向、双损失梯度、重复推理与内存重载
python -B tools/accept_linux_deployment.py --device cpu --config configs/condition_risk_v3_offline.json
python -B tools/accept_linux_deployment.py --device cuda --config configs/condition_risk_v3_linux_cuda.json

# 以下为训练与锁定后评价的使用示例；上传与纯代码验收不执行这些命令
python -B -m src.condition_risk_v3.offline_runner train --config configs/condition_risk_v3_offline.json
python -B -m src.condition_risk_v3.offline_runner train --config configs/condition_risk_v3_linux_cuda.json
python -B -m src.condition_risk_v3.offline_runner test --run-dir PATH_TO_LOCKED_RUN
```

省略模式时默认执行 `check`，仍需要本地数据。训练只使用训练与验证分区，按验证总损失保存最佳模型；测试由单独命令执行，校验模型、配置、代码和输入指纹，并保留首次测试报告。

`accept_linux_deployment.py` 使用训练侧小批次和随机权重，不创建优化器、不更新参数、不写模型权重；验收会反向传播检查各分支梯度并保存 JSON 报告。CUDA 模式失败时不会回退到 CPU，CPU 验收也不能证明 GPU 可用。以上本地数据验收命令仅作部署说明，纯代码测试不执行它们。

## CCI 与任务版本

当前训练和评价继续使用历史任务 **`1.0.0`** 的语义及 **CCI v0.1** 规则。CCI 由预测轨迹在网络外计算；物理约束分项与假设 F4 为任务计量点的条件分项分别保留，完整任务计量边界未确认时不生成完整任务评分。该指数不是校准后的事故概率。

**2026-12-12 的 F4 新任务确认目前仅登记，尚未接入此版本的训练、损失或评价。** 不应将这项新确认解释为历史配置中的任务边界已经同步更新。
