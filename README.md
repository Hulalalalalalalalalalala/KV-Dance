# KV-Dance

这个仓库保存三个有关大模型 KV 缓存的工程。三者分别研究缓存复用后的任务正确性、同一模型跨位置复用的质量，以及不同模型之间的 KV 转换。每个目录有独立入口，可分别安装和验证。

| 目录 | 输入与输出 | 现有证据 |
| --- | --- | --- |
| [cache-correctness](cache-correctness/) | 根据公共文档与问题，核对模型实际生成的工具名称和参数，并与基线比较 | 保留可离线复核的良性样例和历史结果。不同批次分别统计。 |
| [cacheslide](cacheslide/) | 读取冻结的 Mistral-7B 权重和 HotpotQA 数据，学习 CoPE 与注意力 LoRA，导出适配器供推理端加载 | 附带训练、加载和缓存生命周期测试。默认配置只运行 20 个优化器步。 |
| [kv-translation](kv-translation/) | 用 Qwen3-0.6B 的 KV 拟合 Qwen3-1.7B 的 KV，再用目标模型的输出分布训练转换器 | 包含拟合、蒸馏和验证实现。完整配置与小规模运行采用独立设置。 |

## 实验范围

公共文档评测收录 48 道开发题和 144 道留出题。历史完整重算在两个集合上分别答对 48 和 136 道，留出集低于原定的 138 道门槛。可以重新运行本地模型，也可以用同一判分器核对外部引擎的输出。[评测输入与计分说明](cache-correctness/README.md)

历史 SPARK 实验和新机器上的训练结果应分别记录。跨 Agent 五例开发实验中，历史原生回执记录跨位置复用答对 4 例，严格前缀复用和完整重算各答对 5 例。封存的 400 例尚未评测。这五例与其他评测批次使用不同的样例和设置。

CacheSlide 的上游源码和许可证保留在对应子目录。本组的推理改动与上游训练实现分别注明来源。模型权重、原始训练语料、运行环境和检查点由训练机按子目录说明准备。公开版收录正常的缓存复用、转换训练和正确性评测；历史安全实验仅保留无载荷的结果依据。

## 本地验证

在仓库根目录运行。第一条命令仅需 Python 标准库。后两组使用 Python 3.12 和 uv，分别安装两个训练工程实际验证过的依赖版本。

```sh
python3 cache-correctness/evaluate.py verify

(
  cd cacheslide
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -c constraints/cpu-tests.txt '.[test,paper]'
  .venv/bin/python -m pytest -q
)

(
  cd kv-translation
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  .venv/bin/python verify.py
)
```

CacheSlide 的四项引擎接口测试需提供固定提交的 vLLM 源码路径 `CACHESLIDE_VLLM_SOURCE`。在本地克隆中提供该源码后，594 项通过，一项 CUDA 测试跳过。Qwen 本地回归覆盖缓存重建、两步蒸馏、权重读回和解码；完整训练配置使用 512 个训练会话、128 个开发会话和 600 个优化器步。[CacheSlide 来源及训练入口](cacheslide/docs/kv_dance_import.md) · [Qwen 数据准备及训练入口](kv-translation/README.md)
