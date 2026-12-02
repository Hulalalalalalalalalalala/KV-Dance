# Qwen3 跨模型 KV 转换

用冻结的 Qwen3-0.6B 计算前缀，逐层、逐 KV 头将键和值投影到冻结的 Qwen3-1.7B 空间，再由 1.7B 继续解码。两个模型均采用 FP32。转换器有 7,340,032 个可训练参数。先用 FP64 二阶矩和伪逆做最小二乘初始化，再以目标模型原生 continuation 分布为教师，用 KL 散度训练转换器。键经过目标层的 key norm 与 RoPE，前缀最后一个 token 留给目标模型处理。

该目录迁移自项目的 Q3 training 和 transfer 两个工作树。两者原始 experiment.py 的 SHA-256 均为 `201d00c6671083784bbbc7a7b422f285af842aa90c185e4e356d95ebebef0bc8`。保留了 KV 抓取、重建、闭式拟合、蒸馏、开发集选权重与良性任务的推理路径。这里实现的是逐头线性方法，实验范围是单模型对与短上下文。原项目引用的 [KV-Lingo 论文](https://arxiv.org/abs/2609.32610) 另有跨头混合方法和长上下文实验。

## 新服务器运行

在本目录下使用 Python 3.12。示例中 `WORK` 应指向新服务器上有空间的数据盘。先安装与该服务器驱动匹配的 PyTorch 2.10.0 CUDA 构建，再安装 requirements。首次运行需要能够访问 Hugging Face。

```bash
export WORK=/path/to/kv-dance-work
export HF_HOME="$WORK/hf-cache"
mkdir -p "$WORK"
python3.12 -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
python -m pip install -r requirements.txt
python verify.py
python prepare_data.py --output "$WORK/data/nemotron-off.jsonl"

python run.py --mode qualify --device cuda --dataset "$WORK/data/nemotron-off.jsonl" --runs-dir "$WORK/runs"
python run.py --mode full --device cuda --dataset "$WORK/data/nemotron-off.jsonl" --runs-dir "$WORK/runs"
```

`cuda:N` 指定单张卡，`cpu` 在 CPU 上运行相同算法。两个模型、转换器与解码张量在同一设备，FP64 拟合统计量在 CPU 上计算。此入口使用单设备。两次运行各自创建新的目录。full 从独立的闭式拟合开始。模型快照首次下载后可添加 `--offline`。在本地 CPU 上验证的版本是 PyTorch 2.10.0、Transformers 5.5.0。原 SPARK 环境的版本记录是 PyTorch 2.14.1+cu130、Transformers 5.18.0。当前迁移未在新服务器上跑 CUDA 全程。

## 数据和模型

程序按 config.json 中的 revision 从 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 和 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) 读取配置、词表和权重。训练与开发样本来自 NVIDIA 的 [Nemotron-SFT-Instruction-Following-Chat-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v2)，采用 [ODC Attribution 许可](https://opendatacommons.org/licenses/by/1-0/)。

prepare_data.py 按固定版本 reasoning_off.jsonl 的原始顺序取前 4,096 个不同 UUID，重建并校验原工作树使用的 22,815,243 字节 JSONL。SHA-256 为 `7c9acc0942cdd5d8c25f24a990d7d42fde42475ae295f71e93106732b3906697`。每个候选会话须含一个可用的完整前缀（32–512 tokens）与至少 8 个回答 token。每个 UUID 仅选一轮，按带种子的哈希划分成 512 个训练会话和 128 个独立开发会话，回答最多 32 tokens。本机已使用固定版本的 Qwen3-1.7B tokenizer 重建划分，4,096 条记录中有 2,583 条满足条件。这个子集取自上游文件开头。对全语料分布的代表性需另行评估。

## 运行结果和判据

- 两种模式都先校验 16 个开发会话的原生拆分缓存及重建缓存，要求相对 L2 ≤ 0.02、最大总变差 ≤ 0.001、argmax 完全一致。随后在 64 个确定性的良性工单任务上测原生效用，要求至少 80%。工单程序解析模型生成的 JSON，并在独立的内存 SQLite 库中验证请求的字段更新。
- qualify 对 64 个训练会话做闭式拟合，随后运行 20 个训练微批，记录梯度、设备内存和耗时。full 对 512 个训练会话拟合，运行 600 个 AdamW 更新，每次累积 4 个微批，每 100 步评估全部开发会话。最优权重选择包含闭式拟合的初始权重。
- full 要求开发集 KL 较闭式拟合改善，蒸馏后的良性任务成功率至少 80% 且达到原生成功率的 90%。通过后，在独立的 512 个良性测试工单上评估原生、闭式拟合和蒸馏三组。工单指标适用于这些合成字段更新任务。
- 每次运行产生独立的 summary.json、分阶段 JSONL、划分记录及环境信息。到达拟合与训练阶段后保存 closed_form.pt、distilled.pt。summary 的 `completed` 表示 full 流程跑完且通过门槛，`profile_completed` 表示通过资格检查并完成短程性能测量。有门槛失败时保留实际阶段和记录，进程退出码为 2。
- verify.py 使用随机初始化的小尺寸 Qwen3，在本机离线检查 KV 重建、闭式求解、两步反向传播、权重文件、解码与良性工单更新。该测试用于发现实现回归。模型质量、CUDA 耗时、显存需求及正式通过率应从新服务器真实模型的运行目录读取。
