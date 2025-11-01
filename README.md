# QLoRA 微调项目

本项目使用 Unsloth 框架实现 QLoRA（Quantized Low-Rank Adaptation）参数高效微调，支持对大型语言模型进行快速、低成本的微调，同时保持较高的模型性能。

## 项目特点

- 使用 Unsloth 框架进行高效 QLoRA 微调，速度更快，显存占用更低
- 支持主流大语言模型，如 Llama、Mistral、Phi 等
- 提供完整的训练和推理流程
- 包含 Kaggle 训练和本地使用的完整解决方案

## 安装指南

### 基本依赖

```bash
pip install -r requirements.txt
```

主要依赖：
- `unsloth==2024.8` - 高性能 LoRA 微调框架
- transformers - Hugging Face 模型库
- torch - PyTorch 深度学习框架
- accelerate - 训练加速工具
- datasets - 数据集加载和处理

## 项目结构

- `train.py` - 本地训练主脚本
- `test.py` - 模型推理和测试脚本
- `kaggle_qlora_finetune.py` - Kaggle 环境下的训练脚本
- `kaggle_usage_guide.md` - Kaggle 使用指南
- `train.txt` - 训练数据集示例
- `requirements.txt` - 项目依赖

## 使用方法

### 1. 本地训练

```bash
python train.py
```

训练脚本参数说明：
- 模型选择：可在脚本中修改 `model_name` 选择不同的基础模型
- LoRA 参数：可调整 r 值、alpha 值等 LoRA 配置参数
- 训练参数：可设置学习率、批次大小、训练轮数等

### 2. 模型推理

```bash
python test.py
```

推理脚本功能：
- 加载微调后的 LoRA 适配器
- 提供文本生成接口
- 可进行批量测试和评估

### 3. Kaggle 训练

详细使用方法请参考 `kaggle_usage_guide.md`。Kaggle 训练优势在于免费使用 T4 GPU，适合资源有限的用户。

## 数据集准备

训练数据集格式示例（见 `train.txt`）：

```
### 输入：
用户的输入文本
### 输出：
期望的模型输出

### 输入：
另一个训练样本
### 输出：
对应的输出
```

可以根据任务需求自定义输入输出格式，但需要保持一致的分隔符。

## 模型调优建议

1. **LoRA 秩（r）的选择**：
   - 较小的 r 值（4-16）：显存占用更低，训练更快，适合轻量级微调
   - 较大的 r 值（32-64）：模型性能可能更好，但需要更多显存

2. **学习率调整**：
   - 推荐起始学习率：2e-4 到 5e-4
   - 可使用线性学习率预热和衰减

3. **训练数据量**：
   - 对于特定任务微调，通常需要 100-1000 个高质量样本
   - 数据质量比数量更重要

## 常见问题

### 显存不足
- 减小批次大小
- 使用更小的 LoRA 秩（r）
- 减少训练序列长度

### 微调效果不佳
- 检查训练数据质量和格式
- 增加训练轮数或调整学习率
- 尝试不同的 LoRA 参数配置

## 注意事项

1. 首次运行时会自动下载基础模型，可能需要一些时间
2. 确保训练数据格式正确，特别是分隔符
3. 微调后的模型需要与基础模型一起使用，LoRA 适配器本身不能独立运行

## 参考资料

- [Unsloth 官方文档](https://github.com/unslothai/unsloth)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT 文档](https://huggingface.co/docs/peft/index)