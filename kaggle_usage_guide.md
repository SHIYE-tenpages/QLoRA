# Kaggle QLoRA微调指南

本指南详细介绍如何在Kaggle环境中使用提供的脚本进行医疗问答模型的QLoRA微调。

## 环境准备

1. **创建Kaggle账号**：如果还没有账号，先注册一个Kaggle账号
2. **创建新笔记本**：
   - 登录Kaggle后，点击顶部导航栏的"Notebooks"按钮
   - 点击右侧的"+ New Notebook"按钮
   - 选择"GPU T4 x2"作为加速硬件（推荐但不是必须，也可以使用其他GPU）

## 上传必要文件

1. **上传数据集**：
   - 在笔记本界面，点击右侧的"Add data"按钮
   - 选择"Upload"选项卡
   - 上传`train.txt`文件

2. **复制脚本内容**：
   - 将`kaggle_qlora_finetune.py`的内容复制到Kaggle笔记本的代码单元格中

## 安装依赖

在笔记本的第一个代码单元格中，执行以下安装命令（包括unsloth库，与原始脚本保持一致）：

```python
!pip install -q unsloth datasets peft transformers trl accelerate bitsandbytes
```

> 注意：unsloth库是一个优化的LLM微调库，可以显著加快训练速度并减少内存使用。脚本中已经包含了备用方案，如果unsloth不可用，会自动回退到标准transformers和peft库。

## 修改脚本配置（可选）

脚本已经与原始训练脚本保持了一致的参数配置，包括：

- **模型选择**：使用`Qwen/Qwen1.5-1.8B-Chat`
- **训练参数**：
  - `per_device_train_batch_size=4`
  - `gradient_accumulation_steps=4`
  - `num_train_epochs=3`
  - `learning_rate=2e-4`
  - `fp16=True`
  - `optim="adamw_8bit"`
- **LoRA参数**：
  - `r=16`（LoRA秩）
  - `lora_alpha=32`
  - 目标模块：q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

如果需要调整，根据GPU内存情况可以修改batch size或考虑使用更大的GPU实例。

## 运行训练

将脚本内容粘贴到新的代码单元格并运行。脚本会自动：

1. 加载并格式化医疗问答数据集（使用与原始脚本相同的处理逻辑）
2. 尝试使用unsloth库加载预训练模型和分词器（使用4-bit量化，与原始脚本保持一致）
3. 配置QLoRA参数（与原始脚本使用相同的参数设置）
4. 开始训练过程（使用与原始脚本相同的训练配置）
5. 训练完成后保存模型到与原始脚本相同的输出目录
6. 使用示例医疗问题测试模型

## 下载训练结果

训练完成后：

1. 在笔记本界面右侧，点击"Files"标签
2. 找到以下文件夹：
   - `./qlora_medical_results`：训练过程中保存的检查点
   - `./medical_qlora_model`：最终训练好的LoRA适配器
3. 右键点击文件夹，选择"Download"下载到本地

## 本地使用微调后的模型

下载模型后，可以在本地环境中使用以下代码加载：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 加载基础模型和分词器
base_model = "Qwen/Qwen1.5-1.8B-Chat"
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    load_in_4bit=True,
    device_map="auto",
    torch_dtype=torch.bfloat16
)
tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

# 加载LoRA适配器
lora_path = "./medical_qlora_model"  # 本地下载的模型路径
model = PeftModel.from_pretrained(model, lora_path)

# 使用模型生成回复
def generate_answer(question):
    prompt = f"<|im_start|>system\n您是一位专业的医疗问答助手。<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(
        inputs["input_ids"],
        max_new_tokens=200,
        temperature=0.7,
        top_p=0.95,
        do_sample=True
    )
    return tokenizer.decode(output[0], skip_special_tokens=False)
```

## Kaggle特定优化说明

1. **GPU利用**：脚本自动检测并使用可用的GPU，打印GPU信息帮助调试
2. **内存优化**：使用4-bit量化和梯度检查点减少内存占用
3. **双重兼容**：同时支持unsloth加速库和标准transformers库，确保在各种环境下都能运行
4. **数据集加载**：提供多种数据集加载方式，适应Kaggle不同的文件上传方式
5. **参数配置**：默认参数与原始脚本保持一致，确保训练效果相同
6. **混合精度**：使用fp16加速训练过程（与原始脚本保持一致）

## 常见问题排查

1. **CUDA内存不足**：
   - 减小`per_device_train_batch_size`到2
   - 确保已经选择了GPU加速器（如T4或P100）

2. **unsloth库安装失败**：
   - 脚本包含自动回退机制，会使用标准transformers库继续运行
   - 可以尝试更新pip后再安装：`!pip install --upgrade pip`

3. **模型加载错误**：
   - 确保依赖包正确安装
   - Kaggle通常提供稳定的互联网连接，可以访问Hugging Face

4. **数据集格式问题**：
   - 确保`train.txt`格式正确，每行包含一个JSON对象
   - JSON对象必须包含`context`和`target`字段
   - context字段格式应为：`问题：[问题内容]\n回答: `

5. **训练速度慢**：
   - 选择更高性能的GPU实例（如P100或V100）
   - 确保已经启用了4-bit量化和fp16训练

6. **文件路径问题**：
   - 在Kaggle中，上传的文件通常位于`/kaggle/input/[上传的数据集名称]/`目录下
   - 可以使用`!ls`命令查看当前目录下的文件

## 性能监控

在Kaggle中，可以通过以下方式监控训练性能：

1. **GPU使用情况**：笔记本顶部会显示GPU利用率和内存使用
2. **训练日志**：脚本输出会显示损失值和其他训练指标
3. **执行时间**：Kaggle会显示每个代码单元格的执行时间

---

祝您训练顺利！如有任何问题，可以查看Kaggle文档或相关模型的官方文档获取更多帮助。