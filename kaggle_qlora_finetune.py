# 这是为Kaggle环境优化的QLoRA微调脚本
# 注意：在Kaggle笔记本中，首先执行以下安装命令：
# !pip install -q unsloth datasets peft transformers trl accelerate bitsandbytes

import os
import json
import torch
from datasets import Dataset, load_dataset
from transformers import TrainingArguments, AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import bitsandbytes as bnb

def print_gpu_info():
    """打印GPU信息，帮助调试"""
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"GPU {i}内存: {torch.cuda.get_device_properties(i).total_memory / (1024**3):.2f} GB")
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"PyTorch版本: {torch.__version__}")

# 加载和格式化数据集（与原始脚本保持一致）
def load_and_format_dataset(file_path):
    """加载并格式化医疗问答数据集"""
    print(f"加载数据集: {file_path}")
    # 首先尝试直接读取文件（与原始脚本一致）
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = [json.loads(line.strip()) for line in f if line.strip()]
    except FileNotFoundError:
        # 如果直接读取失败，尝试作为Kaggle数据集加载
        print(f"直接读取失败，尝试作为Kaggle数据集加载: {file_path}")
        try:
            data_files = {"train": file_path}
            dataset = load_dataset('json', data_files=data_files)
            data = dataset["train"].to_list()
        except Exception as e:
            raise FileNotFoundError(f"无法找到或加载数据集: {file_path}") from e
    
    # 转换为Alpaca格式（与原始脚本逻辑保持一致）
    formatted_data = []
    for item in data:
        try:
            # 提取问题部分作为instruction
            question = item['context'].split('问题：')[1].split('\n回答: ')[0]
            formatted_data.append({
                'instruction': question,
                'input': '',  # 该数据集没有额外输入
                'output': item['target']
            })
        except Exception as e:
            print(f"处理数据项时出错: {e}")
    
    print(f"成功格式化 {len(formatted_data)} 条数据")
    return Dataset.from_list(formatted_data)

# 格式化提示词
def formatting_prompts_func(examples):
    """将数据集格式化为Qwen模型的输入格式"""
    instructions = examples["instruction"]
    inputs = examples["input"]
    outputs = examples["output"]
    texts = []
    
    for instruction, input_text, output in zip(instructions, inputs, outputs):
        # Qwen格式的聊天模板
        if input_text:
            message = f"<|im_start|>system\n您是一位专业的医疗问答助手。<|im_end|>\n<|im_start|>user\n{instruction}\n{input_text}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
        else:
            message = f"<|im_start|>system\n您是一位专业的医疗问答助手。<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
        texts.append(message)
    
    return {"text": texts}

def find_all_linear_names(model):
    """查找模型中所有的线性层，用于LoRA目标模块"""
    cls = bnb.nn.Linear4bit
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])
    
    if 'lm_head' in lora_module_names:
        lora_module_names.remove('lm_head')
    
    # 确保包含关键注意力和MLP层
    default_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    for module in default_modules:
        lora_module_names.add(module)
    
    return list(lora_module_names)

def create_and_prepare_model(model_name="Qwen/Qwen1.5-1.8B-Chat"):
    """创建并准备用于QLoRA微调的模型"""
    print(f"加载模型: {model_name}")
    
    # 尝试使用unsloth库（与原始脚本保持一致）
    try:
        from unsloth import FastLanguageModel
        print("使用unsloth库加载模型")
        
        # 使用unsloth加载模型（与原始脚本逻辑保持一致）
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name,
            device_map="auto",
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )
        
        # 配置QLORA（与原始脚本参数保持一致）
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,  # LoRA秩
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            use_gradient_checkpointing=True,
            random_state=3407,
            use_rslora=False,
            loftq_config=None,
        )
        
        print("使用unsloth配置完成")
    except ImportError:
        # 如果unsloth不可用，使用标准transformers和peft库
        print("unsloth库不可用，使用标准transformers和peft库")
        
        # 加载模型和分词器
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            load_in_4bit=True,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            quantization_config={
                "load_in_4bit": True,
                "bnb_4bit_compute_dtype": torch.bfloat16,
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_quant_type": "nf4",
            },
        )
        
        # 准备模型用于kbit训练
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        
        # 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"  # 对于训练，我们希望在右侧填充
        
        # 配置LoRA（使用与原始脚本相同的参数）
        peft_config = LoraConfig(
            r=16,  # LoRA秩
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        # 应用LoRA配置
        model = get_peft_model(model, peft_config)
    
    # 打印可训练参数
    model.print_trainable_parameters()
    
    return model, tokenizer

def create_training_args():
    """创建训练参数配置（与原始脚本保持一致）"""
    # 在Kaggle上，output_dir应该设置为可写入的路径
    output_dir = "./qlora_results"  # 保持与原始脚本相同的输出目录名
    os.makedirs(output_dir, exist_ok=True)
    
    # 使用与原始脚本相同的训练参数
    return TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=4,  # 与原始脚本保持一致
        gradient_accumulation_steps=4,  # 与原始脚本保持一致
        warmup_ratio=0.1,  # 与原始脚本保持一致
        num_train_epochs=3,  # 使用epochs而不是steps，与原始脚本保持一致
        learning_rate=2e-4,  # 与原始脚本保持一致
        fp16=True,  # 与原始脚本保持一致
        logging_steps=10,  # 与原始脚本保持一致
        optim="adamw_8bit",  # 与原始脚本保持一致
        weight_decay=0.01,  # 与原始脚本保持一致
        lr_scheduler_type="linear",  # 与原始脚本保持一致
        seed=3407,  # 与原始脚本保持一致
        save_strategy="epoch",  # 按epoch保存，更适合使用num_train_epochs的情况
        report_to="none",  # 在Kaggle中通常不需要报告到外部服务
    )

def train_model():
    """主训练函数"""
    # 打印GPU信息
    print_gpu_info()
    
    # 加载数据集
    dataset = load_and_format_dataset("train.txt")
    
    # 格式化数据集
    dataset = dataset.map(formatting_prompts_func, batched=True)
    
    # 准备模型和分词器
    model, tokenizer = create_and_prepare_model()
    
    # 创建训练参数
    training_args = create_training_args()
    
    # 创建Trainer（添加peft_config参数，与原始脚本保持一致）
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=model.peft_config if hasattr(model, 'peft_config') else None,
        max_seq_length=1024,
        tokenizer=tokenizer,
        args=training_args,
        packing=False,
        dataset_text_field="text",
    )
    
    # 开始训练
    print("开始训练...")
    trainer.train()
    
    # 保存模型（与原始脚本保持一致的输出目录）
    output_dir = "medical_qlora_model"
    os.makedirs(output_dir, exist_ok=True)
    print(f"保存模型到: {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print("训练完成！")
    return model, tokenizer

def test_model(model, tokenizer, test_question="Barrett食管的并发症有哪些？"):
    """测试微调后的模型"""
    print(f"\n测试模型响应: {test_question}")
    
    # 构建输入提示
    prompt = f"<|im_start|>system\n您是一位专业的医疗问答助手。<|im_end|>\n<|im_start|>user\n{test_question}<|im_end|>\n<|im_start|>assistant\n"
    
    # 生成响应
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # 使用generate生成文本
    with torch.no_grad():
        output = model.generate(
            inputs["input_ids"],
            max_new_tokens=200,
            temperature=0.7,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # 解码生成的文本
    response = tokenizer.decode(output[0], skip_special_tokens=False)
    
    # 提取助手回复部分
    try:
        assistant_response = response.split("<|im_start|>assistant\n")[1].split("<|im_end|>")[0]
    except IndexError:
        assistant_response = response
    
    print(f"模型回复: {assistant_response}")
    return assistant_response

# 主函数
if __name__ == "__main__":
    # 训练模型
    model, tokenizer = train_model()
    
    # 测试一些问题
    test_questions = [
        "Barrett食管的并发症有哪些？",
        "小儿亚硝酸盐中毒的并发症是什么？",
        "如何治疗急性上消化道出血？"
    ]
    
    for question in test_questions:
        test_model(model, tokenizer, question)
    
    print("\n注意：在Kaggle中，训练完成后可以将模型下载到本地使用。")
    print("使用方法：")
    print("1. 点击'Add data'按钮，然后选择'Upload'上传train.txt文件")
    print("2. 在代码单元格中首先运行: !pip install -q unsloth datasets peft transformers trl accelerate bitsandbytes")
    print("3. 将此脚本内容复制到代码单元格并运行")
    print("4. 训练完成后，可以通过右侧面板下载保存的模型")