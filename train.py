import json
from datasets import Dataset
from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForLanguageModeling

# 加载数据集
def load_dataset(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]
    # 转换为Alpaca格式: instruction, input, output
    formatted_data = []
    for item in data:
        # 提取问题部分作为instruction
        question = item['context'].split('问题：')[1].split('\n回答: ')[0]
        formatted_data.append({
            'instruction': question,
            'input': '',  # 该数据集没有额外输入
            'output': item['target']
        })
    return Dataset.from_list(formatted_data)

# 加载模型和分词器
model_name = "Qwen/Qwen1.5-1.8B-Chat"
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name,
    device_map="auto",
    load_in_4bit=True,
    use_gradient_checkpointing="unsloth",
)

# 配置QLORA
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

# 格式化提示词
def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    inputs       = examples["input"]
    outputs      = examples["output"]
    texts = []
    for instruction, input, output in zip(instructions, inputs, outputs):
        # Qwen格式: <|im_start|>system
        # 您是一位专业的医疗问答助手。<|im_end|>
        # <|im_start|>user
        # {instruction}<|im_end|>
        # <|im_start|>assistant
        # {output}<|im_end|>
        text = f"<|im_start|>system\n您是一位专业的医疗问答助手。<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
        texts.append(text)
    return {"text": texts}

# 加载并格式化数据
dataset = load_dataset("train.txt")
dataset = dataset.map(formatting_prompts_func, batched=True)

# 训练参数
training_args = TrainingArguments(
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    warmup_ratio=0.1,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=3407,
    output_dir="./qlora_results",
)

# 创建Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=model.peft_config,
    max_seq_length=1024,
    tokenizer=tokenizer,
    args=training_args,
    packing=False,
)

# 开始训练
trainer.train()

# 保存模型
model.save_pretrained("medical_qlora_model")