import os
os.environ['HF_HOME'] = 'data/.cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    TrainerCallback,
    GenerationConfig
)
from datasets import load_dataset, Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import huggingface_hub
from torch.utils.data import Dataset as TorchDataset
import numpy as np

# 1. 登录Hugging Face
huggingface_hub.login(token = os.getenv("HF_TOKEN"))

# 2. 模型配置（Qwen 7B）
model_name = "Qwen/Qwen1.5-7B-Chat"
special_tokens = ["<|system|>", "<|user|>", "<|assistant|>"]
max_length = 2048  # 上下文长度

# 3. 量化配置
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# 4. 加载Tokenizer和模型
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

generation_config = GenerationConfig.from_pretrained(
    model_name,
    temperature=0.3,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)
model.resize_token_embeddings(len(tokenizer))

# 5. 准备模型 LoRA
model = prepare_model_for_kbit_training(model)
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.1,
    bias="lora_only",
    task_type="CAUSAL_LM",
    modules_to_save=["lm_head"]
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# 6. 严格长度控制数据集类
class StrictDialogueDataset(TorchDataset):
    def __init__(self, original_dataset, tokenizer, max_length):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        system_content = (
            "你是一个心理咨询策略规划助手，你的任务是根据来访者的表达内容，判断咨询师应采取的策略。\n"
            "你需要输出以下格式：\n"
            "[用户语言分析]: ...\n[策略]: ...\n[策略解释]: ...\n[示例]: ...\n"
            "请仅使用上面提供的格式，并用中文输出内容，不要输出任何prompt说明。"
        )
        self.system_prompt = self._strict_encode(system_content, max_length // 4)

        for dialog in original_dataset:
            self._process_dialog(dialog["conversations"])

        self._final_validation()

    def _strict_encode(self, text, max_tokens):
        encoded = self.tokenizer(
            text, add_special_tokens=False, truncation=True, max_length=max_tokens, return_tensors="pt"
        )["input_ids"][0]
        return encoded[:max_tokens]

    def _process_dialog(self, conversations):
        turns = conversations[1:]
        current_chunk = list(self.system_prompt.tolist())
        current_labels = [-100] * len(self.system_prompt)

        for turn in turns:
            prefix = f"<|{turn['role']}|>\n"
            content = turn["content"] + "\n"
            prefix_ids = self._strict_encode(prefix, 128)
            content_ids = self._strict_encode(content, self.max_length // 2)

            if len(current_chunk) + len(prefix_ids) + len(content_ids) > self.max_length:
                self._save_chunk(current_chunk, current_labels)
                current_chunk = list(self.system_prompt.tolist())
                current_labels = [-100] * len(self.system_prompt)

            current_chunk.extend(prefix_ids.tolist() + content_ids.tolist())
            current_labels.extend(
                [-100] * len(prefix_ids) + (
                    content_ids.tolist() if turn["role"] == "assistant" else [-100] * len(content_ids)
                )
            )

        if current_chunk:
            self._save_chunk(current_chunk, current_labels)

    def _save_chunk(self, input_ids, labels):
        input_ids = input_ids[:self.max_length]
        labels = labels[:self.max_length]
        pad_len = self.max_length - len(input_ids)
        input_ids += [self.tokenizer.pad_token_id] * pad_len
        labels += [-100] * pad_len
        attention_mask = [1] * (self.max_length - pad_len) + [0] * pad_len

        self.samples.append({
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels)
        })

    def _final_validation(self):
        for i in range(len(self.samples)):
            for key in ["input_ids", "attention_mask", "labels"]:
                if self.samples[i][key].size(0) != self.max_length:
                    self.samples[i][key] = self.samples[i][key][:self.max_length]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

# 7. collator
def strict_collator(features):
    return {
        "input_ids": torch.stack([f["input_ids"] for f in features]),
        "attention_mask": torch.stack([f["attention_mask"] for f in features]),
        "labels": torch.stack([f["labels"] for f in features])
    }

# 8. 校验Callback
class DataValidatorCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        dataset = trainer.train_dataset
        for i in np.random.choice(len(dataset), min(5, len(dataset)), replace=False):
            sample = dataset[i]
            assert sample["input_ids"].size(0) == max_length
            assert sample["attention_mask"].size(0) == max_length
            assert sample["labels"].size(0) == max_length
        print("✔ 数据格式校验通过")

# 9. 加载数据
try:
    dataset = load_dataset("json", data_files="dataset_sharegpt_train.json", split="train")
    if len(dataset) > 2000:
        dataset = dataset.select(range(2000))
except Exception as e:
    print(f"数据集加载失败: {e}")
    dataset = Dataset.from_dict({
        "conversations": [
            [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！有什么可以帮您？"}]
        ]
    })

# 10. 准备数据集
train_dataset = StrictDialogueDataset(dataset, tokenizer, max_length)

# 11. 训练参数
training_args = TrainingArguments(
    output_dir="./qwen7b_finetune_output",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,
    num_train_epochs=3,
    max_grad_norm=0.5,
    warmup_ratio=0.1,
    logging_steps=10,
    save_strategy="steps",
    save_steps=100,
    fp16=True,
    remove_unused_columns=False,
    dataloader_num_workers=2,
    group_by_length=False,
    report_to="none",
    optim="paged_adamw_8bit",
    lr_scheduler_type="cosine"
)

# 12. Trainer 实例
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=strict_collator,
    callbacks=[DataValidatorCallback()]
)

# 13. 开始训练
try:
    trainer.train()
    model.save_pretrained("./final_qwen7b_model")
    tokenizer.save_pretrained("./final_qwen7b_model")
    print(" 训练完成，模型保存在 ./final_qwen7b_model")
except Exception as e:
    print(f"训练出错: {e}")
    trainer.save_model("./interrupted_qwen7b_model")
    raise
