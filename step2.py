import os
os.environ['HF_HOME'] = 'data/.cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ["CUDA_VISIBLE_DEVICES"] = "6"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import huggingface_hub
from torch.utils.data import Dataset
import numpy as np

# 1. 登录HF
huggingface_hub.login(token = os.getenv("HF_TOKEN"))

model_name = "openchat/openchat_3.5"  # 这里换成huggingface里的模型路径，比如寻找qwen等等
special_tokens = ["<|system|>", "<|user|>", "<|assistant|>"]
max_length = 2048
context_window = 3

generation_config = GenerationConfig.from_pretrained(
    model_name,
    temperature=0.5,
    do_sample=True,
    pad_token_id=0
)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

try:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
        generation_config=generation_config
    )
    model.resize_token_embeddings(len(tokenizer))
except Exception as e:
    print(f"模型加载失败: {e}, 尝试备用方案...")
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16,
        generation_config=generation_config
    )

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


# 修复后的 TurnByTurnDataset 类
class TurnByTurnDataset(Dataset):
    def __init__(self, original_dataset, tokenizer, max_length, context_window):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.context_window = context_window

        self.system_prompt = self._encode_with_truncation(
            "你是一个心理咨询策略规划助手，你的任务是根据来访者的历史对话和最新输入，进行来访者语言分析，判断咨询师应采取的策略并进行解释，最终给出回复示例。\n"
            "你只能在以下策略中进行选择:\n"
            "- 已知有8种被动策略："
            "'重述'\n '最小的鼓励'\n '情感反映'\n '认可和安慰'\n '回答'\n '面质'\n '自我暴露'\n '解释'\n"
            "- 4种主动问询策略："
            "'探询主观信息'\n '探询客观信息'\n '邀请探索（或采取）新行动'\n '邀请采用新视角'\n"
            "你需要输出以下格式：\n"
            "[用户语言分析]:(针对来访者的表达内容给出行为分析)[策略]: (策略名称)\n"
            "[策略解释]: (为什么选择该策略)\n"
            "[示例]: (咨询师可以如何亲切地回应)\n"
            "请仅使用上面提供的格式，并用中文输出内容，不要输出任何prompt说明。\n"
            "请注意，你推理的中间过程和prompt都不要输出，至少提供一种已有的策略名称，只能使用自然语言回复，不能有其他格式。此外，你需要明白你是在给咨询师提供建议，而不是直接回答来访者的问题，只能使用中文回答\n",
            max_tokens=max_length // 4
        )



        for idx, dialog in enumerate(original_dataset):
            print(f"\n========== 开始处理样本 {idx} ==========")
            self._process_dialog(dialog["conversations"], idx)

        self._validate_consistency()
        print(f"成功创建数据集，总样本数: {len(self.samples)}")

    def _encode_with_truncation(self, text, max_tokens):
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt"
        )["input_ids"][0]
        return encoded[:max_tokens]

    # 修复：过滤掉首轮非 user 的样本，并加入长度过滤
    def _process_dialog(self, conversations, dialog_index):
        # 明确只保留非 system 的内容，防止重复 system prompt
        turns = [turn for turn in conversations if turn["role"] != "system"]


        # 仅处理完整的user-assistant对，跳过奇数长度
        for i in range(1, len(turns), 2):
            if i >= len(turns):
                break

            input_ids = []
            labels = []
            text_buffer = []

            # 插入 system prompt（仅一次）
            system_prefix = "<|system|>\n"
            system_content = (
                 "你是一个心理咨询策略规划助手，你的任务是根据来访者的历史对话和最新输入，进行来访者语言分析，判断咨询师应采取的策略并进行解释，最终给出回复示例。\n"
            "你只能在以下策略中进行选择:\n"
            "- 已知有8种被动策略："
            "'重述'\n '最小的鼓励'\n '情感反映'\n '认可和安慰'\n '回答'\n '面质'\n '自我暴露'\n '解释'\n"
            "- 4种主动问询策略："
            "'探询主观信息'\n '探询客观信息'\n '邀请探索（或采取）新行动'\n '邀请采用新视角'\n"
            "你需要输出以下格式：\n"
            "[用户语言分析]:(针对来访者的表达内容给出行为分析)[策略]: (策略名称)\n"
            "[策略解释]: (为什么选择该策略)\n"
            "[示例]: (咨询师可以如何亲切地回应)\n"
            "请仅使用上面提供的格式，并用中文输出内容，不要输出任何prompt说明。\n"
            "请注意，你推理的中间过程和prompt都不要输出，至少提供一种已有的策略名称，只能使用自然语言回复，不能有其他格式。此外，你需要明白你是在给咨询师提供建议，而不是直接回答来访者的问题，只能使用中文回答\n"
           
            )
            
            '''
            system
            user
            gpt
            
            user
            gpt
            
            user
            gpt
            '''
            system_ids = self._encode_with_truncation(system_prefix + system_content + "\n", self.max_length // 4)
            input_ids.extend(system_ids.tolist())
            labels.extend([-100] * len(system_ids))
            text_buffer.append(system_prefix + system_content)

            # 上下文范围（不含当前 assistant 的回复）
            context_start = max(0, i - self.context_window * 2)
            context = turns[context_start:i+1]  # 包括当前 user turn

            for turn in context:
                prefix = f"<|{turn['role']}|>\n"
                content = turn["content"] + "\n"
                prefix_ids = self._encode_with_truncation(prefix, 64)
                content_ids = self._encode_with_truncation(content, self.max_length // 2)

                input_ids.extend(prefix_ids.tolist() + content_ids.tolist())
                if turn['role'] == 'assistant':
                    labels.extend([-100] * len(prefix_ids) + content_ids.tolist())
                else:
                    labels.extend([-100] * (len(prefix_ids) + len(content_ids)))

                text_buffer.append(prefix + content)

            total_len = len(input_ids)
            print(f"样本 {dialog_index}-{i//2} token 总长度: {total_len}")
            print("原始文本内容如下：")
            print("\n".join(text_buffer))

            # 截断并填充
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

    def _validate_consistency(self):
        for i, sample in enumerate(self.samples):
            for key in ["input_ids", "attention_mask", "labels"]:
                if sample[key].size(0) != self.max_length:
                    print(f"样本{i}的{key}长度错误: {sample[key].size(0)}")
                    raise ValueError("长度不一致")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# 9. 严格的collator
def strict_collator(features):
    batch = {
        "input_ids": torch.stack([f["input_ids"] for f in features]),
        "attention_mask": torch.stack([f["attention_mask"] for f in features]),
        "labels": torch.stack([f["labels"] for f in features])
    }
    return batch

# 10. 数据验证回调
class DataValidatorCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        print("\n=== 数据最终验证 ===")
        dataset = trainer.train_dataset
        sample = dataset[0]
        print("样本示例长度:", {k: v.size() for k, v in sample.items()})
        indices = np.random.choice(len(dataset), min(5, len(dataset)), replace=False)
        for idx in indices:
            sample = dataset[idx]
            assert sample["input_ids"].size(0) == max_length, f"样本{idx}长度错误"
        print(f"=== 验证通过，总样本数: {len(dataset)} ===")


# 11. 加载原始数据集
try:
    dataset = load_dataset("json", data_files="/dataset/dataset_sharegpt_train.json", split="train")
    print(f"原始数据集大小: {len(dataset)}")
except Exception as e:
    print(f"数据集加载失败: {e}")
    from datasets import Dataset
    dataset = Dataset.from_dict({
        "conversations": [
            [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！有什么可以帮您？"}]
        ]
    })

# 12. 构造处理后的训练集
train_dataset = TurnByTurnDataset(
    dataset,
    tokenizer,
    max_length=max_length,
    context_window=context_window
)

# 13. 训练参数【这里自己去调整参数设置】
training_args = TrainingArguments(
    output_dir="./turn_by_turn_results",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    num_train_epochs=3,
    max_grad_norm=0.5,
    warmup_ratio=0.1,
    logging_steps=10,
    save_strategy="steps",
    save_steps=500,
    fp16=True,
    remove_unused_columns=False,
    dataloader_num_workers=2,
    group_by_length=False,
    report_to="none",
    optim="paged_adamw_8bit",
    lr_scheduler_type="cosine"
)

# 14. 创建 Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=strict_collator,
    callbacks=[DataValidatorCallback()],
)

# 15. 执行训练
try:
    print("开始训练...")
    print(f"总样本数: {len(train_dataset)}")
    print(f"预计总步数: {len(train_dataset) // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)}")
    
    trainer.train()
    print("训练完成！")
    
    model.save_pretrained("./final_turn_by_turn_model_2.0")
    tokenizer.save_pretrained("./final_turn_by_turn_model_2.0")
    print("模型已保存到: ./final_turn_by_turn_model_2.0")
    
except Exception as e:
    print(f"训练过程中出错: {e}")
    trainer.save_model("./interrupted_turn_by_turn_model_2.0")
    print("已保存中断时的模型状态到: ./interrupted_turn_by_turn_model_2.0")
    raise e

# 
