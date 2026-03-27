import os
os.environ['HF_HOME'] = 'data/.cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline,
    GenerationConfig
)
from peft import PeftModel
import huggingface_hub

huggingface_hub.login(token = os.getenv("HF_TOKEN"))

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, PeftConfig
import torch
import os

def load_model(model_path: str, use_quantization: bool = True):
    try:
        # 先加载 tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        # 加入特殊tokens（和微调时保持一致）
        special_tokens = {
            "additional_special_tokens": ["<|system|>", "<|user|>", "<|assistant|>"]
        }
        tokenizer.add_special_tokens(special_tokens)

        # 读取 LoRA 配置（自动获取 base_model 名字）
        peft_config = PeftConfig.from_pretrained(model_path)
        base_model_name = peft_config.base_model_name_or_path

        # 设置量化配置
        bnb_config = None
        if use_quantization and torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True
            )

        # 加载 base model 并扩展 embedding
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            quantization_config=bnb_config
        )

        # 扩展词表
        base_model.resize_token_embeddings(len(tokenizer))

        # 加载 LoRA 微调权重 这里是为了查看是否微调成功
        model = PeftModel.from_pretrained(base_model, model_path)
        print('模型输出:')
        print(model)
        model.eval()

        return model, tokenizer

    except Exception as e:
        print(f"加载模型失败: {e}")
        raise



def create_chat_pipeline(model, tokenizer):
    generation_config = GenerationConfig(
        max_new_tokens=512,
        do_sample=True,
        temperature=0.0,
        top_p=0.9,
        repetition_penalty=1.2,
        pad_token_id=tokenizer.pad_token_id
    )

    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        generation_config=generation_config
    )

def format_prompt(history, user_input, system_prompt):
    """
    构造prompt结构：system + 历史3轮对话 + 当前user + assistant标签
    """
    messages = [f"<|system|>\n{system_prompt.strip()}"]
    
    for turn in history[-6:]:  # 3轮历史对话，每轮 user + assistant 共两项
        messages.append(f"<|{turn['role']}|>\n{turn['content'].strip()}")
    
    messages.append(f"<|user|>\n{user_input.strip()}")
    messages.append("<|assistant|>")
    
    return "\n".join(messages)


import re

def extract_response_fields(text):
    """
    从模型生成文本中提取 [用户语言分析] / [策略] / [策略解释] / [示例] 四个字段
    """
    fields = {
        "用户语言分析": "",
        "策略": "",
        "策略解释": "",
        "示例": ""
    }

    # 正则匹配每一个字段，捕获 : 后直到换行或文本结束
    for key in fields:
        pattern = rf"\[{key}\]:\s*(.+?)(?:\n|\Z)"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            fields[key] = match.group(1).strip()

    return fields

def chat_loop(model, tokenizer):
    history = []
    system_prompt = '''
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
           
'''

    print("欢迎使用心理咨询模型，对话开始，输入 'exit' 退出\n")
    
    while True:
        user_input = input("你：")
        if user_input.lower() in ["exit", "quit"]:
            break

        # 构建prompt
        prompt_parts = [f"<|system|>\n{system_prompt}"]
        for msg in history[-6:]:  # 保留最近3轮 因为一问一答 2×3=6
            prompt_parts.append(f"<|{msg['role']}|>\n{msg['content']}")
        prompt_parts.append(f"<|user|>\n{user_input}")
        prompt_parts.append("<|assistant|>")
        full_prompt = "\n".join(prompt_parts)

        inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)

        generation_output = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id
        )

        
        raw_output = tokenizer.decode(generation_output[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        fields = extract_response_fields(raw_output)

        # 组合最终输出
        response_text = "\n".join([
            f"[用户语言分析]: {fields['用户语言分析']}",
            f"[策略]: {fields['策略']}",
            f"[策略解释]: {fields['策略解释']}",
            f"[示例]: {fields['示例']}",
        ])

        print(f"\n助手：\n{response_text.strip()}\n")

        # 更新历史
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": response_text.strip()})



if __name__ == "__main__":
    model, tokenizer = load_model("./final_strict_model_qwen3b")  # LoRA已正确加载
    print(f"模型设备: {next(model.parameters()).device}")
    chat_loop(model, tokenizer)
