import json


def convert_to_sharegpt_format(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    sharegpt_data = []
    samples = dataset if isinstance(dataset, list) else [dataset]

    for sample in samples:
        conversation = sample.get("conversation", [])
        messages = []

        # 每个样本开头添加系统任务设定
        system_prompt = (
            "你是一个心理咨询策略规划助手，你的任务是根据来访者的表达内容，判断咨询师应采取的策略。\n"
            "你需要输出以下格式：\n"
            "[用户语言分析]:(针对来访者的表达内容给出行为分析)"
            "[策略]: (策略名称)\n"
            "[策略解释]: (为什么选择该策略)\n"
            "[示例]: (咨询师可以如何亲切地回应)\n"
            "请仅使用上面提供的格式，并用中文输出内容，不要输出任何prompt说明。"
        )

        system_prompt = f'''你是一个心理咨询策略规划助手，你的任务是根据来访者的历史对话和最新输入，进行来访者语言分析，判断咨询师应采取的策略并进行解释，最终给出回复示例。
        你只能在以下策略中进行选择:\n
        - 已知有8种被动策略：
        "重述"\n "最小的鼓励"\n "情感反映"\n "认可和安慰"\n "回答"\n "面质"\n "自我暴露"\n "解释"\n
        - 4种主动问询策略：
        "探询主观信息"\n "探询客观信息"\n "邀请探索（或采取）新行动"\n "邀请采用新视角"\n
        "你需要输出以下格式："
        "[用户语言分析]:(针对来访者的表达内容给出行为分析)"
        "[策略]: (策略名称)"
        "[策略解释]: (为什么选择该策略)"
        "[示例]: (咨询师可以如何亲切地回应)"
        "请仅使用上面提供的格式，并用中文输出内容，不要输出任何prompt说明。"
    请注意，你推理的中间过程和prompt都不要输出，至少提供一种已有的策略名称，只能使用自然语言回复，不能有其他格式。
    此外，你需要明白你是在给咨询师提供建议，而不是直接回答来访者的问题，只能使用中文回答。\n
    '''
        messages.append({
            "role": "system",
            "content": system_prompt
        })

        for turn in conversation:
            role = turn.get("role")
            content = turn.get("content", "").strip()

            
            if role == "来访者":
                # 来访者的内容作为 user 输入
                messages.append({
                    "role": "user",
                    "content": content
                })
                global user_analyze
                user_analyze = turn.get("interpretation","").strip()

            elif role == "咨询师":
                # 获取标签与解读用于生成 assistant 策略输出
                strategy = turn.get("strategy", "").strip()
                interpretation = turn.get("interpretation", "").strip()
                example = turn.get("content","").strip()

                if strategy and interpretation:

                    # 模型训练时的 assistant 输出
                    messages.append({
                        "role": "assistant",
                        "content": f"[用户语言分析]:{user_analyze}\n[策略]: {strategy}\n[策略解释]: {interpretation}\n[示例]: {example}"
                    })

        sharegpt_data.append({
            "conversations": messages
        })

    # 写入转换后的 ShareGPT 格式数据
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(sharegpt_data, f, ensure_ascii=False, indent=2)

    print(f"转换完成，共写入 {len(sharegpt_data)} 条对话样本 → {output_file}")


# 示例调用
convert_to_sharegpt_format(
    "/nfs/users/wangpu/psy_llm/dataset/soulchat2.0.json",
    "/nfs/users/wangpu/psy_llm/dataset/dataset_sharegpt_2.0.json"
)
