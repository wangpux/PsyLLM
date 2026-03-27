import json
import os
from zhipuai import ZhipuAI

#提供的API可调用免费的glm-4-flash模型，仅供复现本实验时使用，请勿用作其他用途，若希望使用其他付费模型请更换为自己的API
def interpret_json_file(input_file: str, output_file: str):
    
    with open(input_file, 'r', encoding='utf-8') as f:
        need_annotation_data = json.load(f)
    
    prompt = """
    假设你现在是一名经验丰富的心理咨询师，需要标注并分析对话数据中的咨询师策略是否成功。现在先请你学习以下信息：\n

    咨询师策略(strategy)按主动/非主动划分，有以下类型：\n
    主动策略共4种：["探询主观信息", "探询客观信息", "邀请探索（或采取）新行动", "邀请采用新视角"]\n
    非主动策略共8种：["重述", "最小的鼓励", "情感反映", "认可和安慰", "回答", "面质", "自我暴露", "解释"]\n
    
    以下是对strategy所有类型的详细解释：\n
    "重述": 非主动策略，将来访者的表述以自己的话重述一遍，通常是为了确认或强调来访者的表达。\n
    "最小的鼓励": 非主动策略，通过简单的语言表达对来访者的关注，鼓励对方继续表达。\n
    "情感反映": 非主动策略，反馈来访者情感或感受，帮助来访者意识到其情绪状态。\n
    "认可和安慰": 非主动策略，对来访者的表达给予肯定和安慰，增加安全感。\n
    "回答": 非主动策略，咨询师直接回答来访者的问题或疑虑。\n
    "面质": 非主动策略，用委婉的方式向来访者表达质疑，但同时又维护来访者的面子。\n
    "自我暴露": 非主动策略，咨询师分享自己的经验或感受，以帮助来访者建立共鸣。\n
    "解释": 非主动策略，咨询师为来访者提供解释，帮助其理解某些问题或概念。\n
    "探询主观信息": 主动策略，询问来访者的内心想法、感受、动机等。\n
    "探询客观信息": 主动策略，询问来访者关于事实或外部事件的具体信息。\n
    "邀请探索（或采取）新行动": 主动策略，鼓励来访者探索或采取新可能性或行动方案。\n
    "邀请采用新视角": 主动策略，引导来访者从不同角度看待问题，改变他们的思维模式。\n

    来访者反应(label)按积极/消极划分，有以下类型：\n
    积极反应共4种：["提供信息", "认可", "合理的请求", "扩展"]\n
    消极反应共6种：["自我批评或无望", "防卫个人观点", 表达困惑", "重构（重构观点或行为改变）", "讽刺性的回答", "转移话题"]\n
    
    以下是对label所有类型的详细解释：\n
    "提供信息": 积极的反应，来访者分享新的信息，或者描述他们的观点、经验等。\n
    "认可": 积极的反应，来访者对咨询师的表述或建议表示认可。\n
    "合理的请求": 积极的反应，来访者提出合理的请求或请求咨询师进一步解释。\n
    "扩展": 积极的反应，来访者对话题进行了扩展或提供了更多的细节。\n
    "自我批评或无望": 消极的反应，来访者批评自己，表达自责，或者对自己感到没有希望。\n
    "防卫个人观点": 消极的反应，来访者坚持自己的观点，并拒绝接受其他意见。\n
    "表达困惑": 消极的反应，来访者对某个问题感到困惑或不确定、不理解。\n
    "重构（重构观点或行为改变）": 消极的反应，来访者对某些观点或问题进行重新解释或改变原有的行为。\n
    "讽刺性的回答": 消极的反应，来访者的回应带有讽刺性或挖苦。\n
    "转移话题": 消极的反应，来访者避免讨论当前话题，转而谈论其他事情。\n

    要求：\n
    1.为原数据集增加一个"interpretation"字段，当遇到"role"为"咨询师"时解释为什么采用当前的策略，
        当遇到"role": "来访者"时，分析刚才咨询师的策略为什么导致了来访者的积极/消极反应。\n
    2.分析咨询师策略是否成功，并将你的分析输出到"interpretation"字段，当"来访者"对应的label为4种积极反应之一，表明对应的咨询师策略是成功的，否则表明该策略失败。\n
    3.请在"咨询师"的"interpretation"说明为什么要使用这一策略，当对应的"strategy"属于主动策略时，说明此时为何采用主动策略。\n
    4.除了增加"interpretation"字段外，不要改变数据集的其他任何内容或格式。\n
    以下是一个成功的标注案例：\n
    {
        "role": "咨询师",
        "content": "嗯，想考计算机专业的研究生的原因是什么？",
        "strategy": "探询主观信息",
        "index": 7,
        "interpretation":采用这一主动问询的策略有助于来访者深入思考并明确自己的动机，帮助他们深入挖掘内在的动机和需求。      
    },
    {
        "role": "来访者",
        "content": "我想是因为好找工作吧",
        "label": "提供信息",
        "index": 8,
        "interpretation": 来访者对主动问询产生了积极反应，分享了他在专业选择上的时机考虑，不仅揭示了其决策过程中的关键因素，也为咨询师提供了深入理解其动机和价值观的重要信息。
    },
    """

    client = ZhipuAI(api_key="fdaa6f32efa44e2eb1643dfe1551cc83.aZu9M0LMsl4vTIOS")

    all_annotated_data = []
    for conversation in need_annotation_data:
        prompt_user = f"\n{json.dumps(conversation, ensure_ascii=False)}"
        
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": prompt_user},
            ],
            stream=True
        )
        
        full_response = ""
        for chunk in response:
            if hasattr(chunk, 'choices') and chunk.choices:
                delta = chunk.choices[0].delta
                if hasattr(delta, 'content') and delta.content:
                    full_response += delta.content
        
        start_marker = '{'
        end_marker = '}'
        start_index = full_response.find(start_marker)
        end_index = full_response.rfind(end_marker) + 1
        if start_index == -1 or end_index == 0:
            raise ValueError("JSON结构有误")
        
        json_content = full_response[start_index:end_index]
        data_dict = json.loads(json_content)
        
        all_annotated_data.append(data_dict)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_annotated_data, f, ensure_ascii=False, indent=4)

    print(f"{output_file}标注完成！")



input_file = f'/nfs/projects/ChallengeCup/datapre/soulchat2.0_annotate.json'
output_file = f'/nfs/projects/ChallengeCup/datapre/soulchat2.0_interpret.json'
try:
    interpret_json_file(input_file, output_file)
except Exception as e:
    print(f"Error! {input_file}: {e}")