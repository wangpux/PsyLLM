import json
import os
from zhipuai import ZhipuAI

def annotate_json_file(input_file: str, output_file: str):
    
    with open(input_file, 'r', encoding='utf-8') as f:
        need_annotation_data = json.load(f)
    
    prompt = """
    假设你现在是一名心理咨询师，需要为对话数据进行咨询师策略和来访者反应标签的标注。现在请你学习以下信息：\n

    咨询师策略(strategy)有以下类型：\n
    {"重述", "最小的鼓励", "情感反映", "认可和安慰", "回答", "面质", "自我暴露", "解释",
    "探询主观信息", "探询客观信息", "邀请探索（或采取）新行动", "邀请采用新视角"}\n
    以下是对strategy所有类型的详细解释：\n
    "重述": 将来访者的表述以自己的话重述一遍，通常是为了确认或强调来访者的表达。\n
    "最小的鼓励": 通过简单的语言表达对来访者的关注，鼓励对方继续表达。\n
    "情感反映": 反馈来访者情感或感受，帮助来访者意识到其情绪状态。\n
    "认可和安慰": 对来访者的表达给予肯定和安慰，增加安全感。\n
    "回答": 咨询师直接回答来访者的问题或疑虑。\n
    "面质": 用委婉的方式向来访者表达质疑，但同时又维护来访者的面子。\n
    "自我暴露": 咨询师分享自己的经验或感受，以帮助来访者建立共鸣。\n
    "解释": 咨询师为来访者提供解释，帮助其理解某些问题或概念。\n
    "探询主观信息": 询问来访者的内心想法、感受、动机等。\n
    "探询客观信息": 询问来访者关于事实或外部事件的具体信息。\n
    "邀请探索（或采取）新行动": 鼓励来访者探索或采取新可能性或行动方案。\n
    "邀请采用新视角": 引导来访者从不同角度看待问题，改变他们的思维模式。\n

    来访者反应(label)有以下类型：\n
    {"提供信息", "认可", "合理的请求", "扩展","自我批评或无望","防卫个人观点",
    "表达困惑", "重构（重构观点或行为改变）", "讽刺性的回答", "转移话题"}\n
    以下是对label所有类型的详细解释：\n
    "提供信息": 来访者分享新的信息，或者描述他们的观点、经验等。\n
    "认可": 来访者对咨询师的表述或建议表示认可。\n
    "合理的请求": 来访者提出合理的请求或请求咨询师进一步解释。\n
    "扩展": 来访者对话题进行了扩展或提供了更多的细节。\n
    "自我批评或无望": 来访者批评自己，表达自责，或者对自己感到没有希望。\n
    "防卫个人观点": 来访者坚持自己的观点，并拒绝接受其他意见。\n
    "表达困惑": 来访者对某个问题感到困惑或不确定、不理解。\n
    "重构（重构观点或行为改变）": 来访者对某些观点或问题进行重新解释或改变原有的行为。\n
    "讽刺性的回答": 来访者的回应带有讽刺性或挖苦。\n
    "转移话题": 来访者避免讨论当前话题，转而谈论其他事情。\n

    要求：
    1.待标注数据的strategy和label均为"无", 请从我提供的类型中选择至少一种替代原本的"无"。\n
    2.请根据以上信息和下面示例数据的内容, 必须为每条对话都标注上策略（strategy）或标签（label）。\n
    示例数据内容如下：\n

    {
        "conversation": [
            {
                "role": "来访者",
                "content": "心理咨询师，您好，我最近发现自己有社交恐惧症，很害怕与人打交道，尤其是面对陌生人。此外，我在工作中需要经常上台演讲，但每次都会因为紧张而大脑一片空白，无法正常表达。我很苦恼，希望您能帮助我解决这个问题。",
                "label": "提供信息",
                "index": 1,
            },
            {
                "role": "咨询师",
                "content": "您好，感谢您来寻求帮助。首先，我想了解一下，您这种社交恐惧和演讲紧张的情况是从什么时候开始的？能跟我详细描述一下吗？",
                "strategy": "探询客观信息",
                "index": 2,
            },
            {
                "role": "来访者",
                "content": "我记得这种现象是从初中时期开始的。那时候我遭受了一些欺凌，导致我在面对陌生人时总是感到紧张和害怕。上台演讲的话，我总是担心自己会出丑，所以紧张得无法正常表现。",
                "label": "提供信息",
                "index": 3,
            },
        ]
    },
    """
    
    client = ZhipuAI(api_key="fdaa6f32efa44e2eb1643dfe1551cc83.aZu9M0LMsl4vTIOS")

    all_annotated_data = []

    #num=0
    for conversation in need_annotation_data:

        '''        # 调整json数据项要处理的个数
                if num>1:
                    break
                num+=1'''
        prompt_user = f"\n待标注数据:\n{json.dumps(conversation, ensure_ascii=False)}"
        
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
        print(data_dict)
        all_annotated_data.append(data_dict)

    with open(output_file, 'w', encoding='utf-8') as f:

        json.dump(all_annotated_data, f, ensure_ascii=False, indent=4)
        

    print(f"{output_file}标注完成！")


input_file = f'/nfs/projects/ChallengeCup/datapre/soulchat2.0.json'
output_file = f'/nfs/projects/ChallengeCup/datapre/soulchat2.0_annotate.json'
try:
    annotate_json_file(input_file, output_file)
except Exception as e:
    print(f"Error! {input_file}: {e}")