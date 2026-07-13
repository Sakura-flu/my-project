# V1.2版本
# 1、实现了保存上下文到json文件中,每次启动时读取历史对话
# 2、将根目录路径、大模型连接配置项、历史上下文记录路径放到config.py里统一管理

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))



import os,json
from openai import OpenAI
from config import DEEPSEEK_API_KEY,HISTORY_FILE,MODEL_NAME,BASE_URL


# 连接云端大模型
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=BASE_URL)

# 存储对话记录
def save_conversation(messages):
    with open(HISTORY_FILE, "w", encoding="utf-8")as f:
        json.dump(MESSAGES, f, ensure_ascii=False, indent=2)
    

# 加载历史对话，每次开启对话时执行
def load_conversation():
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []



MESSAGES = load_conversation()
print("DeepSeek 对话已启动！可以开始对话了！")



# 循环对话，MESSAGES列表记录上下文
while True:

    user_input = input("你：")
    if user_input.lower() == 'exit':
        break

    # 记录用户的提问或指令
    MESSAGES.append({"role":"user", "content":user_input})

    # 将用户的输入发送给云端大模型
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages = MESSAGES
    )

    # 获取大模型的回答
    ai_response = response.choices[0].message.content

    print("\n")
    # 终端打印 AI 回答
    print(f"Deepseek: {ai_response}")

    # 记录AI的回复到 MESSAGES 列表
    MESSAGES.append({"role":"dassistant","content":ai_response})

    save_conversation(MESSAGES)

