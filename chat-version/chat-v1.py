import os
from openai import OpenAI
from config import DEEPSEEK_API_KEY

# 连接云端大模型
client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com"
)

MESSAGES = []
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
        model="deepseek-chat",
        messages = MESSAGES
    )

    # 获取大模型的回答
    ai_response = response.choices[0].message.content

    print("\n")
    # 终端打印 AI 回答
    print(f"Deepseek: {ai_response}")

    # 记录AI的回复到 MESSAGES 列表
    MESSAGES.append({"role":"dassistant","content":ai_response})

