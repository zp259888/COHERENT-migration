import requests

url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

payload = {
    "model": "glm-5.3-flash",  # 以控制台显示的模型ID为准
    "messages": [
        {
            "role": "system",
            "content": "你是编程助手，擅长写简洁高效的代码。"
        },
        {
            "role": "user",
            "content": "写一个 Python 函数，计算斐波那契数列第 n 项。"
        }
    ],
    "stream": False,
    "temperature": 1
}

headers = {
    "Authorization": "Bearer 69a72f25736b473487a2adae6ed25f71.uyEpyMVYX5K0IznF",  # 修改这里
    "Content-Type": "application/json"
}

response = requests.post(
    url,
    json=payload,
    headers=headers,
    timeout=120
)

print("HTTP状态码：", response.status_code)
print(response.text)
