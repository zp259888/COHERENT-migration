import json
import os
import sys

import requests

api_key = os.environ.get("BIGMODEL_API_KEY", "").strip()
model = os.environ.get("BIGMODEL_MODEL", "").strip()

if not api_key or not model:
    sys.exit("请先设置 BIGMODEL_API_KEY 和 BIGMODEL_MODEL。")

if api_key.startswith("Bearer ") or api_key == "<token>":
    sys.exit("请输入原始 API Key，不要包含 Bearer 前缀或示例占位符。")

url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
}

payload = {
    "model": model,
    "messages": [
        {
            "role": "user",
            "content": "这是一次接口连通性测试，请只回复：连接成功",
        }
    ],
    "stream": False,
    "max_tokens": 1024,
}

try:
    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=(15, 180),
    )
except requests.RequestException as exc:
    sys.exit(f"请求未完成：{exc}")

print("HTTP 状态码：", response.status_code)

try:
    data = response.json()
except ValueError:
    print("服务器返回了非 JSON 内容：")
    print(response.text)
    sys.exit(1)

if response.status_code != 200 or "error" in data:
    print("错误详情：")
    print(json.dumps(data, ensure_ascii=False, indent=2))
    sys.exit(1)

choices = data.get("choices", [])
if not choices:
    print("返回内容中没有 choices：")
    print(json.dumps(data, ensure_ascii=False, indent=2))
    sys.exit(1)

message = choices[0].get("message", {})
print("模型回答：", message.get("content"))
print("结束原因：", choices[0].get("finish_reason"))
print("用量：", data.get("usage"))

if not message.get("content"):
    print("未收到最终回答，完整响应如下：")
    print(json.dumps(data, ensure_ascii=False, indent=2))
