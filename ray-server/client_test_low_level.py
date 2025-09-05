# client_test_low_level.py
import httpx
import time

# 定义服务地址和我们的自定义API端点
SERVER_URL = "http://localhost:8000"
ENDPOINT = "/generate"

# 准备请求数据
# 注意：这次我们直接将参数作为查询参数或请求体的一部分，而不是OpenAI格式
params = {
    "prompt": "你好，请介绍一下你自己",
    "max_tokens": 100,
    "temperature": 0.5,
}

print("正在向自定义模型服务发送请求...")
print(f"URL: {SERVER_URL}{ENDPOINT}")
print(f"参数: {params}")

start_time = time.time()

try:
    # 使用httpx发送POST请求
    # FastAPI会将URL查询参数自动匹配到函数的参数
    response = httpx.post(f"{SERVER_URL}{ENDPOINT}", params=params, timeout=120.0)
    response.raise_for_status() # 检查是否有HTTP错误
    
    data = response.json()
    
    end_time = time.time()
    
    print("\n模型返回结果:")
    print("-----------")
    print(data.get("generated_text", "没有收到有效文本。"))
    print("-----------")
    print(f"请求耗时: {end_time - start_time:.2f} 秒")

except httpx.HTTPError as e:
    print(f"请求失败: {e}")