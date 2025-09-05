import requests
import json
from datetime import datetime

# --- 配置 ---
# vLLM 服务器的地址
SERVER_URL = "http://localhost:8000/generate"

# --- Main ---
def run_tests():
    """运行所有测试并将结果保存到文件。"""

    # 创建一个带时间戳的唯一文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"/home/ycy/repostories/llm/inference-system/vllm-server/vllm_output_{timestamp}.txt"
    print(f"测试开始，结果将保存在: {output_filename}\n")

    # 在一个文件中记录所有测试结果
    with open(output_filename, "w", encoding="utf-8") as f:
        # --- 测试 1: 非流式请求 ---
        f.write("="*20 + " 测试 1: 非流式请求 " + "="*20 + "\n\n")
        print("--- 开始测试 1: 非流式请求 ---")
        
        payload_non_stream = {
            "prompt": "The sun is shining and the birds are",
            "max_tokens": 50,
            "temperature": 0.8,
            "stream": False # 明确指定不使用流式
        }
        
        f.write(f"请求内容:\n{json.dumps(payload_non_stream, indent=2)}\n\n")
        
        try:
            response_text = test_non_streaming(payload_non_stream)
            f.write(f"模型响应:\n{response_text}\n\n")
            print("非流式请求成功！\n")
        except Exception as e:
            error_message = f"非流式请求失败: {e}"
            f.write(error_message + "\n\n")
            print(error_message + "\n")

        # --- 测试 2: 流式请求 ---
        f.write("="*20 + " 测试 2: 流式请求 " + "="*20 + "\n\n")
        print("--- 开始测试 2: 流式请求 ---")
        
        payload_stream = {
            "prompt": "Once upon a time, in a land far, far away, there was",
            "max_tokens": 60,
            "temperature": 0.7,
            "stream": True # 明确指定使用流式
        }
        
        f.write(f"请求内容:\n{json.dumps(payload_stream, indent=2)}\n\n")
        
        try:
            # 流式请求会直接在控制台打印过程，并将最终结果写入文件
            final_text = test_streaming(payload_stream)
            f.write(f"模型最终响应:\n{final_text}\n\n")
            print("\n流式请求成功！")
        except Exception as e:
            error_message = f"流式请求失败: {e}"
            f.write(error_message + "\n\n")
            print(f"\n{error_message}")
            
    print(f"\n所有测试完成，请查看文件: {output_filename}")


def test_non_streaming(payload: dict) -> str:
    """发送一个非流式请求并返回结果。"""
    
    # 关键：设置代理为空，以绕过系统代理
    proxies = {"http": None, "https": None}
    
    response = requests.post(SERVER_URL, json=payload, proxies=proxies)
    response.raise_for_status() # 如果请求失败 (例如 500 错误), 会在这里抛出异常
    
    # 解析 JSON 响应并返回文本内容
    result = response.json()
    return result.get("text", [""])[0]


def test_streaming(payload: dict) -> str:
    """发送一个流式请求，在控制台打印过程，并返回最终结果。"""
    
    # 关键：设置代理为空
    proxies = {"http": None, "https": None}
    final_text = ""
    
    # 使用 stream=True 参数
    with requests.post(SERVER_URL, json=payload, proxies=proxies, stream=True) as response:
        response.raise_for_status()
        print("模型正在流式输出: ", end="", flush=True)
        
        # 逐行读取流式响应
        for chunk in response.iter_lines():
            if chunk:
                decoded_chunk = chunk.decode('utf-8')
                # 流式响应的每一行都是一个独立的 JSON 对象
                data = json.loads(decoded_chunk)
                # 提取文本，注意它是一个列表
                text_list = data.get("text", [""])
                if text_list:
                    final_text = text_list[0]
                    # 在控制台实时显示，\r 让光标回到行首，实现动态更新效果
                    print(f"\r{final_text}", end="", flush=True)
                    
    return final_text


if __name__ == "__main__":
    run_tests()