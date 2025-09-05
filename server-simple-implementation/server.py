import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Any

'''
命令行启动：uvicorn server:app --host 0.0.0.0 --port 8000
客户端命令：
    http_proxy="" https_proxy="" curl -X POST "http://localhost:8000/chat" -H "Content-Type: application/json" -d '{
    "user_id": "user_alpha",
    "message": "中国江苏的省会是哪里？"
    }
'''

# 导入 vLLM 的主要类
from vllm import LLM, SamplingParams

# --- 1. 初始化 FastAPI 应用 ---
app = FastAPI(
    title="vLLM Multi-Turn Chat Service on CPU",
    description="A simple API server to demonstrate multi-user, multi-turn chat with vLLM.",
)

# --- 2. 加载 vLLM 模型 ---

print("Loading model...")
start_time = time.time()
# 重要参数:
# device="cpu": 明确告诉 vLLM 使用 CPU
# dtype="float32": 在 CPU 上通常使用 float32
llm = LLM(
    model="/home/ycy/repostories/llm/.models/Qwen2-1.5B", 
    device="gpu",
    dtype="float16",
    # 如果你的机器内存非常有限，可以加上这个参数来限制 KV Cache 的使用
    # gpu_memory_utilization=0.9, # 虽然叫gpu_memory_utilization，但在CPU模式下它会影响RAM的使用
    # max_model_len=1024 # 限制模型的最大上下文长度
)
print(f"Model loaded in {time.time() - start_time:.2f} seconds.")


# --- 3. 对话历史管理 ---
# 这是一个简化的内存存储。在生产环境中，你应该使用数据库或 Redis。
# 结构: { "user_id": [ {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."} ] }
conversation_histories: Dict[str, List[Dict[str, str]]] = {}


# --- 4. 定义 API 请求和响应的数据模型 ---
class ChatRequest(BaseModel):
    user_id: str
    message: str

class ChatResponse(BaseModel):
    user_id: str
    response: str
    processing_time: float


# --- 5. 创建 API 端点 ---
@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    接收用户消息，处理多轮对话，并返回模型的响应。
    """
    start_time = time.time()
    
    user_id = request.user_id
    user_message = request.message
    
    # a. 获取或初始化该用户的对话历史
    if user_id not in conversation_histories:
        conversation_histories[user_id] = []
    
    history = conversation_histories[user_id]
    
    # b. 将当前用户消息添加到历史记录中
    history.append({"role": "user", "content": user_message})
    
    # c. 构建完整的 Prompt
    # 这是理解 vLLM 如何复用 KV Cache 的关键
    # 我们每次都发送完整的对话历史
    full_prompt = ""
    for turn in history:
        if turn["role"] == "user":
            full_prompt += "<|im_start|>user\n" + turn["content"] + "<|im_end|>\n"
        else:
            full_prompt += "<|im_start|>assistant\n" + turn["content"] + "<|im_end|>\n"
    full_prompt += "<|im_start|>assistant\n"


    # d. 设置采样参数
    # max_tokens 控制生成内容的最大长度
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=128,
        repetition_penalty=1.0,
    )
    
    # e. 调用 vLLM 进行推理
    # llm.generate 会接收一批 prompt，这里我们只发送一个
    # vLLM 的调度器（持续批处理）会在这里发挥作用，高效处理来自不同用户的并发请求
    try:
        outputs = llm.generate([full_prompt], sampling_params)
        
        # f. 处理并提取结果
        # outputs 是一个列表，对应我们输入的 prompt 列表
        model_response = outputs[0].outputs[0].text.strip()
        
    except Exception as e:
        # 实际应用中需要更完善的错误处理
        print(f"Error during vLLM generation: {e}")
        raise HTTPException(status_code=500, detail=f"Model inference failed. See server logs. Error: {str(e)}")

    # g. 更新对话历史，将模型的回答也加进去
    history.append({"role": "assistant", "content": model_response})
    
    # h. 清理过长的历史（可选，防止 Prompt 无限变长）
    # 保持最近的10轮对话
    if len(history) > 20:
      conversation_histories[user_id] = history[-20:]
      
    end_time = time.time()
    
    return ChatResponse(
        user_id=user_id,
        response=model_response,
        processing_time=end_time - start_time
    )

@app.get("/")
def read_root():
    return {"message": "vLLM Chat Server is running. Use the /docs endpoint for API details."}