# serve_low_level_demo.py
import asyncio
from fastapi import FastAPI
from ray import serve
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.sampling_params import SamplingParams
import ray
# --- FastAPI App ---
# 我们使用FastAPI来定义我们的HTTP接口
# Ray Serve会自动将这个FastAPI应用转化为可处理HTTP请求的服务入口
api_app = FastAPI()

# --- Ray Serve Deployment ---
# @serve.deployment 装饰器将一个普通的Python类转化为一个可扩展的Ray Serve部署组
@serve.deployment(
    name="VLLMWorker", # 为这个部署组命名
    num_replicas=1,      # 启动1个副本
    ray_actor_options={  # 指定分配给每个副本的资源
        "num_cpus": 1, 
        "num_gpus": 1
    }
)
@serve.ingress(api_app) # 将FastAPI应用作为这个部署的入口
class VLLMDeployment:
    def __init__(self, model_id: str):
        """
        构造函数，在每个副本启动时被调用一次。
        这里是加载模型和初始化vLLM引擎的地方。
        """
        print(f"正在副本 {serve.get_replica_context().replica_tag} 上加载模型 {model_id}...")
        
        # 1. 配置vLLM引擎参数
        engine_args = AsyncEngineArgs(
            model=model_id,
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            # 在这里可以添加更多vLLM参数, 例如 tensor_parallel_size
        )
        
        # 2. 初始化异步vLLM引擎
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        
        # 3. 初始化请求ID计数器
        self.request_counter = 0
        print("模型加载和引擎初始化完成。")

    # 4. 定义API端点
    # 我们将一个方法暴露为FastAPI的路由
    @api_app.post("/generate")
    async def generate(self, prompt: str, max_tokens: int = 128, temperature: float = 0.7):
        """
        处理推理请求的自定义API接口。
        """
        # 为每个请求生成一个唯一的ID
        request_id = f"request-{self.request_counter}"
        self.request_counter += 1
        
        # 定义采样参数
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
        )
        
        # 调用vLLM引擎进行异步推理
        results_generator = self.engine.generate(prompt, sampling_params, request_id)
        
        # 等待并获取最终的生成结果
        # 注意：这里为了简化Demo，我们没有实现流式返回
        final_output = None
        async for request_output in results_generator:
            final_output = request_output
            
        if final_output is None:
            return {"error": "生成未能完成"}
            
        generated_text = final_output.outputs[0].text
        
        return {"generated_text": generated_text}

# --- 绑定和构建应用 ---
# 使用 .bind() 方法将初始化参数传递给VLLMDeployment的构造函数
# 这使得我们可以灵活地在运行时决定要加载哪个模型
app = VLLMDeployment.bind(model_id="/home/ycy/repostories/llm/.models/Qwen2-1.5B")

# --- 直接在此处运行服务 (推荐) ---

if __name__ == "__main__":
    # Step 1: Initialize Ray.
    # If no cluster is running, this will start a new one locally.
    # This call replaces 'ray.init(address="auto", ...)'
    ray.init()

    # Step 2: Start Ray Serve with your desired HTTP options.
    serve.start(
        detached=True,
        http_options={
            "host": "0.0.0.0",
            "port": 8000,
        }
    )
    
    # Step 3: Define your application.
    my_app = VLLMDeployment.bind(model_id="/home/ycy/repostories/llm/.models/Qwen2-1.5B")
    
    # Step 4: Deploy the application.
    serve.run(
        my_app,
        name="my_llm_service",
        route_prefix="/",
        blocking=True
    )