from inference_system.engine.engine import Engine
from inference_system.config.sampling_params import SamplingParams

if __name__ == "__main__":
    # Engine('/home/ycy/.cache/modelscope/hub/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B')
    engine = Engine(
        model='/home/ycy/repostories/llm/.models/Qwen2-1.5B',
        # tensor_parallel_size=2,
        # gpu_memory_utilization=0.8
    )
    print("Engine 初始化完成 ✅")

    out = engine.generate(["你好，世界"], SamplingParams(max_tokens=10))
    print(out)
