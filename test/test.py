import torch
from transformers import AutoModelForCausalLM, AutoConfig
import numpy as np

# --- 1. 配置参数 ---
MODEL_PATH = "/home/ycy/repostories/llm/.models/Qwen2-1.5B"
GPU_ID = 0
LAYER_ID_TO_TEST = 15

# 模拟推理时的参数
BATCH_SIZE = 8
PROMPT_LENGTH = 512 # 输入提示的长度
GENERATION_LENGTH = 1 # 我们主要关心单token解码的速度

NUM_WARMUP = 10
NUM_ITERATIONS = 50
DTYPE = torch.float16

# --- 2. 使用Hooks进行计时的全局变量 ---
timings = []
start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)

# 定义前向传播前的钩子函数：开始计时
def hook_start_timing(module, input):
    start_event.record()

# 定义前向传播后的钩子函数：结束计时并记录时间
def hook_stop_timing(module, input, output):
    end_event.record()
    torch.cuda.synchronize()
    # elapsed_time_ms返回毫秒
    timings.append(start_event.elapsed_time(end_event))

def main():
    device = f"cuda:{GPU_ID}"
    print(f"--- 开始在 {torch.cuda.get_device_name(device)} 上进行基准测试 (使用Hooks方法) ---")
    print(f"模型: {MODEL_PATH}")

    # 1. 加载完整模型到目标GPU
    print("正在加载完整模型到GPU...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=DTYPE,
        device_map={"": device} # 直接指定加载到哪个GPU
    )
    model.eval()

    # 2. 获取目标层并注册钩子
    try:
        target_layer = model.model.layers[LAYER_ID_TO_TEST]
        print(f"成功获取第 {LAYER_ID_TO_TEST} 层: {target_layer.__class__.__name__}")
    except (AttributeError, IndexError):
        print("错误: 无法获取目标层。请检查模型结构和LAYER_ID_TO_TEST是否正确。")
        return

    # 注册钩子
    target_layer.register_forward_pre_hook(hook_start_timing)
    target_layer.register_forward_hook(hook_stop_timing)

    # 3. 创建模拟输入
    # 对于完整的模型调用，我们只需要input_ids
    dummy_input_ids = torch.randint(
        0, model.config.vocab_size, 
        (BATCH_SIZE, PROMPT_LENGTH), 
        device=device
    )

    # 4. 预热 (Warm-up)
    # 我们调用model.generate()，它会完整地模拟真实的解码过程
    print(f"正在进行 {NUM_WARMUP} 次预热运行...")
    for _ in range(NUM_WARMUP):
        with torch.no_grad():
            model.generate(
                dummy_input_ids,
                max_new_tokens=GENERATION_LENGTH,
                use_cache=True,
                do_sample=False # 使用greedy search以保证行为一致
            )
    
    # 清空预热期间的计时结果
    timings.clear()

    # 5. 正式计时
    print(f"正在进行 {NUM_ITERATIONS} 次正式计时运行...")
    for _ in range(NUM_ITERATIONS):
        with torch.no_grad():
            model.generate(
                dummy_input_ids,
                max_new_tokens=GENERATION_LENGTH,
                use_cache=True,
                do_sample=False
            )

    # 6. 输出结果
    # model.generate会为每个新token调用一次forward，我们只关心单token解码
    # 如果GENERATION_LENGTH=1, timings列表长度就是NUM_ITERATIONS
    if not timings:
        print("错误：计时结果为空，钩子可能没有被正确触发。")
        return
        
    avg_latency_ms = np.mean(timings)
    p99_latency_ms = np.percentile(timings, 99)
    print("\n--- 测试结果 ---")
    print(f"单层平均执行耗时: {avg_latency_ms:.4f} 毫秒 (ms)")
    print(f"单层P99执行耗时: {p99_latency_ms:.4f} 毫秒 (ms)")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("错误: 系统中未检测到CUDA，请检查PyTorch和驱动安装。")
    else:
        main()