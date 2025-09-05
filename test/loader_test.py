import os
import torch
from torch import nn
from inference_system.utils.loader import load_model

# 定义一个 toy 模型
class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 3, bias=False)
        self.fc2 = nn.Linear(3, 2, bias=False)

try:
    model = ToyModel()
    for _, param in model.named_parameters():
        torch.nn.init.zeros_(param)

    load_model(model, '/home/ycy/repostories/llm/.models/Qwen2-1.5B')
    print("✅ load_model ran successfully!")
except Exception as e:
    print("❌ load_model failed:", e)