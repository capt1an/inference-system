import torch
import torch.distributed as dist
import os
import sys

def run(rank, world_size):
    # 使用环境变量初始化
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)
    print(f"Rank {rank} has successfully initialized!")

if __name__ == "__main__":
    rank = int(sys.argv[1])
    world_size = 2
    
    # 确保 MASTER_ADDR 和 MASTER_PORT 环境变量已设置
    # export MASTER_ADDR=219.228.60.116
    # export MASTER_PORT=29500
    # export GLOO_SOCKET_IFNAME=eno1
    run(rank, world_size)