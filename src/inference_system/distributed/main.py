# kv_cache_benchmark.py
import os
import time
import torch
import torch.distributed as dist

def init_dist(backend, master_addr, master_port, world_size, rank):
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    dist.init_process_group(backend=backend, world_size=world_size, rank=rank)

def sync_cuda():
    torch.cuda.synchronize()

def measure_compute(tensor):
    # 模拟一次 Transformer block 计算（矩阵乘法）
    W = torch.randn((tensor.shape[-1], tensor.shape[-1]), device=tensor.device)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    sync_cuda()
    start_event.record()
    _ = tensor @ W
    end_event.record()
    sync_cuda()
    return start_event.elapsed_time(end_event) / 1000.0  # 秒

def measure_communication_sendrecv(tensor, peer_rank):
    sync_cuda()
    start = time.time()
    dist.send(tensor, dst=peer_rank)
    dist.recv(tensor, src=peer_rank)
    sync_cuda()
    return time.time() - start

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=str, default="gloo", help="gloo or nccl")
    parser.add_argument("--master_addr", type=str, required=True)
    parser.add_argument("--master_port", type=int, default=29500)
    parser.add_argument("--world_size", type=int, default=2)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--num_heads", type=int, default=32)
    parser.add_argument("--head_dim", type=int, default=128)
    parser.add_argument("--dtype", type=str, default="fp16", help="fp16 or fp32")
    args = parser.parse_args()

    init_dist(args.backend, args.master_addr, args.master_port, args.world_size, args.rank)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_map = {"fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    # 模拟 KV cache: (seq_len, num_heads, head_dim)
    kv_shape = (args.seq_len, args.num_heads, args.head_dim)
    kv_tensor = torch.randn(kv_shape, device=device, dtype=dtype)

    if args.rank == 0:
        compute_t = measure_compute(kv_tensor)
        comm_t = measure_communication_sendrecv(kv_tensor, peer_rank=1)
        print(f"[Rank 0] Compute: {compute_t:.6f} s | Communication: {comm_t:.6f} s")
    elif args.rank == 1:
        comm_t = measure_communication_sendrecv(kv_tensor, peer_rank=0)
        compute_t = measure_compute(kv_tensor)
        print(f"[Rank 1] Communication: {comm_t:.6f} s | Compute: {compute_t:.6f} s")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
'''
python main.py \
    --backend gloo \
    --master_addr 219.228.60.116 \
    --master_port 29500 \
    --world_size 2 \
    --rank 1 \
    --seq_len 1024 --num_heads 32 --head_dim 128 --dtype fp16

python main.py \
    --backend nccl \
    --master_addr 219.228.60.116 \
    --master_port 29500 \
    --world_size 2 \
    --rank 1    
'''