import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


def divide(numerator, denominator):
    assert numerator % denominator == 0
    return numerator // denominator

# 抽象基类，只负责记录形状与张量并行（TP）环境信息，不做计算。
class LinearBase(nn.Module):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        tp_dim: int | None = None,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank() # 当前rank
        self.tp_size = dist.get_world_size() # 总rank数

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

# 按输出通道维度切分的列并行线性层。
class ColumnParallelLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, 0)
        # 每个 rank 都拿到完整的输入维。
        self.input_size_per_partition = input_size

        # 输出维被平均分到各个 rank 上。
        self.output_size_per_partition = divide(output_size, self.tp_size)

        # 形状是 [out_per_partition, in]；bias（若启用）是 [out_per_partition]。
        self.weight = nn.Parameter(torch.empty(self.output_size_per_partition, self.input_size))
        self.weight.weight_loader = self.weight_loader
        if bias:
            self.bias = nn.Parameter(torch.empty(self.output_size_per_partition))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    # 从 checkpoint 的“整权重”里，切出我这一 rank 的那一段，拷到本地 param。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    # 输入 x（形状省略 batch/time 维）在每个 rank 都是完整的。
    # 输出是本 rank 的输出切片（通道维只有 out_per_partition）。
    # 无通信：列并行前向不需要 all-reduce。后续如果某处需要“完整输出”，才会做 all-gather 拼回。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

class RowParallelLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, 1)
        self.input_size_per_partition = divide(input_size, self.tp_size)
        self.output_size_per_partition = output_size

        self.weight = nn.Parameter(torch.empty(self.output_size, self.input_size_per_partition))
        self.weight.weight_loader = self.weight_loader
        if bias:
            self.bias = nn.Parameter(torch.empty(self.output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    # 输入被切分，输出完整，需要通信
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y


class MergedColumnParallelLinear(ColumnParallelLinear):

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias=bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        param_data = param.data
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)




# 面向注意力层，把 Q/K/V 的输出通道在同一张矩阵里“串接”（Q、K、V 顺序），再做列并行切分。
class QKVParallelLinear(ColumnParallelLinear):

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ):
        # 单头维度（即每个 head 的投影后维度）
        self.head_size = head_size
        # 总 Q 头数。
        self.total_num_heads = total_num_heads
        # 总 KV 头数（缺省等于 Q 头数；MQA/GQA 时更小）。
        self.total_num_kv_heads = total_num_kv_heads or total_num_heads
        tp_size = dist.get_world_size()
        self.num_heads = divide(self.total_num_heads, tp_size)
        self.num_kv_heads = divide(self.total_num_kv_heads, tp_size)
        # 输入通道（即线性层的 in_features）
        input_size = hidden_size 
        # output_size = Q 输出维 + K 输出维 + V 输出维。
        output_size = (self.total_num_heads + 2 * self.total_num_kv_heads) * self.head_size
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        param_data = param.data
        # 若加载器只会传 2 个参数（不传 "q|k|v"），就会报错。
        assert loaded_shard_id in ["q", "k", "v"]
        # 先在本地 param 上，定位到 Q 或 K 或 V 的那一段（沿维0）
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        target_view = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        # 再把“这段 Q 或 K 或 V 的整权重”按 tp 切块，取本 rank
        local_slice = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        # 拷贝
        target_view.copy_(local_slice)
