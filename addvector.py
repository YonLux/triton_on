import torch
import triton
import triton.language as tl
import time
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements,BLOCK_SIZE: tl.constexpr):
    
    pid = tl.program_id(axis=0)

    if pid == 1: 
        tl.device_print("programe =", pid)   # 打印每个programe的线程数
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)  # 使用指针偏移存东西   mask 原理：
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)  #  x + y 后的元素个数
 
def add(x: torch.Tensor, y: torch.Tensor):
    out = torch.empty_like(x)  # 构建一个输出张量来存计算结果
    n = x.numel()  # 返回元素的个数
    #cdiv(a, b) = ceil(a / b)，即 (a + b - 1) // b。  这里就是 ceil(98432 / BLOCK_SIZE)。
    grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    # 以下是转换后的代码
    # launcher = add_kernel.__getitem__(grid)
    # launcher(x, y, out, n, BLOCK_SIZE=1024)
    return out
# 98432张量的元素总数。
x = torch.randn(98432, device='cuda')
y = torch.randn(98432, device='cuda')


# Warmup
for _ in range(1):
    torch.add(x, y)
    add(x, y)
torch.cuda.synchronize()

# 正确计时
# start = torch.cuda.Event(enable_timing=True)
# end = torch.cuda.Event(enable_timing=True)

# start.record()
# for _ in range(100):
#     torch.add(x, y)
# end.record()
# torch.cuda.synchronize()
# print("torch:", start.elapsed_time(end) / 100, "ms")

# start.record()
# for _ in range(100):
#     add(x, y)
# end.record()
# torch.cuda.synchronize()
# print("torch:", start.elapsed_time(end) / 100, "ms")