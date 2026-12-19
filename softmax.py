
import torch
import triton
import triton.language as tl
import time

@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride,
                   n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)                      # 一个实例管一行
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    in_ptrs = in_ptr + row * in_row_stride + cols
    x = tl.load(in_ptrs, mask=mask, other=-float('inf'))

    x = x - tl.max(x, axis=0)                   # 数值稳定:减最大值防 exp 溢出
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)

    out_ptrs = out_ptr + row * out_row_stride + cols
    tl.store(out_ptrs, y, mask=mask)

def softmax(x):
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)  # tl.arange 长度必须是 2 的幂
    num_warps = 4 if BLOCK_SIZE < 2048 else (8 if BLOCK_SIZE < 4096 else 16)
    y = torch.empty_like(x)
    softmax_kernel[(n_rows,)](y, x, x.stride(0), y.stride(0), n_cols, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
    return y

x = torch.randn(1823, 781, device='cuda')        # 故意不整除  生成二维张量
assert torch.allclose(softmax(x), torch.softmax(x, dim=1), atol=1e-6)