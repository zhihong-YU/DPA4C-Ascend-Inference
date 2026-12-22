import triton
import triton.language as tl
from flag_gems.utils.codegen_config_utils import get_codegen_config

cores = get_codegen_config().max_grid_size[0]
opt = dict(num_stages=1, enable_fp_fusion=False)


@triton.jit
def hf_round(x):
    bits = x.to(tl.int32, bitcast=True)
    return ((bits + 2047 + ((bits >> 12) & 1)) & (-4096)).to(tl.float32, bitcast=True)
