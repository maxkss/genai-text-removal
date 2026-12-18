"""Initialize the NVIDIA driver before importing PyTorch on this SSH host."""
import ctypes
import os
import runpy
import sys

if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','GPU-9c874d13-58de-cee1-a4d2-1dd5e9424425'):
    raise RuntimeError('Explicitly select authorized GPU 0')
lib=ctypes.CDLL('libcuda.so.1',mode=ctypes.RTLD_GLOBAL)
code=lib.cuInit(0)
if code: raise RuntimeError(f'Pre-PyTorch CUDA initialization failed: {code}')
module=sys.argv[1]
if module not in ('text_removal.train','text_removal.evaluate'):
    raise ValueError('Unsupported CUDA entry module')
sys.argv=[module,*sys.argv[2:]]
runpy.run_module(module,run_name='__main__')
