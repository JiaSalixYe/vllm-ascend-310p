"""Private ACL runtime handles. Single device per worker, preserve tensor lifetimes."""
import ctypes as C
import hashlib,os
from pathlib import Path
import torch
from hc_abi import launch_host

P=C.c_void_p
acl=C.CDLL('libascendcl.so')
handles={}


def check(status,what):
    if status:
        acl.aclGetRecentErrMsg.restype=C.c_char_p
        raise RuntimeError((what,status,acl.aclGetRecentErrMsg()))


def load(file,sha,name,*,key=None):
    path=Path('/hc')/file
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError(file)
    binary=P()
    fn=P()
    check(acl.aclrtBinaryLoadFromFile(bytes(path),None,C.byref(binary)),'load')
    check(acl.aclrtBinaryGetFunction(binary,name.encode(),C.byref(fn)),'function')
    handles[key or name]=(binary,fn)


def launch(name,*tensors):
    addresses=[t.data_ptr() for t in tensors]
    stream=P(torch.npu.current_stream().npu_stream)
    check(launch_host(acl,handles[name][1],stream,addresses),name)


def gate(x,g):
    if x.shape!=(2,8192) or x.shape!=g.shape or x.dtype!=torch.float16 or g.dtype!=x.dtype or not (
            x.device.type=='npu' and x.device==g.device and x.is_contiguous() and g.is_contiguous() and not (x.data_ptr()%32 or g.data_ptr()%32)):
        raise ValueError('unexpected HC inputs')
    y=x.new_empty((2,2048))
    launch('hc_gate',x,g,y)
    return y


def init(with_combine=False):
    if with_combine:
        load('combine5.o','e50c071f8f6b3c6ed4550a61ade8e2ca61cfdbd68a831301a265df0bf4687e2a','hc_combine')
    load('hc4.o','cb08c0dfd4cce539ccb93199c2d9908acf22bf9cc45a03d3a30a9f74a7651cf5','hc_gate')


def validate_combine(x,block,scales,gamma):
    for t,shape,dtype in [(x,(2,8192),torch.float16),(block,(2,2048),torch.float16),
                          (scales,(2,4),torch.float32),(gamma,(8192,),torch.float16)]:
        if (t.shape!=shape or t.dtype!=dtype or t.device.type!='npu' or t.device!=x.device
                or not t.is_contiguous() or t.data_ptr()%32):
            raise ValueError('unexpected HC combine inputs')


def combine(x,block,scales,gamma):
    validate_combine(x,block,scales,gamma)
    residual=torch.empty_like(x)
    norm=torch.empty_like(x)
    launch('hc_combine',x,block,scales,gamma,residual,norm)
    return residual,norm


def split_combine(x,block,scales,gamma):
    validate_combine(x,block,scales,gamma)
    residual=torch.empty_like(x)
    square=x.new_empty((2,4,2048),dtype=torch.float32)
    launch('hc_square',x,block,scales,residual,square)
    inverse=torch.rsqrt(square.mean(-1,keepdim=True)+1e-6)
    norm=torch.empty_like(x)
    launch('hc_affine',residual,gamma,inverse,norm)
    return residual,norm


def init_split():
    hashes=os.environ['P20_SPLIT_PROOF'].split(',')
    for stage,digest in zip(('square','affine'),hashes,strict=True):
        load(stage+'.o',digest,'hc_'+stage)
