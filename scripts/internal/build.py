# SPDX-License-Identifier: Apache-2.0
"""Offline build inside the pinned x86-64 image, without an NPU."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

repo = Path('/src')
configs = repo / 'configs'
out = Path('/out')
work = Path('/tmp')
base = Path('/vllm-workspace/vllm-ascend/csrc/build')
binary = base / 'binary/ascend310p'


def check(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'{path}: unexpected SHA256 {actual}')
    print('verified', path.name, actual, flush=True)


def prepare_model():
    model = Path('vllm/models/qwen4_exp/amd/model.py')
    source = Path('/vllm-workspace/vllm') / model
    check(source, 'e5e22870aa3efcbcdf2e2c996bc5f217d3e0a75a29986efce50d24e3445ae3b6')
    model.parent.mkdir(parents=True)
    shutil.copyfile(source, model)
    subprocess.run(['git', 'apply', str(repo / 'patches/qwen4-mtp.patch')], check=True)
    check(model, 'fd71845ed5bdd56d1fb79f821ac6427453467d98390bb24e18a238ba0c9eb8d3')
    shutil.copyfile(model, out / 'model.py')
    for rel in (configs / 'mounts.txt').read_text().splitlines():
        path = repo / rel
        for file in path.rglob('*.py') if path.is_dir() else [path]:
            compile(file.read_bytes(), str(file), 'exec')


def build_hc():
    root = Path(os.environ['ASCEND_HOME_PATH'])
    tik = root / 'compiler/tikcpp/tikcfw'
    for batch in (False, True):
        for part in ('gate', 'square', 'affine'):
            src = '/hc/hc.cpp' if part == 'gate' else '/hc/split.cpp'
            if part != "gate" and not batch:
                src = "/hc/decode/split.cpp"
            name = ('batch_' if batch else '') + part
            obj = 'hc4.o' if name == 'gate' else name + '.o'
            flags = (['-DHC_AFFINE'] if part == 'affine' else []) + (['-DHC_BATCH'] if batch else [])
            subprocess.run(['ccec', *flags, '-xcce', '-O2', '-std=c++17', '--cce-aicore-only',
                            '--cce-aicore-arch=dav-m200', '-I'+str(tik), '-I'+str(tik/'impl'),
                            '-I'+str(tik/'interface'), '-I'+str(root/'include'), '--cce-mask-opt',
                            '-mllvm', '-cce-aicore-fp-ceiling=2', '-mllvm', '-cce-aicore-record-overflow=false',
                            '-mllvm', '-cce-aicore-mask-opt=false', '-c', src, '-o', 'hc.rel'], check=True)
            subprocess.run(['ld.lld', '-m', 'aicorelinux', '-Ttext=0', 'hc.rel', '-static', '-o', 'hc.o'], check=True)
            shutil.copyfile('hc.o', out / 'hc' / obj)


def build_gdn(name, stem, source, headers):
    src = work / 'src' / name
    shutil.copytree(binary / 'src' / name, src)
    for rel in headers:
        shutil.copyfile(repo / 'csrc' / source / name / 'op_kernel' / rel, src / 'op_kernel' / rel)
    script, = [p for p in (binary / 'gen').glob('*-'+name+'-*.sh') if stem in p.read_text()]
    dest = work / 'bin' / name
    dest.mkdir(parents=True)
    env = dict(os.environ, HI_PYTHON='python3', TILINGKEY_PAR_COMPILE='1', BIN_FILENAME_HASHED='1',
               ASCEND_CUSTOM_OPP_PATH=str(base/'custom'))
    env['LD_LIBRARY_PATH'] = env.get('LD_LIBRARY_PATH', '') + ':/usr/local/Ascend/cann/x86_64-linux/devlib'
    subprocess.run(['bash', script, src/(stem.split('_')[0]+'.py'), dest], env=env, check=True)
    meta = dest / (stem + '.json')
    data = json.loads(meta.read_text())
    obj = dest / (stem + '.o')
    check(obj, data['sha256'])
    data['filePath'] = f'ascend310p/bin/{name}/{meta.name}'
    folder = out / name
    folder.mkdir()
    (folder / meta.name).write_text(json.dumps(data, sort_keys=True))
    shutil.copyfile(obj, folder / obj.name)


if __name__ == '__main__':
    os.chdir(work)
    prepare_model()
    shutil.copytree('/hc', out / 'hc')
    build_hc()
    shutil.copytree(binary/'src/ascendc/common', work/'src/ascendc/common')
    build_gdn('chunk_fwd_o_vllm', 'ChunkFwdOVllm_18ccd6fd68d0f13e24d81b6b45b8ea53', 'moe',
              ['arch20/gemm/kernel/gdn_fwd_o_kernel.hpp',
               'arch20/epilogue/block/block_epilogue_gdn_fwdo_qkmask.hpp'])
    build_gdn('recurrent_gated_delta_rule_v310', 'RecurrentGatedDeltaRuleV310_6aff7d75e8b2117fc8ad1f974495c0d0',
              'attention', ['recurrent_gated_delta_rule_v310.h'])
    for line in (configs / 'artifacts.sha256').read_text().splitlines():
        digest, path = line.split()
        check(out / path, digest)
