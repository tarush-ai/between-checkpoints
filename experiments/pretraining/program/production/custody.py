"""Transport-only integrity checks. Never import a worker or unpickle locally."""
import hashlib, json, tarfile
from pathlib import Path
from contextlib import contextmanager

PINS={
'package.json':'14b667073e370547e6e5e82e411e8f50661102aa7f679c8535a17cbd43d50225',
'amendment.json':'ac6c71808ecf8df07754e7e0c6b8f8b1a486ea0b4479e23f248f7cbdddebe418',
'public.json':'e48edc443c1071f1675a7cfd5834a53669de234c62d97f5b017b0e0d7cc2578e',
'production.py':'e2894da979e514a289362022eebdb5c9073325435341cdcbff0fa8f2487d839b',
'result.json':'f314f48c6e4a57eb407a219ae38048fe4a09964de4f9bcae6fbc3e8df9feafaf',
'restricted.tar':'50cbd275067abd7ea559170714ac1e400f9e603c8c5336e619bf53028d20d4dc'}
INDEX='bc575df957ec5f3dbddb7478941ac828b38e7324ca2c862dc3e5165d49c17c76'

def require(ok,reason):
    if not ok: raise ValueError(reason)

def digest(stream):
    h=hashlib.sha256()
    for b in iter(lambda:stream.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def check(path,pin):
    require(path.is_file() and path.resolve()==path.absolute(),path.name+' unsafe')
    with path.open('rb') as stream:
        require(digest(stream)==pin,path.name+' mismatch')

def package(root=Path("recovered")):
    for n,h in PINS.items(): check(root/n,h)
    spec=json.loads((root/'package.json').read_bytes())
    require(spec['sha256']==PINS['restricted.tar'] and spec['size']==(root/'restricted.tar').stat().st_size,'size')
    files={}
    with tarfile.open(root/'restricted.tar','r:') as tar:
        for m in tar:
            require(m.isreg() and not m.issparse() and m.name in spec['hashes'] and m.name not in files
                    and Path(m.name).name==m.name and 0<=m.size<=spec['size'],'member')
            require(digest(tar.extractfile(m))==spec['hashes'][m.name],'member digest')
            files[m.name]=m.size
    require(set(files)==set(spec['hashes']) and len(files)==14,'incomplete')
    return files
