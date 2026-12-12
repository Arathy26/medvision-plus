import socket
from functools import lru_cache
import json
from results import summarize,report
paired=None
import threading
import webbrowser
from pathlib import Path
from collections import OrderedDict
from secrets import token_hex
import numpy as np
import uvicorn
from fastapi import FastAPI, UploadFile, HTTPException, Response, Query
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydicom.data import get_testdata_file
from imaging import display, nifti, dicom, surface, MAX_BYTES

ROOT = Path(__file__).resolve().parent
app = FastAPI(title='MedVision',docs_url=None,redoc_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])
cache = OrderedDict()
lock = threading.Lock()


def store(data,spacing,kind):
    pixels = display(data)
    key = token_hex(16)
    with lock:
        cache[key] = (pixels,spacing,kind)
        while len(cache)>4:
            cache.popitem(last=False)
    return dict(id=key,shape=pixels.shape[::-1],spacing=spacing,kind=kind)


def study(key):
    with lock:
        if key not in cache:
            raise HTTPException(404,'This study has expired. Load it again.')
        return cache[key]


@app.get('/api/demo/{kind}')
def demo(kind: str):
    if kind=='paired' and paired is not None:
        return store(paired[0],paired[2],kind)
    if kind == 'atlas':
        return store(*nifti((ROOT/'atlas.nii.gz').read_bytes()),kind)
    if kind in ('CT','MR'):
        path = get_testdata_file(kind+'_small.dcm')
        return store(*dicom([Path(path).read_bytes()]),kind)
    if kind in ('100','101','102'):
        from model import phantom
        return store(phantom(int(kind))[0],[1,1,1],kind)
    raise HTTPException(404,'Unknown demo')


@app.post('/api/upload')
def upload(files: list[UploadFile]):
    if not files or len(files)>900 or sum(f.size or 0 for f in files)>MAX_BYTES:
        raise HTTPException(413,'Select up to 900 files totaling at most 256 MiB.')
    try:
        if len(files)==1 and files[0].filename.lower().endswith(('.nii','.nii.gz')):
            return store(*nifti(files[0].file.read()),'NIfTI')
        return store(*dicom([f.file.read() for f in files]),'DICOM')
    except Exception as exc:
        message = str(exc) if type(exc) is ValueError else 'Unsupported study. Check format, geometry and compression.'
        raise HTTPException(422,message) from exc


@app.get('/api/{key}/pixels')
def pixels(key: str):
    return Response(study(key)[0].tobytes(),media_type='application/octet-stream',headers={'Cache-Control':'no-store'})


@app.get('/api/{key}/mesh')
def mesh(key: str,level: int=Query(70,ge=1,le=254)):
    data,spacing,_ = study(key)
    if min(data.shape)<2:
        raise HTTPException(422,'Select a volume to reconstruct a surface.')
    try:
        return Response(surface(data,spacing,level),media_type='application/octet-stream',headers={'Cache-Control':'no-store'})
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc



@app.get('/api/config')
def config():
    return {'paired':paired is not None}


@lru_cache(maxsize=3)
def output(kind):
    if kind=='paired' and paired is not None:
        return paired[3],paired[1]
    if kind not in ('100','101','102'):
        raise HTTPException(422,'Use a synthetic demo or a separately trained paired case.')
    from model import phantom, infer
    data,truth=phantom(int(kind))
    return infer(data),truth


@app.get('/api/{key}/segment')
def segment(key: str,threshold: float=Query(.5,ge=.05,le=.95),format:str='labels'):
    pixels,spacing,kind=study(key)
    prob,truth=output(kind)
    labels,s=summarize(prob,truth,spacing,threshold)
    headers={'Cache-Control':'no-store','X-Dice':str(s['dice']),'X-IoU':str(s['iou']),'X-Stats':json.dumps(s)}
    if format=='pdf':
        name='Paired MRI / custom research weights' if kind=='paired' else 'Synthetic lesion '+{'100':'A','101':'B','102':'C'}[kind]+' / simulated 1 mm spacing'
        headers['Content-Disposition']='attachment; filename="MedVision-'+kind+'-report.pdf"'
        return Response(report(name,pixels,labels,s,spacing),media_type='application/pdf',headers=headers)
    if format=='mesh':
        if not s['predicted']:return Response(status_code=204)
        try:
            data=surface((labels&1)*255,spacing,127)
        except ValueError as exc:raise HTTPException(422,str(exc)) from exc
    elif format=='full':
        data=labels.tobytes()+((abs(prob-.5)<=.1).astype('uint8')*1).tobytes()
    else:data=labels.tobytes()
    return Response(data,media_type='application/octet-stream',headers=headers)


app.mount('/',StaticFiles(directory=ROOT/'web',html=True))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',type=Path)
    parser.add_argument('--weights',type=Path)
    args=parser.parse_args()
    if args.case or args.weights:
        if not (args.case and args.weights) or args.weights.resolve()==ROOT/'phantom.pt':
            parser.error('Supply both --case and --weights with a separately trained research model.')
        from research import predict_pair
        import nibabel as nib
        if nib.load(str(args.case/'image.nii.gz')).header.get_xyzt_units()[0]!='mm':
            parser.error('The research MRI header must declare millimetres.')
        paired=predict_pair(args.case,args.weights)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
        url = f'http://127.0.0.1:{port}/'
        print('Open',url,flush=True)
        threading.Timer(1.5,webbrowser.open,args=[url]).start()
        uvicorn.Server(uvicorn.Config(app,access_log=False)).run(sockets=[sock])
