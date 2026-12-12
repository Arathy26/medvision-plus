"""Train and evaluate a separate U-Net on paired research MRI and tumour masks."""
import argparse
import json
from pathlib import Path
import nibabel as nib
import torch
import numpy as np
from torch.nn import functional as F
from model import UNet, metrics
from imaging import nifti


def read_pair(case):
    paths = [case / name for name in ('image.nii.gz','mask.nii.gz')]
    if not all(p.is_file() for p in paths):
        raise ValueError(f'{case} needs image.nii.gz and mask.nii.gz')
    image, mask = [nib.load(str(p)) for p in paths]
    if image.shape != mask.shape or not np.allclose(image.affine,mask.affine,atol=.0001):
        raise ValueError('Image and labels must share a grid.')
    if not np.allclose(nib.affines.obliquity(image.affine),0,atol=1e-5):
        raise ValueError('Provide axis-aligned, registered research volumes.')
    data,spacing = nifti(paths[0].read_bytes())
    truth,_ = nifti(paths[1].read_bytes())
    if not np.isfinite(data).all() or not np.isfinite(truth).all() or np.min(truth)<0:
        raise ValueError('Invalid intensities or labels.')
    foreground = data[data!=0]
    if not foreground.size:
        raise ValueError('Empty volume.')
    low,high = np.percentile(foreground,[.5,99.5])
    if high <= low:
        raise ValueError('Insufficient intensity range.')
    normal = np.where(data==0,0,np.clip((data-low)/(high-low),0,1)).astype('float32')
    return normal, truth>0, spacing


def train(root, epochs, output):
    torch.manual_seed(42)
    cases = sorted(p for p in root.iterdir() if p.is_dir())
    if not cases or epochs<1:
        raise ValueError('Provide labeled training case directories and positive epochs.')
    model = UNet()
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    for epoch in range(epochs):
        for case in cases:
            data,mask,_ = read_pair(case)
            if not mask.any():
                raise ValueError('Each training volume must contain positive labels.')
            x,y = [torch.from_numpy(a[:,None]).float() for a in (data,mask)]
            for ids in torch.randperm(len(x)).split(8):
                images = F.interpolate(x[ids],size=(128,128),mode='bilinear',align_corners=False)
                labels = F.interpolate(y[ids],size=(128,128),mode='nearest')
                logits = model(images)
                prob = logits.sigmoid()
                loss = F.binary_cross_entropy_with_logits(logits,labels)+1-(2*(prob*labels).sum()+1)/(prob.sum()+labels.sum()+1)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        print('Epoch',epoch+1,'of',epochs,flush=True)
    torch.save(model.state_dict(),output)


def predict_pair(case, weights):
    image, truth, spacing = read_pair(case)
    model = UNet()
    model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
    model.eval()
    with torch.inference_mode():
        batches = []
        for batch in torch.from_numpy(image[:,None]).split(8):
            small = F.interpolate(batch,size=(128,128),mode='bilinear',align_corners=False)
            prob = model(small).sigmoid()
            batches.append(F.interpolate(prob,size=image.shape[1:],mode='bilinear',align_corners=False))
        probability = torch.cat(batches)[:,0].numpy()
    return image, truth, spacing, probability


def evaluate(case, weights, output):
    image,truth,spacing,probability=predict_pair(case,weights)
    predicted = probability >= .5
    affine = nib.as_closest_canonical(nib.load(str(case/'image.nii.gz'))).affine
    output.mkdir(exist_ok=True,parents=True)
    for name,arr in [('prediction',predicted),('reference',truth)]:
        nib.save(nib.Nifti1Image(arr.T.astype('uint8'),affine),str(output/(name+'.nii.gz')))
    scores = metrics(predicted,truth)
    (output/'metrics.json').write_text(json.dumps(scores,indent=2))
    print(scores)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['train','evaluate'])
    parser.add_argument('data',type=Path)
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--weights',type=Path,default=Path('research.pt'))
    parser.add_argument('--output',type=Path,default=Path('results'))
    args = parser.parse_args()
    if args.weights.resolve()==Path(__file__).with_name('phantom.pt').resolve():
        parser.error('Use a separate research checkpoint.')
    if args.mode=='train':
        train(args.data,args.epochs,args.weights)
    else:
        evaluate(args.data,args.weights,args.output)
