"""Local evaluation summaries and downloadable one-page research reports."""
from io import BytesIO
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
from PIL import Image


def summarize(prob, truth, spacing, cutoff):
    from model import metrics
    pred = prob >= cutoff
    labels = pred.astype('uint8') + 2 * truth.astype('uint8')
    _, fp, fn, tp = map(int,np.bincount(labels.ravel(),minlength=4))
    factor = float(np.prod(spacing))/1000
    stats = dict(**metrics(pred, truth), tp=tp,fp=fp,fn=fn,
                 predicted=(tp+fp)*factor, reference=(tp+fn)*factor,
                 ambiguous=int(np.count_nonzero(abs(prob-.5)<=.1)), cutoff=cutoff)
    return labels, stats


def report(name, pixels, labels, stats, spacing):
    buf=BytesIO()
    c=Canvas(buf,pagesize=(595,842))
    c.setTitle('MedVision | Segmentation research summary')
    def text(x,y,s,size=11,color='#243b4c',bold=False):
        c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
        c.setFillColor(HexColor(color))
        c.drawString(x,y,str(s))
    c.setFillColor(HexColor('#0b2131'))
    c.rect(0,725,595,117,fill=1,stroke=0)
    text(34,803,'MEDVISION    /    RESEARCH ONLY',11,'#76e2cb',True)
    text(34,757,'Segmentation summary',26,'#ffffff',True)
    text(34,696,name,15,bold=True)
    text(34,674,'Grid  '+' x '.join(map(str,pixels.shape[::-1]))+'     |     Spacing  '+' x '.join(f'{i:.3g}' for i in spacing)+' mm     |     Cutoff  '+str(stats['cutoff']))
    for x,title,value in zip([34,155,275,425],['Dice','IoU','Predicted volume','Reference volume'],[f"{stats['dice']:.4f}",f"{stats['iou']:.4f}",f"{stats['predicted']:.3f} mL",f"{stats['reference']:.3f} mL"]):
        text(x,634,title,10);text(x,610,value,16,'#006e64',True)
    z=int(np.argmax(((labels&2)>0).sum((1,2))))
    if not stats['reference']:z=int(np.argmax((labels&1).sum((1,2))))
    original=np.repeat(pixels[z,::-1,:,None],3,axis=2)
    view=original.copy()
    for n,col in enumerate([(255,115,69),(180,135,255),(47,222,168)],1):
        view[labels[z,::-1]==n]=col
    for x,img,label in ((34,original,'Original'),(311,view,'Mask comparison')):
        text(x,575,f'{label}   /   Axial {z+1}',11,bold=True)
        ratio=img.shape[1]*spacing[0]/(img.shape[0]*spacing[1])
        w,h=244*min(1,ratio),244*min(1,1/ratio)
        c.drawImage(ImageReader(Image.fromarray(img)),x+(244-w)/2,311+(244-h)/2,w,h)
    for i,(label,k,color) in enumerate([('Overlap','tp','#00715b'),('Extra','fp','#af4515'),('Missed','fn','#6435ac')]):
        text(34+i*176,283,f"{label}   {stats[k]:,} voxels",11,color,True)
    text(34,237,'Model output',14,bold=True)
    delta=stats['predicted']-stats['reference']
    for i,line in enumerate([
        f'Predicted minus reference volume is {delta:+.3f} mL across the full study.',
        f"{stats['ambiguous']:,} voxels have model scores from 0.40 to 0.60.",
        'This range is a visual ambiguity indicator. Scores are uncalibrated.',
        'Volumes use mask voxel counts multiplied by voxel spacing.',
        'The selected image shows one slice. Metrics cover the whole volume.']):
        text(34,212-18*i,line)
    text(34,78,'Educational research only. No diagnosis or clinical validation.',11,'#99400e',True)
    text(34,56,'Generated locally from the U-Net output and supplied reference mask.',10)
    c.save()
    return buf.getvalue()
