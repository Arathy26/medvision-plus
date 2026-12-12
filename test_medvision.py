import unittest
from pathlib import Path
import tempfile
from io import BytesIO
import numpy as np
import nibabel as nib
import pydicom
from pydicom.data import get_testdata_file
from imaging import dicom, nifti
from model import metrics, phantom
from research import train, evaluate
import run


class MedVisionTests(unittest.TestCase):
    def test_demos(self):
        for kind in ['atlas','CT','MR','100']:
            meta=run.demo(kind)
            self.assertEqual(len(run.pixels(meta['id']).body),np.prod(meta['shape']))
            if min(meta['shape'])>1:
                self.assertGreater(len(run.mesh(meta['id'],80).body),100)
            if kind=='100':
                result=run.segment(meta['id'],.5)
                self.assertGreater(float(result.headers['X-Dice']),.85)
            else:
                with self.assertRaises(run.HTTPException):
                    run.segment(meta['id'],.5)

    def test_dicom_series(self):
        dataset=pydicom.dcmread(get_testdata_file('CT_small.dcm'))
        files=[]
        for z in [3,1,2]:
            dataset.ImagePositionPatient=[0,0,z*2]
            dataset.RescaleIntercept=z
            f=BytesIO()
            dataset.save_as(f)
            files.append(f.getvalue())
        array,spacing=dicom(files)
        self.assertEqual(spacing[-1],2)
        self.assertEqual(array.shape,(3,128,128))
        self.assertTrue(np.allclose(np.diff(array,axis=0),1))
        with self.assertRaises(ValueError):
            dicom(files+files[:1])

    def test_orientation(self):
        data=np.arange(120,dtype=np.float32).reshape(4,5,6)
        image=nib.Nifti1Image(data,np.diag([-2,1,3,1]))
        array,spacing=nifti(image.to_bytes())
        np.testing.assert_array_equal(array,data[::-1].T)
        self.assertEqual(spacing,[2,1,3])

    def test_scores(self):
        a=np.array([True,True,False])
        b=np.array([False,True,True])
        self.assertEqual(metrics(a,b),dict(dice=.5,iou=1/3))

    def test_training_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for split,seed in [('train',55),('test',56)]:
                case=root/split/'case1'
                case.mkdir(parents=True)
                image,mask=phantom(seed,32)
                for name,array in [('image',image),('mask',mask)]:
                    nib.save(nib.Nifti1Image(array.T.astype('float32'),np.eye(4)),case/(name+'.nii.gz'))
            train(root/'train',1,root/'weights.pt')
            evaluate(root/'test'/'case1',root/'weights.pt',root/'result')
            self.assertTrue((root/'result'/'metrics.json').exists())
            self.assertEqual(nib.load(root/'result'/'prediction.nii.gz').shape,(32,32,32))

class ReportTests(unittest.TestCase):
    def test_spacing(self):
        p=np.array([.2,.51,.75])
        labels,s=run.summarize(p,np.array([True,False,True]),[1,2,3],.5)
        self.assertAlmostEqual(s['predicted'],.012)
        self.assertEqual(s['ambiguous'],1)
        self.assertEqual(labels.tolist(),[2,1,3])
    def test_reports(self):
        for kind in ['100','101','102']:
            case=run.demo(kind)
            key=case['id']
            r=run.segment(key,.5,'full')
            self.assertEqual(len(r.body),2*np.prod(case['shape']))
            self.assertGreater(len(run.segment(key,.5,'mesh').body),100)
            self.assertTrue(run.segment(key,.5,'pdf').body.startswith(b'%PDF'))
