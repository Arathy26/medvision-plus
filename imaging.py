"""Convert bounded scalar NIfTI or classic DICOM series to display arrays in Z,Y,X order."""
from io import BytesIO
import gzip
import numpy as np
import nibabel as nib
from nibabel.processing import resample_to_output
import pydicom
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D, vtkQuadricDecimation
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

MAX_BYTES = 256 * 1024**2
MAX_VOXELS = 48_000_000


def canonical(image):
    if len(image.shape) != 3 or min(image.shape) < 1 or np.prod(image.shape, dtype=float) > MAX_VOXELS:
        raise ValueError('Select one 3D volume with up to 48 million voxels.')
    image = nib.as_closest_canonical(image)
    spacing = nib.affines.voxel_sizes(image.affine)
    if not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError('The image has invalid spacing.')
    if not np.allclose(image.affine[:3,:3], np.diag(spacing), atol=1e-4):
        if min(image.shape) == 1:
            raise ValueError('An oblique DICOM needs the complete series.')
        extent = np.abs(image.affine[:3,:3]) @ (np.array(image.shape)-1)
        if np.prod(np.ceil(extent/spacing)+1) > MAX_VOXELS:
            raise ValueError('Resampled volume would exceed 48 million voxels.')
        image = resample_to_output(image, voxel_sizes=spacing, order=1)
    return image.get_fdata(dtype=np.float32).T.copy(), spacing.tolist()


def nifti(raw):
    if raw.startswith(b'\x1f\x8b'):
        with gzip.GzipFile(fileobj=BytesIO(raw)) as file:
            raw = file.read(MAX_BYTES+1)
    if len(raw) > MAX_BYTES or raw[344:348] != b'n+1\0':
        raise ValueError('Expected a single-file NIfTI-1 volume under 256 MiB.')
    image = nib.Nifti1Image.from_bytes(raw)
    if image.get_data_dtype().kind not in 'iuf':
        raise ValueError('Only scalar NIfTI intensities are supported.')
    return canonical(image)


def dicom(files):
    series = [pydicom.dcmread(BytesIO(raw)) for raw in files]
    first = series[0]
    if first.Modality not in ('CT','MR') or not first.get('SeriesInstanceUID'):
        raise ValueError('Choose a single conventional CT or MR series.')
    orientation = np.array(first.ImageOrientationPatient, float).reshape(2,3)
    normal = np.cross(*orientation)
    spacing = np.array(first.PixelSpacing, float)
    if not np.allclose(orientation @ orientation.T,np.eye(2),atol=.001) or min(spacing)<=0:
        raise ValueError('Invalid image geometry.')
    if first.Rows*first.Columns*len(series)>MAX_VOXELS:
        raise ValueError('Series exceeds 48 million voxels.')
    for item in series:
        if (item.SeriesInstanceUID != first.SeriesInstanceUID or item.Modality != first.Modality
            or item.get('FrameOfReferenceUID') != first.get('FrameOfReferenceUID')
            or (item.Rows,item.Columns) != (first.Rows,first.Columns)
            or int(item.get('NumberOfFrames',1)) != 1 or item.SamplesPerPixel != 1
            or item.PhotometricInterpretation != 'MONOCHROME2'
            or not np.allclose(item.ImageOrientationPatient,orientation.ravel(),atol=1e-4)
            or not np.allclose(item.PixelSpacing,spacing)):
            raise ValueError('Choose one consistent single-frame MONOCHROME2 series.')
    series.sort(key=lambda item: np.dot(normal,item.ImagePositionPatient))
    positions = np.asarray([i.ImagePositionPatient for i in series],float)
    step = normal * float(first.get('SliceThickness') or 1)
    if len(series)>1:
        diffs = np.diff(positions,axis=0)
        step = diffs.mean(0)
        if np.dot(normal,step)<.001 or not np.allclose(diffs,step,atol=.03):
            raise ValueError('Duplicate or uneven slice positions. Select one complete series.')
    slices = [s.pixel_array.astype('float32')*float(s.get('RescaleSlope',1))+float(s.get('RescaleIntercept',0)) for s in series]
    affine = np.eye(4)
    affine[:3,:3] = np.column_stack((orientation[0]*spacing[1],orientation[1]*spacing[0],step))
    affine[:3,3] = positions[0]
    affine[:2] *= -1  # DICOM LPS to RAS
    return canonical(nib.Nifti1Image(np.stack(slices).T,affine))


def display(data):
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        raise ValueError('Scan contains no finite intensities.')
    low, high = np.percentile(finite,[.1,99.95])
    if high <= low:
        low, high = finite.min(),finite.max()
    mapped = (data-low)*(255/max(float(high-low),1e-8))
    return np.nan_to_num(mapped).clip(0,255).astype('uint8')


def surface(volume, spacing, level):
    stride = max(1, int(np.ceil(max(volume.shape)/150)))
    array = np.ascontiguousarray(volume[::stride,::stride,::stride])
    grid = vtkImageData()
    grid.SetDimensions(*array.shape[::-1])
    grid.SetSpacing(*(np.array(spacing)*stride))
    grid.GetPointData().SetScalars(numpy_to_vtk(array.ravel(),deep=True))
    contour = vtkFlyingEdges3D()
    contour.SetInputData(grid)
    contour.SetValue(0,level)
    contour.Update()
    poly = contour.GetOutput()
    if not poly.GetNumberOfPolys():
        raise ValueError('No surface at this threshold. Choose another value.')
    if poly.GetNumberOfPolys()>100000:
        reduce = vtkQuadricDecimation()
        reduce.SetInputData(poly)
        reduce.SetTargetReduction(1-100000/poly.GetNumberOfPolys())
        reduce.Update()
        poly = reduce.GetOutput()
    points = vtk_to_numpy(poly.GetPoints().GetData()).astype('<f4')
    faces = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).astype('<u4')
    return np.array([points.size],dtype='<u4').tobytes()+points.tobytes()+faces.tobytes()
