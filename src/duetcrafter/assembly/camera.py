"""Shared projection contract for fitting, rasterization and control lifting."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares


def rotation(camera):
    return Rotation.from_euler('xyz', camera['rotation_xyz_degrees'], degrees=True).as_matrix()


def focal_length(camera):
    return float(camera.get('focal_pixels') or camera['size'][1] / (2*np.tan(np.radians(camera.get('fov_degrees',30))/2)))


def perspective(camera):
    return camera.get('projection','orthographic') == 'perspective'


def project(points, camera):
    p=(np.asarray(points)-np.asarray(camera.get('center',[0.,0.,0.]))) @ rotation(camera).T
    if perspective(camera):
        depth=camera['distance']-p[...,2]
        # Behind-camera observations are rejected by solvers, not silently mirrored.
        scale=focal_length(camera)/np.maximum(depth,1e-8)
        return p[...,:2]*np.expand_dims(scale,-1)*[1.,-1.]+[camera['cx'],camera['cy']]
    return p[...,:2]*[camera['scale'],-camera['scale']]+[camera['cx'],camera['cy']]


def resized_camera(camera,size):
    c=dict(camera); w,h=c['size'];ratio=size/max(w,h)
    c.update(size=[max(1,round(w*ratio)),max(1,round(h*ratio))],
             scale=c['scale']*ratio,cx=c['cx']*ratio,cy=c['cy']*ratio)
    if perspective(c):c['focal_pixels']=focal_length(camera)*ratio
    return c


def camera_ray(pixel,camera):
    r=rotation(camera);q=np.asarray(pixel)-[camera['cx'],camera['cy']]
    if perspective(camera):
        origin=np.array([0.,0.,camera['distance']])@r
        direction=np.array([q[0]/focal_length(camera),-q[1]/focal_length(camera),-1.])@r
    else:
        origin=np.array([q[0]/camera['scale'],-q[1]/camera['scale'],0.])@r
        direction=np.array([0.,0.,-1.])@r
    return origin+np.asarray(camera.get('center',[0.,0.,0.])),direction/np.linalg.norm(direction)


def lift_pixels(rows,cameras,max_error=8.):
    """Triangulate >=2 distinct observable views, then minimize pixel error."""
    if len(rows)<2 or len({r['view'] for r in rows})!=len(rows):
        raise ValueError('At least two distinct views required per moving control')
    A=[];b=[]
    for row in rows:
        origin,direction=camera_ray(row['target_pixel'],cameras[row['view']])
        matrix=np.eye(3)-np.outer(direction,direction);A.append(matrix);b.append(matrix@origin)
    A=np.concatenate(A);b=np.concatenate(b)
    if np.linalg.svd(A,compute_uv=False)[-1]<1e-3:raise ValueError('Control depth is unobservable')
    start=np.linalg.lstsq(A,b,rcond=None)[0]
    def residual(x):return np.concatenate([project(x[None],cameras[r['view']])[0]-r['target_pixel'] for r in rows])
    fit=least_squares(residual,start,max_nfev=100)
    for row in rows:
        c=cameras[row['view']]
        if perspective(c) and c['distance']-(rotation(c)@(fit.x-np.asarray(c.get('center',[0.,0.,0.]))))[2]<=c.get('near',.01):
            raise ValueError('Control target lies behind camera/near plane')
    error=float(np.sqrt(np.mean(residual(fit.x)**2)))
    if not fit.success or not np.isfinite(fit.x).all() or error>max_error:
        raise ValueError('Inconsistent control target reprojection')
    return fit.x,error
