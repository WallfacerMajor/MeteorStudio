"""Bright-star asterisms propose transforms; only verified PSF centres are exported."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree


@lru_cache(maxsize=192)
def seed_catalogue(filename, stamp):
    rows = []
    for line in Path(filename).read_text(encoding='utf-8', errors='replace').splitlines():
        if not line or line.startswith('#'):
            continue
        c = line.split()
        if len(c) < 16:
            continue
        try:
            amp, x, y, fx, fy, mag = map(float, (c[3], c[5], c[6], c[7], c[8], c[13]))
        except ValueError:
            continue
        # Saturated bright stars may seed geometry, but are NOT final control points.
        if np.isfinite([amp,x,y,fx,fy,mag]).all() and amp > 10 and .8 < fx < 8 and .8 < fy < 8:
            rows.append((mag, x-.5, y-.5))
    rows.sort()
    return np.array([r[1:] for r in rows], dtype=np.float32).reshape(-1,2)


def seeds(path, fallback):
    if path is not None:
        filename = Path(path).with_name(Path(path).stem + '_stars.lst')
        if filename.is_file():
            result = seed_catalogue(str(filename), filename.stat().st_mtime_ns)
            if len(result) >= 12:
                return result
    return fallback


def triangles(points):
    if len(points) < 8:
        raise ValueError('亮星数量不足')
    near = cKDTree(points).query(points, k=min(10,len(points)))[1]
    inds = np.array(sorted({tuple(sorted((i,int(j),int(k))))
        for i,ns in enumerate(near) for j,k in combinations(ns[1:],2)}))
    t = points[inds]
    lengths = np.stack([np.linalg.norm(t[:,1]-t[:,2],axis=1),
        np.linalg.norm(t[:,0]-t[:,2],axis=1),np.linalg.norm(t[:,0]-t[:,1],axis=1)],axis=1)
    order = np.argsort(lengths,axis=1)
    sides = np.take_along_axis(lengths,order,axis=1)
    inds = np.take_along_axis(inds,order,axis=1)
    good = (sides[:,2]>1)&(sides[:,0]>.2*sides[:,2])&((sides[:,0]+sides[:,1])>1.05*sides[:,2])
    return sides[good,:2]/sides[good,2:], inds[good]


def sane_transform(h, source, target):
    if h is None or not np.isfinite(h).all():
        return False
    # Reject collapsed homographies: many stars mapping to one point is not a match.
    lo, hi = np.min(source,axis=0), np.max(source,axis=0)
    corners = np.float32([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])
    denominator = corners @ h[2,:2] + h[2,2]
    if np.min(denominator)*np.max(denominator) <= 0:
        return False
    projected = cv2.perspectiveTransform(corners[:,None],h)[:,0]
    area = abs(cv2.contourArea(projected))
    original = max(1.,abs(cv2.contourArea(corners)))
    if not .04 < area/original < 25 or not cv2.isContourConvex(projected):
        return False
    centre = np.mean(source,axis=0)
    basis = np.float32([centre,centre+[1,0],centre+[0,1]])
    basis = cv2.perspectiveTransform(basis[:,None],h)[:,0]
    singular = np.linalg.svd((basis[1:]-basis[0]).T,compute_uv=False)
    return singular[-1]>.15 and singular[0]<6 and singular[0]/singular[-1]<5


def triangle_transform(a,b):
    da,ia = triangles(a)
    db,ib = triangles(b)
    dist,near = cKDTree(db).query(da,k=5,distance_upper_bound=.015)
    votes = np.zeros((len(a),len(b)),np.int32)
    for rank in range(5):
        good = np.isfinite(dist[:,rank])
        x,y = ia[good],ib[near[good,rank]]
        np.add.at(votes,(x.ravel(),y.ravel()),1)
    idx = votes.argmax(axis=1)
    strength = votes[np.arange(len(a)),idx]
    keep = strength>=3
    source,target = a[keep],b[idx[keep]]
    if len(source)<12:
        raise ValueError('三角形投票不足')
    h,mask = cv2.findHomography(source,target,cv2.USAC_MAGSAC,2.5,maxIters=20000,confidence=.999)
    if mask is None or mask.sum()<12 or not sane_transform(h,a,b):
        raise ValueError('三角形几何关系未通过验证')
    return h


def refine(h,a,b,dimensions):
    if not sane_transform(h,a,b):
        raise ValueError('变换退化或尺度异常')
    source=target=None
    for radius in (5.,3.,2.):
        predicted=cv2.perspectiveTransform(a[:,None],h)[:,0]
        distances,nearest=cKDTree(b).query(predicted)
        reverse=cKDTree(predicted).query(b)[1]
        keep=(distances<radius)&(reverse[nearest]==np.arange(len(a)))
        source,target=a[keep],b[nearest[keep]]
        if len(source)<12:
            raise ValueError('互相确认的星心少于 12 组')
        h,mask=cv2.findHomography(source,target,cv2.USAC_MAGSAC,1.5,maxIters=20000,confidence=.999)
        if mask is None or mask.sum()<12 or not sane_transform(h,a,b):
            raise ValueError('星心变换未通过验证')
        accepted=mask.ravel().astype(bool)
        source,target=source[accepted],target[accepted]
    errors=np.linalg.norm(cv2.perspectiveTransform(source[:,None],h)[:,0]-target,axis=1)
    if np.median(errors)>1 or np.percentile(errors,90)>1.8:
        raise ValueError('星心匹配残差过大')
    for points in (source,target):
        if cv2.contourArea(cv2.convexHull(points))<dimensions['pw']*dimensions['ph']*.02:
            raise ValueError('星心覆盖范围不足')
    return source,target,float(np.median(errors))


def match_geometry(a_path,b_path,a,b,dimensions):
    aa,bb=seeds(a_path,a),seeds(b_path,b)
    for count in (80,160):
        try:
            h=triangle_transform(aa[:count],bb[:count])
            return refine(h,a,b,dimensions)
        except (ValueError,cv2.error,np.linalg.LinAlgError):
            continue
    raise ValueError('亮星排列匹配未通过验证')
