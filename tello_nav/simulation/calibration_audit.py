"""Independent rendered 3D target audit, using static X500 base/camera mounting.

Only Gazebo camera poses are commanded. No PX4, motors or flight client starts.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .realistic_worlds import base,solid
from .realism_capture import session,settle
from .rgb_camera import aligned_reference,rig_contract


def project(points,origin,yaw,k):
    delta=np.asarray(points)-np.asarray(origin)
    c,s=math.cos(yaw),math.sin(yaw)
    # World -> body FLU, then optical right/down/forward = -Y/-Z/+X.
    forward=c*delta[:,0]+s*delta[:,1]
    if np.any(forward<=0):raise ValueError('target must be in front of camera')
    left=-s*delta[:,0]+c*delta[:,1]
    up=delta[:,2];K=np.asarray(k.k).reshape(3,3)
    return np.c_[K[0,2]-K[0,0]*left/forward-.5,
                 K[1,2]-K[1,1]*up/forward-.5],np.c_[-left/forward,-up/forward]


def run(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=False)
    tree,w=base();solid(w,'backdrop',(10.1,0,4),(.2,30,12),(.12,.12,.12))
    targets=[]
    for y in (-1.35,0,1.35):
        for z in (.7,1.5,2.3):
            name=f'y{y}_z{z}'
            solid(w,name,(3.001,y,z),(.002,.2,.2),(0,1,0),emissive=(0,1,0))
            targets.append(dict(id=name,center=[3,y,z],corners=[[3,y+dy,z+dz] for dy,dz in [(-.1,-.1),(.1,-.1),(.1,.1),(-.1,.1)]]))
    report=dict(schema='independent_rendered_calibration_v1',no_flight=True,qualification_report=False,
        targets=targets,rows=[],clipping=[],body_to_optical_rotation=[[0,-1,0],[0,0,-1],[1,0,0]],
        optical_origin_in_body_FLU_m=[.13233,0,.26078])
    observed=[];normalized=[];corner_errors=[]
    with session(args.px4_root,root/'server',tree,mounted=True) as (camera,overlay,server):
        report['rig']=rig_contract(overlay)
        for i,(origin,yaw) in enumerate([((0,0,1.5),0),((-.6,.15,1.4),-.1),((.3,-.1,1.55),.1)]):
            rgb,gt,rk,dk=settle(camera,origin,yaw,mounted=True)
            image=rgb.rgb.copy();mask=cv2.inRange(image,np.array([0,140,0]),np.array([100,255,100]))
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            contours=[c for c in contours if cv2.contourArea(c)>30]
            centers=[]
            for contour in contours:
                m=cv2.moments(contour);centers.append([m['m10']/m['m00'],m['m01']/m['m00']])
            if len(centers)!=9:raise RuntimeError(f'expected 9 independent targets; detected {len(centers)}')
            reference=aligned_reference(gt.depth,dk,rk)
            row=dict(origin=origin,yaw_rad=yaw,rgb_timestamp_s=rgb.timestamp,gt_timestamp_s=gt.timestamp,targets=[])
            for target in targets:
                center,norm=project([target['center']],origin,yaw,rk)
                index=int(np.argmin(np.linalg.norm(np.asarray(centers)-center,axis=1)))
                measured=np.array(centers[index]);observed.append(measured);normalized.append(norm[0])
                expected,_=project(target['corners'],origin,yaw,rk)
                polygon=cv2.approxPolyDP(contours[index],.7,True).reshape(-1,2)
                distances=np.linalg.norm(expected[:,None,:]-polygon[None,:,:],axis=2).min(axis=1)
                corner_errors.extend(distances.tolist())
                targetmask=np.zeros(mask.shape,'u1');cv2.drawContours(targetmask,contours,index,255,-1)
                targetmask=cv2.erode(targetmask,np.ones((5,5),'u1'))>0
                # Plane x=3: solve each optical ray intersection, not Euclidean range.
                K=np.array(rk.k).reshape(3,3);u,v=np.meshgrid(np.arange(rk.width)+.5,np.arange(rk.height)+.5)
                a=(u-K[0,2])/K[0,0];dx=math.cos(yaw)+math.sin(yaw)*a
                analytic=(3-origin[0])/dx
                valid=targetmask&np.isfinite(reference)
                error=reference[valid]-analytic[valid]
                row['targets'].append(dict(id=target['id'],expected_center_px=center[0].tolist(),
                    observed_center_px=measured.tolist(),center_residual_px=float(np.linalg.norm(measured-center[0])),
                    corner_residuals_px=distances.tolist(),depth_Z_RMSE_m=float(np.sqrt(np.mean(error**2))),
                    valid_interior_pixels=int(valid.sum())))
                cv2.polylines(image,[np.round(expected).astype('i4')],True,(255,50,50),1)
                cv2.circle(image,tuple(np.round(measured).astype(int)),2,(0,0,255),-1)
            cv2.imwrite(str(root/f'projection_{i}.png'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
            np.save(root/f'reference_{i}.npy',reference);report['rows'].append(row)
        observed=np.asarray(observed);normalized=np.asarray(normalized)
        fx,cx=np.linalg.lstsq(np.c_[normalized[:,0],np.ones(len(normalized))],observed[:,0],rcond=None)[0]
        fy,cy=np.linalg.lstsq(np.c_[normalized[:,1],np.ones(len(normalized))],observed[:,1],rcond=None)[0]
        report['render_fitted_K_edge_diagnostic_only']=[[float(fx),0,float(cx+.5)],[0,float(fy),float(cy+.5)],[0,0,1]]
        report['declared_K_edge']=np.array(rk.k).reshape(3,3).tolist()
        report['rgb_size']=[rk.width,rk.height];report['depth_size']=[dk.width,dk.height]
        report['FOV_rad']=dict(rgb_horizontal=1.204,rgb_vertical=2*math.atan(rk.height/(2*np.array(rk.k).reshape(3,3)[1,1])),
            depth_horizontal=1.274,depth_vertical=2*math.atan(dk.height/(2*np.array(dk.k).reshape(3,3)[1,1])))
        report['corner_residual_p95_px']=float(np.percentile(corner_errors,95));report['corner_residual_max_px']=float(max(corner_errors))
        report['camera_info_received']={key:camera.rgb_snapshot()[key] for key in ('rgb_info_received','depth_info_received')}
        for distance in (.05,.15,.25,18.,20.,105.):
            rgb,gt,rk,dk=settle(camera,(3-distance,0,1.5),mounted=True)
            patch=rgb.rgb[178:182,318:322]
            green=(patch[:,:,1]>140)&(patch[:,:,0]<100)&(patch[:,:,2]<100)
            center=gt.depth[239:241,319:321]
            report['clipping'].append(dict(target_distance_m=distance,rgb_center_green_pixels=int(green.sum()),
                gt_center_valid_pixels=int(np.isfinite(center).sum()),
                gt_center_median_Z_m=float(np.nanmedian(center)) if np.isfinite(center).any() else None))
        report['clip_settings_m']=dict(rgb=[.1,100],depth=[.2,19.1])
        report['oblique_far_clipping']=[]
        for distance in (18.,20.):
            origin=(3-distance,0,1.5);yaw=.55
            rgb,gt,rk,dk=settle(camera,origin,yaw,mounted=True)
            uv,_=project([[3,0,1.5]],origin,yaw,rk);duv,_=project([[3,0,1.5]],origin,yaw,dk)
            x,y=np.round(uv[0]).astype(int);dx,dy=np.round(duv[0]).astype(int)
            pixel=rgb.rgb[max(0,y-1):y+2,max(0,x-1):x+2]
            g=gt.depth[max(0,dy-1):dy+2,max(0,dx-1):dx+2]
            green=(pixel[:,:,1]>140)&(pixel[:,:,0]<100)&(pixel[:,:,2]<100)
            report['oblique_far_clipping'].append(dict(ray_range_m=distance,expected_optical_Z_m=distance*math.cos(yaw),
                yaw_rad=yaw,rgb_target_green_pixels=int(green.sum()),gt_patch_valid_pixels=int(np.isfinite(g).sum()),
                gt_patch_median_Z_m=float(np.nanmedian(g)) if np.isfinite(g).any() else None))
    # Verify actual upstream DA3 preprocessing with K, without loading a checkpoint.
    from depth_anything_3.utils.io.input_processor import InputProcessor
    K=np.array(report['declared_K_edge'],dtype='f4')
    pixels=np.zeros((360,640,3),dtype='u1')
    tensor,_,processed=InputProcessor()([pixels],intrinsics=K[None],process_res=504,sequential=True)
    report['DA3_actual_processed_size_hw']=list(tensor.shape[-2:]);report['DA3_actual_processed_K_edge']=processed[0].tolist()
    report['Metric3D_actual_resize_hw']=[598,1064];report['Metric3D_padding_tblr']=[9,9,0,0]
    actual=K.copy();actual[0]*=1064/640;actual[1]*=598/360;actual[1,2]+=9
    report['Metric3D_geometric_processed_K_edge']=actual.tolist()
    report['Metric3D_wrapper_horizontal_focal_px']=float(K[0,0]*1064/640)
    (root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('Independent target calibration audit saved to',root,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--px4-root',required=True);p.add_argument('--output',required=True)
    run(p.parse_args())
