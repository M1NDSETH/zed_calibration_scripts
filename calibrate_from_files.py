#!/usr/bin/env python3
"""Offline stereo calibration with comparison on independent held-out pairs."""
import argparse
import csv
import json
import sys
from pathlib import Path


def export_zed_pinhole(source, cv, np):
    """Export the SDK layout verified on the ZED Mini, with T in millimeters."""
    fs = cv.FileStorage(str(source), cv.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise OSError(f"Cannot open {source}")
    try:
        if fs.getNode("model").string() != "pinhole":
            raise ValueError("ZED export in this script is available for pinhole only")
        width, height = (
            int(fs.getNode(key).real()) for key in ("image_width", "image_height")
        )
        matrices = {key: fs.getNode(key).mat() for key in ("M1", "M2", "D1", "D2", "R", "T")}
    finally:
        fs.release()

    if min(width, height) <= 0:
        raise ValueError("Missing or invalid image dimensions")
    if any(value is None or not np.isfinite(value).all() for value in matrices.values()):
        raise ValueError("Missing or nonfinite calibration matrices")
    if any(matrices[key].shape != (3, 3) for key in ("M1", "M2", "R")):
        raise ValueError("Expected 3×3 camera and rotation matrices")
    for key in ("D1", "D2"):
        if matrices[key].size != 5:
            raise ValueError(f"Expected five pinhole coefficients in {key}")

    rotation = cv.Rodrigues(matrices["R"].astype(np.float64))[0]
    translation = matrices["T"].reshape(3, 1)
    if translation[0, 0] >= 0:
        raise ValueError("Expected negative T_x; check left/right camera order")

    sdk_matrices = {
        "K_LEFT": matrices["M1"],
        "K_RIGHT": matrices["M2"],
        "D_LEFT": np.pad(matrices["D1"].ravel(), (0, 9)).reshape(1, 14),
        "D_RIGHT": np.pad(matrices["D2"].ravel(), (0, 9)).reshape(1, 14),
        "R": rotation,
        "T": translation,
    }
    # Write the legacy header explicitly: FileStorage in OpenCV 5 emits YAML 1.2.
    lines = ["%YAML:1.0", "---", f"Size: [ {width}, {height} ]"]
    for key, matrix in sdk_matrices.items():
        rows, cols = matrix.shape
        values = ", ".join(repr(float(value)) for value in matrix.flat)
        lines.extend([
            f"{key}: !!opencv-matrix",
            f"   rows: {rows}",
            f"   cols: {cols}",
            "   dt: d",
            f"   data: [ {values} ]",
        ])
    target = source.with_name("zed_pinhole_sdk.yml")
    target.write_text("\n".join(lines) + "\n", encoding="ascii")
    return target


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,help='Folder with left/ and right/')
    p.add_argument('--square-size',type=float,help='Measured square side in mm')
    p.add_argument('--cols',type=int,default=11)
    p.add_argument('--rows',type=int,default=8)
    p.add_argument('--model',choices=['all','pinhole','rational','thin-prism','fisheye'],default='all')
    p.add_argument('--holdout',type=int,default=5,help='Last N detected pairs reserved for comparison')
    p.add_argument('--exclude',nargs='*',type=int,default=[],help='Pair numbers to skip; files remain intact')
    p.add_argument('--out',type=Path,help='Output directory; default INPUT/results')
    p.add_argument('--classic',action='store_true',help='Use classic detector instead of SB when available')
    p.add_argument('--export-zed', type=Path, metavar='CALIBRATION_YML',
                   help='Export an existing pinhole calibration without recalibrating')
    a=p.parse_args()
    if a.export_zed is not None and (a.input is not None or a.square_size is not None):
        p.error('--export-zed is a separate mode; omit --input and --square-size')
    if a.export_zed is None and (a.input is None or a.square_size is None):
        p.error('Calibration requires --input and --square-size')
    if a.export_zed is None and (not float('-inf') < a.square_size < float('inf') or a.square_size<=0 or a.cols<3 or a.rows<3 or a.holdout<0):
        p.error('Positive square size, at least 3x3 corners, nonnegative holdout required')
    try:
        import numpy as np
        import cv2 as cv
    except Exception as e:
        print(f'Import failed: {e}\nPython: {sys.executable}\nSee README.',file=sys.stderr); return 2
    print(f'NumPy {np.__version__}; OpenCV {cv.__version__}',flush=True)
    if a.export_zed is not None:
        try:
            print(f'ZED SDK YAML: {export_zed_pinhole(a.export_zed, cv, np).resolve()}')
        except (cv.error, OSError, ValueError) as error:
            print(f'ZED export failed: {error}', file=sys.stderr)
            return 2
        return 0
    out=a.out or a.input/'results'; out.mkdir(parents=True,exist_ok=True)
    # Never overwrite previously computed results.
    root=out; run=1
    while (root/f'run_{run:03d}').exists(): run+=1
    out=root/f'run_{run:03d}'; out.mkdir()
    pattern=(a.cols,a.rows)
    criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_MAX_ITER,100,1e-7)
    obj=np.zeros((a.cols*a.rows,3),np.float32)
    obj[:,:2]=np.mgrid[0:a.cols,0:a.rows].T.reshape(-1,2)*a.square_size
    def index(folder):
        result={}
        for f in sorted(folder.glob('*.png')):
            tail=f.stem.split('_')[-1]
            if tail.isdigit():
                k=int(tail)
                if k in result: raise ValueError(f'Duplicate pair index {k}: {folder}')
                result[k]=f
        return result
    l,r=index(a.input/'left'), index(a.input/'right')
    def detect(gray):
        if not a.classic and hasattr(cv,'findChessboardCornersSB'):
            ok,corners=cv.findChessboardCornersSB(gray,pattern,cv.CALIB_CB_NORMALIZE_IMAGE|cv.CALIB_CB_EXHAUSTIVE|cv.CALIB_CB_ACCURACY)
            if ok:return corners.astype(np.float32).reshape(-1,1,2)
        ok,corners=cv.findChessboardCorners(gray,pattern,cv.CALIB_CB_ADAPTIVE_THRESH|cv.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:return None
        return cv.cornerSubPix(gray,corners,(5,5),(-1,-1),criteria).reshape(-1,1,2)
    pairs=[]; skipped=[]; size=None
    for k in sorted(l.keys()|r.keys()):
        if k in a.exclude: skipped.append((k,'excluded')); continue
        if k not in l or k not in r: skipped.append((k,'unpaired')); continue
        gl=cv.imread(str(l[k]),cv.IMREAD_GRAYSCALE); gr=cv.imread(str(r[k]),cv.IMREAD_GRAYSCALE)
        if gl is None or gr is None or gl.shape!=gr.shape:
            skipped.append((k,'unreadable or size mismatch')); continue
        s=gl.shape[::-1]
        if size is not None and size!=s: skipped.append((k,'different resolution')); continue
        cl,cr=detect(gl),detect(gr)
        if cl is None or cr is None:
            skipped.append((k,'board not detected in both images')); print(f'{k}: board missing',flush=True); continue
        # Same board orientation for stereo. A 180-degree reversal is possible on symmetric boards.
        vl=cl[-1,0]-cl[0,0]; vr=cr[-1,0]-cr[0,0]
        if np.dot(vl,vr)<0: cr=cr[::-1].copy()
        size=s; pairs.append((k,cl,cr)); print(f'{k}: OK',flush=True)
    with open(out/'skipped.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['pair','reason']); w.writerows(skipped)
    if len(pairs)-a.holdout<10:
        print(f'Only {len(pairs)} valid pairs, holdout {a.holdout}; need >=10 training pairs (prefer 25+).',file=sys.stderr);return 2
    train=pairs[:-a.holdout] if a.holdout else pairs
    test=pairs[-a.holdout:] if a.holdout else []
    models=['pinhole','rational','thin-prism','fisheye'] if a.model=='all' else [a.model]
    summary=[]
    def rms(delta):return float(np.sqrt(np.mean(np.sum(np.asarray(delta)**2,axis=-1))))
    for model in models:
        print(f'\n=== {model} | train {len(train)}, holdout {len(test)} ===',flush=True)
        fish=model=='fisheye'; folder=out/model; folder.mkdir()
        try:
            op=[obj.copy() for _ in train]; lp=[x[1] for x in train]; rp=[x[2] for x in train]
            if fish:
                op=[x.reshape(-1,1,3).astype(np.float64) for x in op]
                lp=[x.reshape(-1,1,2).astype(np.float64) for x in lp]; rp=[x.reshape(-1,1,2).astype(np.float64) for x in rp]
                def mono(imgs):
                    result=cv.fisheye.calibrate(op,imgs,size,np.zeros((3,3)),np.zeros((4,1)),flags=cv.fisheye.CALIB_RECOMPUTE_EXTRINSIC|cv.fisheye.CALIB_FIX_SKEW,criteria=criteria)
                    return result[:3]
                el,kl,dl=mono(lp); er,kr,dr=mono(rp)
                res=cv.fisheye.stereoCalibrate(op,lp,rp,kl,dl,kr,dr,size,flags=cv.fisheye.CALIB_FIX_INTRINSIC,criteria=criteria)
                es,kl,dl,kr,dr,R,T=res[:7]
            else:
                flags={'pinhole':0,'rational':cv.CALIB_RATIONAL_MODEL,'thin-prism':cv.CALIB_RATIONAL_MODEL|cv.CALIB_THIN_PRISM_MODEL}[model]
                def mono(imgs):return cv.calibrateCamera(op,imgs,size,None,None,flags=flags,criteria=criteria)[:3]
                el,kl,dl=mono(lp); er,kr,dr=mono(rp)
                es,kl,dl,kr,dr,R,T,*_=cv.stereoCalibrate(op,lp,rp,kl,dl,kr,dr,size,flags=cv.CALIB_FIX_INTRINSIC|flags,criteria=criteria)
            if not all(np.isfinite(v).all() for v in [el,er,es,kl,dl,kr,dr,R,T]): raise ValueError('Nonfinite calibration')
            base=float(np.linalg.norm(T)); print(f'L={el:.3f} R={er:.3f} stereo={es:.3f} px | baseline={base:.2f} mm',flush=True)
            # Generic OpenCV format. Not claimed to be directly compatible with ZED SDK.
            fs=cv.FileStorage(str(folder/'calibration.yml'),cv.FILE_STORAGE_WRITE)
            if not fs.isOpened():raise OSError('Cannot write calibration.yml')
            for name,v in {'model':model,'image_width':size[0],'image_height':size[1],'square_mm':a.square_size,'M1':kl,'D1':dl,'M2':kr,'D2':dr,'R':R,'T':T,'rms_left':float(el),'rms_right':float(er),'rms_stereo':float(es)}.items():fs.write(name,v)
            fs.release()
            item={'model':model,'left_rms_px':float(el),'right_rms_px':float(er),'stereo_rms_px':float(es),'baseline_mm':base,'train_pairs':len(train),'holdout_pairs':len(test)}
            summary.append(item)
            if model == 'pinhole':
                try:
                    sdk_file = export_zed_pinhole(folder/'calibration.yml', cv, np)
                    print(f'ZED SDK YAML: {sdk_file.resolve()}', flush=True)
                except (cv.error, OSError, ValueError) as error:
                    item['zed_export_error'] = str(error)
                    print(f'ZED export failed: {error}', file=sys.stderr)
            try:
                if fish:
                    R1,R2,P1,P2,Q=cv.fisheye.stereoRectify(kl,dl,kr,dr,size,R,T,flags=cv.CALIB_ZERO_DISPARITY,balance=0.0)
                else:
                    R1,R2,P1,P2,Q,*_=cv.stereoRectify(kl,dl,kr,dr,size,R,T,flags=cv.CALIB_ZERO_DISPARITY,alpha=0)
                fs=cv.FileStorage(str(folder/'rectification.yml'),cv.FILE_STORAGE_WRITE)
                for name,v in dict(R1=R1,R2=R2,P1=P1,P2=P2,Q=Q).items(): fs.write(name,v)
                fs.release()
                undist=cv.fisheye.undistortPoints if fish else cv.undistortPoints
                def project(rv,tv,K,D):
                    if fish: return cv.fisheye.projectPoints(obj.reshape(-1,1,3).astype(np.float64),rv,tv,K,D)[0]
                    return cv.projectPoints(obj,rv,tv,K,D)[0]
                def pose(c,K,D):
                    if fish:
                        pts=undist(c.astype(np.float64),K,D)
                        return cv.solvePnP(obj,pts,np.eye(3),None)
                    return cv.solvePnP(obj,c,K,D)
                hold_epi=[]; hold_proj=[]; records=[]
                for split,subset in [('train',train),('holdout',test)]:
                    for k,cl,cr in subset:
                        try:
                            u1=undist(cl.astype(np.float64),kl,dl,R=R1,P=P1);u2=undist(cr.astype(np.float64),kr,dr,R=R2,P=P2)
                            dy=np.abs(u1[:,0,1]-u2[:,0,1]); epi=float(np.sqrt(np.mean(dy**2)))
                            ok,rv,tv=pose(cl,kl,dl); ok2,rv2,tv2=pose(cr,kr,dr)
                            if not(ok and ok2): raise ValueError('solvePnP failed')
                            ml=rms(project(rv,tv,kl,dl)[:,0]-cl[:,0]); mr=rms(project(rv2,tv2,kr,dr)[:,0]-cr[:,0]);
                            rr=cv.Rodrigues(R@cv.Rodrigues(rv)[0])[0]; tt=R@tv+T.reshape(3,1)
                            cross=rms(project(rr,tt,kr,dr)[:,0]-cr[:,0])
                            if not np.isfinite([ml,mr,cross,epi]).all(): raise ValueError('nonfinite validation')
                            records.append([k,split,ml,mr,cross,epi,float(np.percentile(dy,95)),''])
                            if split=='holdout':hold_epi.extend(dy.tolist());hold_proj.append(cross)
                        except (cv.error,ValueError) as e:records.append([k,split,'','','','','',str(e)])
                with open(folder/'per_pair.csv','w',newline='') as f:
                    w=csv.writer(f);w.writerow(['pair','split','left_pose_rms_px','right_pose_rms_px','right_predicted_from_left_rms_px','rectified_vertical_rms_px','vertical_p95_px','error']);w.writerows(records)
                if hold_epi:
                    item['holdout_valid_pairs']=len(hold_proj);item['holdout_vertical_rms_px']=float(np.sqrt(np.mean(np.square(hold_epi))));item['holdout_vertical_p95_px']=float(np.percentile(hold_epi,95));item['holdout_cross_rms_px']=float(np.sqrt(np.mean(np.square(hold_proj))))
                # Rectified preview of an independent pair if available.
                k=(test or train)[0][0]; initmap=cv.fisheye.initUndistortRectifyMap if fish else cv.initUndistortRectifyMap
                maps=[initmap(K,D,rot,P,size,cv.CV_32FC1) for K,D,rot,P in [(kl,dl,R1,P1),(kr,dr,R2,P2)]]
                imgs=[cv.remap(cv.imread(str(path)),*m,cv.INTER_LINEAR) for path,m in zip((l[k],r[k]),maps)]
                preview=np.hstack(imgs)
                for y in range(30,size[1],40):cv.line(preview,(0,y),(preview.shape[1]-1,y),(0,255,0),1)
                cv.imwrite(str(folder/'rectified_preview.png'),preview)
            except (cv.error,ValueError,OSError) as e:
                item['validation_error']=str(e);print(f'Validation failed; calibration.yml retained: {e}',flush=True)
        except (cv.error,ValueError,OSError) as e:
            summary.append({'model':model,'error':str(e)});print(f'Model failed; continuing: {e}',flush=True)
        with open(out/'summary.json','w') as f:json.dump(summary,f,indent=2,allow_nan=False)
    with open(out/'summary.csv','w',newline='') as f:
        keys=list(dict.fromkeys(k for row in summary for k in row));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(summary)
    print(f'\nResults: {out}\nNo original images were changed or deleted.',flush=True)
    return 0 if any('stereo_rms_px' in x for x in summary) else 2

if __name__=='__main__':sys.exit(main())
