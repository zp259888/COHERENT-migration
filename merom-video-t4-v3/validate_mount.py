"""Compare Panda single-lens brackets by geometric visibility, with no scene.

Everything is in the panda_hand frame. Palm, fingers and flange use the
same conservative robot envelope as the tracker. The held checks use only
the instrument's aperture and TCP. Free-space probes sample a tool-relative
work volume, not a named asset or any measured object position. Runtime
never imports this script. This is not an optical or collision certificate.
"""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'OmniGibson'/'Benchmark'))
from t4_camera import WIDTH, HEIGHT, APERTURE, FOCAL, _mount_pose, _usd_quaternion
from t4_contract import FRANKA_AIM, FRANKA_MOUNTS, LEGACY_WRIST, LEGACY_AIM
from t4_hand import hand_volume, orientation


F = WIDTH * FOCAL / APERTURE
OPEN = [.04,.04]


def projection(eye, aim):
    mount = ('panda_hand', eye, aim, (1.,0.,0.))
    _,q = _mount_pose('franka_0',np.zeros(3),[1.,0.,0.,0.],mount)
    return orientation(_usd_quaternion(q))


def pixels(eye, camera, points):
    q = camera.inv().apply(points-eye)
    principal = (np.array([WIDTH,HEIGHT])-1.)*.5
    uv = principal + q[:,:2]*[F,-F]/np.maximum(-q[:,2,None],1.e-8)
    return uv, (q[:,2] < -.01) & (abs(uv-principal)<=principal).all(axis=1)


def shadows(eye, deltas, jaw, spacing, finite):
    # Test segments in small blocks. Clip the ray to the hand's bounding
    # volume. Sampling never extends a finite sightline beyond its endpoint.
    norm = np.maximum(np.linalg.norm(deltas,axis=1),1.e-8)
    unit = deltas/norm[:,None]
    dist = np.arange(.010, np.linalg.norm(eye)+.19, spacing)
    mask = []
    for start in range(0,len(deltas),512):
        u=unit[start:start+512]
        xyz = eye+u[:,None,:]*dist[None,:,None]
        hit = hand_volume(xyz.reshape(-1,3),jaw).reshape(len(u),-1)
        if finite:
            hit &= dist[None,:] < norm[start:start+512,None]
        mask.append(hit.any(axis=1))
    return np.concatenate(mask)


def shell_clearance(eye):
    # Conservative swept clearance to the last 88 mm lateral wrist
    # segment over all wrist rolls, with the 85 mm self-mask radius.
    # Other arm links still require the live encoder mask.
    radius = np.linalg.norm(eye[:2])
    return float(np.hypot(max(0.,radius-.088),eye[2]+.107)-.085)


def evaluate(eye,aim,dense=False):
    eye = np.asarray(eye,float)
    cam = projection(eye,aim)
    spacing = .002 if dense else .005
    jaw = np.array([[0.,0.,.1],[0.,.04,.1],[0.,-.04,.1]])
    uv,on_screen = pixels(eye,cam,jaw)
    span = float(abs(uv[1,0]-uv[2,0]))
    clearance = shell_clearance(eye)
    # Square around the instrument centre, recessed slightly from the tips.
    aperture = np.array(list(product([-.004,.0,.004],[-.009,0.,.009],[.100,.110])))
    if (not on_screen.all() or not np.all((uv[:,1] >= HEIGHT*.25)&(uv[:,1] <= HEIGHT*.75))
            or span<135 or clearance<.023 or
            any(shadows(eye,aperture-eye,[gap,gap],.001,True).any()
                for gap in (.020,.04))):
        return None
    step = 8 if dense else 20
    y,x = np.mgrid[step/2:HEIGHT:step,step/2:WIDTH:step]
    rays = cam.apply(np.column_stack(((x.ravel()-WIDTH/2)/F,
                                     (HEIGHT/2-y.ravel())/F,-np.ones(x.size))))
    center = (abs(x.ravel()/WIDTH-.5) < .35) & (abs(y.ravel()/HEIGHT-.5) < .35)
    test_openings = (.016,.022,.028,.034,.04) if dense else (.020,.040)
    cover = np.array([shadows(eye,rays,[gap,gap],spacing,False) for gap in test_openings])
    # Wrist-relative reach volumes across distinct working distances.
    # A finer, interleaved probe grid is used for validation.
    grid = np.linspace(-.2,.2,17 if dense else 9)
    depths = np.linspace(.15,.45,9 if dense else 4)
    points = np.array(list(product(grid,grid,depths)))
    _,inside = pixels(eye,cam,points)
    visible = inside & ~shadows(eye,points-eye,OPEN,spacing,True)
    full = float(cover.mean())
    central = float(cover[:,center].mean())
    cells = float(visible.mean())
    # Compare valid designs with the same predefined weights. Favor
    # free central rays, broad reach and preservation of finger resolution.
    score = .35*(1.-central) + .20*(1.-full) + .35*cells + .1*min(1.,span/180.)
    return dict(eye_m=eye.tolist(),aim_m=list(aim),score=round(score,6),
                hand_coverage=round(full,6),central_coverage=round(central,6),
                visible_work_volume=round(cells,6),tcp_xy_px=uv[0].round(3).tolist(),
                jaw_span_px=round(span,2),roll_clearance_mm=round(clearance*1000,2),
                depth_layers=len(depths),probes=len(points),openings=len(test_openings),
                rays_per_opening=x.size)


def search():
    # Stay on the dorsal bracket's existing -X side. Local +Z runs from
    # hand to fingertips; a negative lens Z moves back above the gripper.
    candidates = list(product((-.14,-.15,-.16,-.17,-.18,-.19), (0.,-.025,.025,-.05,.05),
                              (-.01,-.02,-.03,-.04),(.15,.17,.19,.21)))
    results = [evaluate([x,y,z],[0.,0.,aim]) for x,y,z,aim in candidates]
    valid = [trial for trial in results if trial is not None]
    if not valid:
        raise ValueError('No mount meets aperture and resolution bounds')
    # Prefer centred brackets for ties, without reference to a world direction.
    best = max(valid,key=lambda a:(a['score'],-abs(a['eye_m'][1])))
    return len(candidates),len(valid),best


def shallow_views(eye,aim):
    """Independent side-visibility holdout, outside the design objective.

    Points flank the tool across all azimuths. The union is a geometric
    best-case bound across views, not an issued path or an IK prediction.
    """
    eye=np.array(eye)
    cam=projection(eye,aim)
    points=np.array([[r*np.cos(a),r*np.sin(a),z] for r in (.10,.15,.20,.25,.30)
                     for a in np.arange(24)*np.pi/12. for z in (.075,.1,.125,.15)])
    def covered(delta):
        sample=points-delta
        _,inside=pixels(eye,cam,sample)
        return inside & ~shadows(eye,sample-eye,OPEN,.002,True)
    visible=covered(np.zeros(3))
    result=dict(probes=len(points),initial=round(float(visible.mean()),6))
    visible |= covered([0.,0.,-.10])
    result['with_retreat']=round(float(visible.mean()),6)
    for a in np.arange(8)*np.pi/4.:
        visible |= covered([.10*np.cos(a),.10*np.sin(a),-.11])
    result['union_over_ten_poses']=round(float(visible.mean()),6)
    return result


def verify():
    tested,valid,best = search()
    current = evaluate(FRANKA_MOUNTS['wrist'],FRANKA_AIM,True)
    old = evaluate(LEGACY_WRIST,LEGACY_AIM,True)
    if (not current or not old or best['eye_m']!=current['eye_m'] or
            best['aim_m']!=current['aim_m'] or current['score']<=old['score']
            or current['hand_coverage']>=old['hand_coverage']
            or current['central_coverage']>=old['central_coverage']
            or current['visible_work_volume']<=old['visible_work_volume']):
        raise ValueError('Mount regression')
    current['shallow_holdout']=shallow_views(FRANKA_MOUNTS['wrist'],FRANKA_AIM)
    old['shallow_holdout']=shallow_views(LEGACY_WRIST,LEGACY_AIM)
    return dict(verified=True,method='local_analytic_hand_envelope_only',
                candidates=tested,eligible=valid,previous=old,current=current)


if __name__=='__main__':
    print(json.dumps(verify(),indent=2,allow_nan=False))
