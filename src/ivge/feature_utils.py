#!/usr/bin/env python3
"""Keypoint feature flattening shared with the KG-NAR release: selected MediaPipe body and face landmarks, hands and
image-quality values into one feature vector per image (torso, local or image normalisation)."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Iterable
import numpy as np

BODY_IDS = (0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
FACE_IDS = (1, 4, 10, 13, 14, 17, 33, 61, 78, 93, 127, 133, 145, 152, 159, 199, 234, 263, 291, 308, 323, 356, 362, 374, 386, 454, 468, 473)

def json_dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

def flatten_features(body: np.ndarray, face: np.ndarray, hands: np.ndarray, quality: np.ndarray, *, normalization: str="torso", visibility_threshold: float=.3, groups: Iterable[str]=("body","face","hands","quality")) -> tuple[np.ndarray,list[str]]:
    selected=set(groups); body_work=body.astype(np.float32,copy=True); face_work=face.astype(np.float32,copy=True); hand_work=hands.astype(np.float32,copy=True); n=len(body_work)
    ls,rs=BODY_IDS.index(11),BODY_IDS.index(12)
    mid=(body_work[:,ls,:2]+body_work[:,rs,:2])/2
    scale=np.linalg.norm(body_work[:,ls,:2]-body_work[:,rs,:2],axis=1); scale[~np.isfinite(scale)|(scale<1e-4)]=np.nan
    body_work[...,:3][body_work[...,3]<visibility_threshold]=np.nan
    if normalization in {"torso","local"}:
        for values in (body_work[...,:3],face_work,hand_work):
            shape=(n,)+(1,)*(values[...,0].ndim-1); sx=mid[:,0].reshape(shape); sy=mid[:,1].reshape(shape); ss=scale.reshape(shape)
            values[...,0]=(values[...,0]-sx)/ss; values[...,1]=(values[...,1]-sy)/ss; values[...,2]=values[...,2]/ss
    elif normalization!="image": raise ValueError(normalization)
    if normalization=="local":
        le,re=FACE_IDS.index(33),FACE_IDS.index(263); eye=(face_work[:,le,:2]+face_work[:,re,:2])/2; es=np.linalg.norm(face_work[:,le,:2]-face_work[:,re,:2],axis=1); es[~np.isfinite(es)|(es<1e-4)]=np.nan
        face_work[...,0]=(face_work[...,0]-eye[:,None,0])/es[:,None]; face_work[...,1]=(face_work[...,1]-eye[:,None,1])/es[:,None]; face_work[...,2]/=es[:,None]
        for side in range(2):
            wrist=hand_work[:,side,0,:].copy(); ps=np.linalg.norm(hand_work[:,side,9,:2]-hand_work[:,side,0,:2],axis=1); ps[~np.isfinite(ps)|(ps<1e-4)]=np.nan
            hand_work[:,side,:,0]=(hand_work[:,side,:,0]-wrist[:,None,0])/ps[:,None]; hand_work[:,side,:,1]=(hand_work[:,side,:,1]-wrist[:,None,1])/ps[:,None]; hand_work[:,side,:,2]=(hand_work[:,side,:,2]-wrist[:,None,2])/ps[:,None]
    blocks=[]; names=[]
    if "body" in selected: blocks.append(body_work.reshape(n,-1)); names += [f"body_{p}_{a}" for p in BODY_IDS for a in ("x","y","z","visibility")]
    if "face" in selected: blocks.append(face_work.reshape(n,-1)); names += [f"face_{p}_{a}" for p in FACE_IDS for a in ("x","y","z")]
    if "hands" in selected: blocks.append(hand_work.reshape(n,-1)); names += [f"hand_{s}_{p}_{a}" for s in ("left","right") for p in range(21) for a in ("x","y","z")]
    if "quality" in selected: blocks.append(quality.astype(np.float32,copy=False)); names += ["pose_detected","face_detected","left_hand_detected","right_hand_detected","brightness","contrast","blur_log"]
    return np.concatenate(blocks,axis=1),names
