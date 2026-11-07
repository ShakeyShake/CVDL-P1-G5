"""Packaged orientation checker with unchanged acceptance policy."""
import io

import json

from pathlib import Path

import numpy as np

from PIL import Image

from .preprocessing_workflow import photograph_to_rgb, orient_pair, sha256, Settings, fit_and_pad

ANGLES=(0,90,180,270)

FEATURE_VERSION='spatial_rgb_gray_signed_gradient_v1'

def descriptor(image):
    rgb=photograph_to_rgb(image)
    rgb.thumbnail((48,48),Image.Resampling.LANCZOS)
    canvas=Image.new('RGB',(48,48),(0,0,0))
    canvas.paste(rgb,((48-rgb.width)//2,(48-rgb.height)//2))
    pixels=np.asarray(canvas,dtype=np.float32)/255
    gray=pixels@np.array([.299,.587,.114],dtype=np.float32)
    gy,gx=np.gradient(gray)
    magnitude=np.hypot(gx,gy)
    bins=(np.floor((np.arctan2(gy,gx)+np.pi)*8/(2*np.pi)).astype(int)%8)
    yy,xx=np.indices(gray.shape);hist=np.zeros((6,6,8),np.float32)
    np.add.at(hist,(yy//8,xx//8,bins),magnitude)
    small=np.asarray(canvas.resize((24,24),Image.Resampling.BILINEAR),np.float32)/255
    small_gray=small@np.array([.299,.587,.114],np.float32)
    parts=[]
    for data,weight in [(small,.35),(small_gray,.25),(hist,.40)]:
        data=data.reshape(-1).copy()
        if data.size!=hist.size:data-=data.mean()
        data/=max(float(np.linalg.norm(data)),1e-8)
        parts.append(data*np.sqrt(weight))
    result=np.concatenate(parts).astype(np.float32)
    return result/max(float(np.linalg.norm(result)),1e-8)

def quarter_features(image):
    return np.stack([descriptor(image.rotate(-a,expand=True)) for a in ANGLES])

def rank_scores(similarities,k=3):
    """Mean of the three closest reference similarities for each candidate turn."""
    k=min(k,similarities.shape[-1])
    top=np.partition(similarities,-k,axis=-1)[...,-k:]
    return top.mean(axis=-1)

class AutomaticOrientation:
    def __init__(self, folder):
        self.folder=Path(folder)
        self.config=json.loads((self.folder/'model.json').read_text(encoding='utf-8'))
        version=self.config['feature_version']
        if version==FEATURE_VERSION:
            self.extract=quarter_features
        elif version=='resnet18_spatial_fullframe128_v1':
            from .orientation_deep_features import DeepFeatures
            weights=(self.folder/self.config['backbone_file']).resolve()
            if sha256(weights)!=self.config['backbone_sha256']:raise ValueError('Orientation backbone changed')
            self.extract=DeepFeatures(weights)
        else:raise ValueError('Orientation feature version mismatch')
        path=self.folder/'references.npz'
        if sha256(path)!=self.config['references_sha256']:raise ValueError('Orientation references changed')
        with np.load(path,allow_pickle=False) as data:self.references=data['features']
        if self.config.get('reference_manifest_file'):
            manifest=self.folder/self.config['reference_manifest_file']
            if sha256(manifest)!=self.config['reference_manifest_sha256']:raise ValueError('Reference provenance changed')
            if len(json.loads(manifest.read_text(encoding='utf-8')))!=len(self.references):
                raise ValueError('Reference vector/provenance count mismatch')

    def predict_image(self, image,exclude_indices=None):
        """Image pixels must already have EXIF applied exactly once."""
        features=self.extract(image)
        similarities=features@self.references.T
        if exclude_indices is not None:
            excluded=np.asarray(exclude_indices,dtype=int)
            if excluded.size and (excluded.min()<0 or excluded.max()>=len(self.references)):
                raise ValueError('Invalid reference exclusion index')
            if len(self.references)-len(np.unique(excluded))<3:
                raise ValueError('Insufficient independent references after exclusions')
            similarities[:,excluded]=-np.inf
        scores=rank_scores(similarities)
        order=np.argsort(scores)[::-1]
        best=int(order[0]);margin=float(scores[best]-scores[order[1]])
        accepted=(self.config.get('automatic_enabled',False)
                  and float(scores[best])>=self.config['minimum_similarity']
                  and margin>=self.config['minimum_margin'])
        return {'suggested_clockwise':ANGLES[best],
                'automatic_clockwise':ANGLES[best] if accepted else None,
                'requires_confirmation':not accepted,
                'similarity':float(scores[best]),'margin':margin,
                'scores':{str(a):float(s) for a,s in zip(ANGLES,scores)},
                'score_is_probability':False,'method':'reviewed_reference_similarity',
                'feature_version':self.config['feature_version'],
                'automatic_enabled':self.config.get('automatic_enabled',False),
                'reason':'Diagnostic reliability gate not passed; confirm the suggestion.' if not self.config.get('automatic_enabled',False) else 'Similarity and margin gates applied.'}

    def exclusion_indices(self,root,row,digest):
        """Exclude known query provenance without reading query rotation decisions."""
        if not hasattr(self,'_reference_metadata'):
            reference_file=self.folder/self.config['reference_manifest_file']
            if sha256(reference_file)!=self.config['reference_manifest_sha256']:
                raise ValueError('Model reference provenance changed')
            self._reference_metadata=json.loads(reference_file.read_text(encoding='utf-8'))
            if len(self._reference_metadata)!=len(self.references):
                raise ValueError('Reference provenance and vector order do not match')
        query={**(row or {}),'source_sha256':digest}
        query_keys=source_keys(query)
        return [i for i,reference in enumerate(self._reference_metadata)
                if (row and row.get('source_dataset') and
                    reference['source_dataset']==row['source_dataset'])
                or query_keys & source_keys(reference)]

    def predict_bytes(self, content):
        with Image.open(io.BytesIO(bytes(content))) as source:
            source.load();raw=int(source.getexif().get(274,1))
            if raw not in range(1,9):
                return {'automatic_clockwise':None,'suggested_clockwise':None,
                        'requires_confirmation':True,'reason':f'Unsupported EXIF={raw}; explicit interpretation required.'}
            image,_=orient_pair(source.copy(),None,raw,0)
        result=self.predict_image(image)
        result['exif_orientation']=raw
        result['turn_is_after_exif']=True
        return result

def source_keys(record):
    """Use supplied provenance only; missing person IDs are not invented."""
    keys={('sha',record['source_sha256'])}
    if record.get('dup_group'):keys.add(('dup',record['dup_group']))
    if record.get('person_id'):keys.add(('person',record['batch_id'],record['person_id']))
    return keys
