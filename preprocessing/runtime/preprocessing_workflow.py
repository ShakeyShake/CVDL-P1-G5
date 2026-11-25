"""Automatic preprocessing and explicitly named historical reviewed-data replay."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib, json, random
import pandas as pd
import numpy as np
from PIL import Image, ImageOps, ImageEnhance

EXIF_TRANSPOSE = {2:Image.Transpose.FLIP_LEFT_RIGHT,3:Image.Transpose.ROTATE_180,
                  4:Image.Transpose.FLIP_TOP_BOTTOM,5:Image.Transpose.TRANSPOSE,
                  6:Image.Transpose.ROTATE_270,7:Image.Transpose.TRANSVERSE,8:Image.Transpose.ROTATE_90}
QUARTER_TURN = {90:Image.Transpose.ROTATE_270,180:Image.Transpose.ROTATE_180,270:Image.Transpose.ROTATE_90}

@dataclass(frozen=True)
class Settings:
    target_size: tuple = (512,512)
    rotation_range: tuple = (-10.0,10.0)
    brightness_range: tuple = (0.9,1.1)
    contrast_range: tuple = (0.9,1.1)
    padding_rgb: tuple = (0,0,0)
    mask_padding_value: int = 0
    def __post_init__(self):
        if len(self.target_size)!=2 or any(type(x) is not int or x<=0 for x in self.target_size):
            raise ValueError("target_size requires two positive integer dimensions")
        for key in ("rotation_range","brightness_range","contrast_range"):
            bounds=getattr(self,key)
            if len(bounds)!=2 or not all(np.isfinite(x) for x in bounds) or bounds[0]>bounds[1]:
                raise ValueError("Invalid "+key)
        if self.rotation_range[0]<-10 or self.rotation_range[1]>10:
            raise ValueError("Conservative rotation range must remain within +/-10 degrees")
        for bounds in (self.brightness_range,self.contrast_range):
            if bounds[0]<0.9 or bounds[1]>1.1:raise ValueError("Factors must remain within 0.9?1.1")
        if self.mask_padding_value not in (0,128,255):raise ValueError("Invalid mask fill")

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def find_root(start=None):
    start=Path(start or Path.cwd()).resolve()
    root=next((p for p in (start,*start.parents) if (p/"metadata/combined_labels.csv").is_file()),None)
    if root is None:raise FileNotFoundError("Cannot locate metadata/combined_labels.csv")
    return root

def resolve_original(root,value):
    if not value:raise ValueError("Original source path is required")
    path=(Path(root)/str(value)).resolve()
    if not path.is_relative_to(Path(root).resolve()):raise ValueError("Source outside project")
    if not path.is_file():raise FileNotFoundError(path)
    return path

def load_metadata(root):
    metadata=pd.read_csv(Path(root)/"metadata/combined_labels.csv",dtype=str,keep_default_na=False)
    if not {"image_id","relative_path","status","view"}.issubset(metadata.columns) or metadata.image_id.duplicated().any():
        raise ValueError("Invalid canonical metadata schema/IDs")
    return metadata

def load_saved_rotations(root,metadata):
    rotations={};sources={}
    path=Path(root)/"outputs/face_masking_pilot/oriented/run_001/manifest.csv"
    indexed=metadata.set_index("image_id")
    if path.exists():
        for r in pd.read_csv(path,dtype=str,keep_default_na=False).to_dict("records"):
            image_id=r["image_id"];angle=int(r["rotation_clockwise_degrees"])
            if image_id not in indexed.index or resolve_original(root,r["original_path"])!=resolve_original(root,indexed.loc[image_id,"relative_path"]):
                raise ValueError("Saved rotation source mismatch: "+image_id)
            if image_id in rotations:raise ValueError("Duplicate saved rotation ID")
            rotations[image_id]=angle;sources[image_id]=str(path.relative_to(root))
    # Exact legacy decisions were retained as active data. Archived cells were not executed.
    path=Path(root)/"metadata/saved_clockwise_rotations.json"
    saved=json.loads(path.read_text(encoding="utf-8"))
    for image_id,angle in saved["clockwise_rotations"].items():
        if image_id not in indexed.index:raise ValueError("Unknown saved rotation image")
        if image_id in rotations and rotations[image_id]!=angle:raise ValueError("Conflicting saved rotation: "+image_id)
        rotations[image_id]=angle;sources.setdefault(image_id,"metadata/saved_clockwise_rotations.json")
    if any(type(x) is not int or x not in (0,90,180,270) for x in rotations.values()):
        raise ValueError("Manual rotations must be exact integer quarter turns")
    return rotations,sources


def load_reviewed_orientations(root,metadata,legacy_rotations,activation=None):
    """Load explicitly activated, complete review decisions; preserve the legacy registry."""
    root=Path(root).resolve()
    activation_path=root/'metadata/orientation_review_activation.json'
    if activation is None:
        if not activation_path.exists():return {},None
        activation=json.loads(activation_path.read_text(encoding='utf-8'))
    if activation.get('schema')!='orientation_review_activation_v1':raise ValueError('Invalid orientation activation schema')
    path=resolve_original(root,activation['review_path'])
    if sha256(path)!=activation['review_sha256']:raise ValueError('Orientation review changed; verify and reactivate before use')
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema')!='orientation_review_v1':raise ValueError('Invalid orientation review schema')
    if data['metadata_sha256']!=sha256(root/'metadata/combined_labels.csv'):
        raise ValueError('Orientation review metadata changed')
    for relative,digest in data['correction_source_hashes'].items():
        if sha256(resolve_original(root,relative))!=digest:raise ValueError('Legacy correction source changed')
    expected={r['image_id']:r for r in metadata.to_dict('records')
              if r['status']=='ACCEPT' and 'mask' not in Path(r['relative_path']).stem.lower()
              and 'type=mask' not in r.get('original_label','')}
    records=data['records']
    if set(records)!=set(expected) or len(records)!=activation['eligible_count']:
        raise ValueError('Orientation review does not cover exactly the eligible photographs')
    for image_id,r in records.items():
        row=expected[image_id];angle=r['decision_clockwise_rotation']
        if r['image_id']!=image_id or r['relative_path']!=row['relative_path'] or r['view']!=row['view']:
            raise ValueError('Review source/view conflict: '+image_id)
        if (r['review_state']!='REVIEWED' or r['inspection_error'] or
                type(angle) is not int or angle not in (0,90,180,270) or
                r['reviewer_kind'] not in ('HUMAN','AI') or not r['reviewer'].strip() or
                not r['source_sha256']):
            raise ValueError('Unresolved or invalid orientation decision: '+image_id)
        if (r['legacy_clockwise_rotation']!=legacy_rotations.get(image_id) or
                r['pipeline_clockwise_rotation']!=legacy_rotations.get(image_id,0)):
            raise ValueError('Legacy/review provenance conflict: '+image_id)
        raw=r['exif_orientation'];override=r.get('exif_orientation_override')
        if override is not None:
            if raw in range(1,9) or type(override) is not int or override!=1 or not r['review_notes'].strip():
                raise ValueError('Invalid explicit EXIF resolution: '+image_id)
        elif raw not in range(1,9):raise ValueError('Unsupported EXIF is unresolved: '+image_id)
    return records,{'review_path':path.relative_to(root).as_posix(),
                    'review_sha256':activation['review_sha256'],
                    'activation_sha256':sha256(activation_path) if activation_path.exists() else None}

def verify_mask_pair(root,photo_path,mask_path):
    photo_path=resolve_original(root,photo_path);mask_path=resolve_original(root,mask_path)
    if photo_path.parent!=mask_path.parent or mask_path.name!="mask_"+photo_path.name:
        raise ValueError("Exact sibling image/mask filename mismatch")
    with Image.open(photo_path) as photo,Image.open(mask_path) as mask:
        photo.load();mask.load()
        if photo.size!=mask.size:raise ValueError("Image/mask dimensions mismatch")
        if mask.getexif().get(274,1)!=1:raise ValueError("Mask has independent EXIF; alignment unresolved")
        a=np.array(mask)
        if a.ndim==3:
            if a.shape[2]!=3 or not np.array_equal(a[:,:,0],a[:,:,1]) or not np.array_equal(a[:,:,0],a[:,:,2]):
                raise ValueError("Expected equal RGB mask channels")
            a=a[:,:,0]
        if a.ndim!=2 or not set(np.unique(a)).issubset({0,128,255}):raise ValueError("Unverified category values")
        return {"photo_path":photo_path.relative_to(root).as_posix(),"mask_path":mask_path.relative_to(root).as_posix(),
                "size":photo.size,"original_mode":mask.mode,"values":np.unique(a).tolist(),
                "photo_sha256":sha256(photo_path),"mask_sha256":sha256(mask_path),
                "category_meanings":"not verified"}

def load_verified_pairs(root,metadata):
    pairs={}
    for row in metadata.to_dict("records"):
        relative=row["relative_path"];mask=Path(relative)
        if not mask.name.startswith(("mask_front_","mask_top_")) or not relative.startswith("M1_D01/"):continue
        photo=mask.with_name(mask.name[5:])
        # Recorded pairings and structural checks were used without inferring class meanings.
        if "paired with "+photo.name not in row.get("notes",""):continue
        record=verify_mask_pair(root,photo.as_posix(),relative)
        if record["photo_path"] in pairs:raise ValueError("Ambiguous verified mask pairing")
        pairs[record["photo_path"]]=record
    return pairs

def load_original_photograph(root,row):
    """Read canonical original pixels; orientation is applied only by orient_pair."""
    path=resolve_original(root,row["relative_path"])
    with Image.open(path) as source:
        source.load();image=source.copy();orientation=int(source.getexif().get(274,1))
    return image,orientation,path

def photograph_to_rgb(image,background_rgb=(0,0,0)):
    """Make opaque 8-bit RGB; composite transparency, never transform mask classes."""
    if (len(background_rgb)!=3 or any(type(v) is not int or not 0<=v<=255 for v in background_rgb)):
        raise ValueError('RGB background requires three integer values from 0 to 255')
    if image.mode not in {'RGB','RGBA','L','LA','P','CMYK','1'}:
        raise ValueError('Unsupported photograph mode; explicit scaling/conversion needed: '+image.mode)
    if image.mode in {'RGBA','LA'} or 'transparency' in image.info:
        rgba=image.convert('RGBA')
        background=Image.new('RGBA',image.size,tuple(background_rgb)+(255,))
        return Image.alpha_composite(background,rgba).convert('RGB')
    return image.convert('RGB')


def orient_pair(image,mask,exif_orientation,clockwise_rotation,background_rgb=(0,0,0)):
    """EXIF once then saved exact quarter turn once, shared by image and mask."""
    if type(exif_orientation) is not int or exif_orientation not in range(1,9):
        raise ValueError('Unsupported EXIF orientation requires an explicit reviewed override')
    if exif_orientation in EXIF_TRANSPOSE:
        image=image.transpose(EXIF_TRANSPOSE[exif_orientation])
        if mask is not None:mask=mask.transpose(EXIF_TRANSPOSE[exif_orientation])
    if type(clockwise_rotation) is not int or clockwise_rotation not in (0,90,180,270):raise ValueError("Invalid manual rotation")
    if clockwise_rotation:
        image=image.transpose(QUARTER_TURN[clockwise_rotation])
        if mask is not None:mask=mask.transpose(QUARTER_TURN[clockwise_rotation])
    image=photograph_to_rgb(image,background_rgb);image.info.pop("exif",None)
    if mask is not None and image.size!=mask.size:raise ValueError("Oriented pair size mismatch")
    return image,mask

def fit_and_pad(image,mask,valid,settings):
    target=settings.target_size
    scale=min(target[0]/image.width,target[1]/image.height)
    size=tuple(max(1,round(x*scale)) for x in image.size)
    offset=tuple((a-b)//2 for a,b in zip(target,size))
    photo=Image.new("RGB",target,settings.padding_rgb)
    photo.paste(image.resize(size,Image.Resampling.LANCZOS),offset)
    region=Image.new("L",target,0);region.paste(valid.resize(size,Image.Resampling.NEAREST),offset)
    categorical=None
    if mask is not None:
        categorical=Image.new("L",target,settings.mask_padding_value)
        categorical.paste(mask.resize(size,Image.Resampling.NEAREST),offset)
    return photo,categorical,region,{"resized_size":size,"padding_offset":offset,"nominal_scale":scale}

class ReviewedDatasetWorkflow:
    """Historical dataset replay using explicitly activated reviewed decisions.

    This route is not automatic orientation and is not an unseen-image interface.
    """
    orientation_policy = 'reviewed_dataset'
    def __init__(self,root,settings=None):
        self.root=Path(root).resolve();self.settings=settings or Settings()
        self.metadata=load_metadata(self.root);self.index=self.metadata.set_index("image_id",drop=False)
        self.rotations,self.rotation_sources=load_saved_rotations(self.root,self.metadata)
        self.legacy_rotations=dict(self.rotations)
        self.reviewed_orientations,self.orientation_review=load_reviewed_orientations(
            self.root,self.metadata,self.legacy_rotations)
        if self.orientation_review is None:
            raise ValueError('Activate a complete orientation review before using ReviewedDatasetWorkflow')
        for image_id,r in self.reviewed_orientations.items():
            self.rotations[image_id]=r['decision_clockwise_rotation']
            self.rotation_sources[image_id]=self.orientation_review['review_path']
        self.pairs=load_verified_pairs(self.root,self.metadata)
    def canonical_record(self,record):
        image_id=record if isinstance(record,str) else str(record["image_id"])
        if image_id not in self.index.index:raise ValueError("Unknown image_id: "+image_id)
        row=self.index.loc[image_id].to_dict()
        if row["status"]!="ACCEPT" or "mask" in Path(row["relative_path"]).stem.lower() or "type=mask" in row.get("original_label",""):
            raise ValueError("Expected an ACCEPT photograph")
        if not isinstance(record,str):
            if "relative_path" in record and resolve_original(self.root,record["relative_path"])!=resolve_original(self.root,row["relative_path"]):
                raise ValueError("Input path differs from canonical ORIGINAL; rotated exports are not accepted")
            if record.get("mask_path") and (row["relative_path"] not in self.pairs or record["mask_path"]!=self.pairs[row["relative_path"]]["mask_path"]):
                raise ValueError("Mask path is not a verified pairing")
        return row
    def _orientation_decision(self,row,image,orientation,path):
        image_id=row['image_id']
        reviewed=self.reviewed_orientations.get(image_id)
        effective_orientation=orientation
        if reviewed:
            if (sha256(self.root/self.orientation_review['review_path'])!=self.orientation_review['review_sha256'] or
                    sha256(self.root/'metadata/orientation_review_activation.json')!=self.orientation_review['activation_sha256']):
                raise ValueError('Orientation review/activation changed; reload Workflow after verification')
            if sha256(path)!=reviewed['source_sha256'] or orientation!=reviewed['exif_orientation']:
                raise ValueError('Reviewed original content/EXIF changed: '+image_id)
            effective_orientation=reviewed.get('exif_orientation_override',orientation)
        turn=self.rotations[image_id]
        return effective_orientation,turn,reviewed,{
            'orientation_policy':self.orientation_policy,
            'orientation_method':'saved_reviewed_dataset_decision',
            'orientation_status':'REVIEWED_DATASET_ONLY',
            'canonical_review_lookup':True,
            'automatic_clockwise_rotation':None,
            'applied_clockwise_rotation':turn,
            'ready_for_model':False,
            'readiness_scope':'Historical reviewed replay. Not validated automatic preprocessing.'}
    def _process(self,record,split,augment=False,seed=None,epoch=0):
        row=self.canonical_record(record);image_id=row["image_id"]
        image,orientation,path=load_original_photograph(self.root,row)
        effective_orientation,turn,reviewed,orientation_trace=self._orientation_decision(
            row,image,orientation,path)
        raw_size=image.size;source_mode=image.mode
        had_transparency=image.mode in {'RGBA','LA'} or 'transparency' in image.info
        mask=None;pair=self.pairs.get(row["relative_path"])
        if pair:
            verified=verify_mask_pair(self.root,pair["photo_path"],pair["mask_path"])
            if verified["mask_sha256"]!=pair["mask_sha256"] or verified["photo_sha256"]!=pair["photo_sha256"]:raise ValueError("Verified pair changed")
            with Image.open(self.root/pair["mask_path"]) as source:
                a=np.array(source)
            mask=Image.fromarray((a[:,:,0] if a.ndim==3 else a).astype(np.uint8))
        image,mask=orient_pair(image,mask,effective_orientation,turn,self.settings.padding_rgb)
        oriented_size=image.size;valid=Image.new("L",image.size,255)
        params={"clockwise_degrees":0.0,"brightness":1.0,"contrast":1.0}
        if augment:
            if seed is None or type(seed) is not int or type(epoch) is not int or epoch<0:raise ValueError("Augmentation requires integer seed and nonnegative integer epoch")
            token=json.dumps([seed,epoch,image_id],separators=(",",":"))
            rng=random.Random(int.from_bytes(hashlib.sha256(token.encode()).digest()[:8],"big"))
            params={"clockwise_degrees":rng.uniform(*self.settings.rotation_range),
                    "brightness":rng.uniform(*self.settings.brightness_range),"contrast":rng.uniform(*self.settings.contrast_range)}
            angle=-params["clockwise_degrees"]
            image=image.rotate(angle,Image.Resampling.BICUBIC,expand=True,fillcolor=self.settings.padding_rgb)
            valid=valid.rotate(angle,Image.Resampling.NEAREST,expand=True,fillcolor=0)
            if mask is not None:mask=mask.rotate(angle,Image.Resampling.NEAREST,expand=True,fillcolor=self.settings.mask_padding_value)
            image=ImageEnhance.Contrast(ImageEnhance.Brightness(image).enhance(params["brightness"])).enhance(params["contrast"])
        expanded_size=image.size
        photo,categorical,region,geometry=fit_and_pad(image,mask,valid,self.settings)
        return {"image":photo,"mask":categorical,"valid_region":region,
                "orientation_status":orientation_trace['orientation_status'],
                "ready_for_model":orientation_trace['ready_for_model'],
                "trace":{**row,"source_path":row["relative_path"],"source_sha256":sha256(path),"split":split,
                         "paired_mask_path":pair["mask_path"] if pair else None,"mask_source_sha256":pair["mask_sha256"] if pair else None,
                         "mask_representation":"L scalar values copied from verified equal-channel RGB" if pair else None,
                         "exif_orientation":orientation,
                         "manual_clockwise_rotation":turn if reviewed else None,
                         "source_mode":source_mode,"output_mode":"RGB",
                         "rgb_conversion":"alpha composite onto padding_rgb" if had_transparency else "Pillow RGB conversion",
                         "rgb_background":self.settings.padding_rgb if had_transparency else None,
                         "effective_exif_orientation":effective_orientation,
                         "exif_orientation_override":reviewed.get('exif_orientation_override') if reviewed else None,
                         "legacy_manual_clockwise_rotation":self.legacy_rotations.get(image_id),
                         "orientation_review_sha256":self.orientation_review['review_sha256'] if reviewed else None,
                         "orientation_reviewer_kind":reviewed['reviewer_kind'] if reviewed else None,
                         "rotation_source":self.rotation_sources.get(image_id),
                         "orientation_order":"canonical original -> EXIF exactly once -> selected orientation policy -> optional augmentation -> fit/pad",
                         "raw_size":raw_size,"oriented_size":oriented_size,"expanded_size":expanded_size,
                         "augmentation":params,"augmented":augment,"seed":seed if augment else None,"epoch":epoch if augment else None,
                         "geometry":geometry,"settings":asdict(self.settings),"valid_region_values":{"0":"outside transformed source/padding","255":"valid source"},
                         "category_meanings":"not verified",
                         "external_manifest_fields":record.get("external_manifest_fields") if not isinstance(record,str) else None,
                         "external_person_id":record.get("person_id", "") if not isinstance(record,str) else "",
                         "external_dup_group":record.get("dup_group", "") if not isinstance(record,str) else "",
                         **orientation_trace}}
    def fixed(self,record,*,split="PREDICT",augment=False):
        """Fixed validation/test/prediction entry point. Never applies random transforms."""
        if augment:raise ValueError("Random augmentation is forbidden through the fixed entry point")
        split=str(split).upper()
        if split not in {"VAL","VALIDATION","TEST","PREDICT","PREDICTION"}:raise ValueError("Fixed entry point expects validation/test/prediction")
        if not isinstance(record,str) and record.get("split") and str(record["split"]).upper()!=split:raise ValueError("Record split conflicts with requested split")
        return self._process(record,split)
    def training(self,record,*,split,augment=False,seed=None,epoch=0):
        """Explicit TRAIN-only entry point; deterministic augmentation is opt-in."""
        if str(split).upper()!="TRAIN":raise ValueError("Training preprocessing requires split=TRAIN")
        if not isinstance(record,str) and record.get("split") and str(record["split"]).upper()!="TRAIN":raise ValueError("Non-TRAIN record rejected")
        return self._process(record,"TRAIN",augment,seed,epoch)


class Workflow(ReviewedDatasetWorkflow):
    """Automatic preprocessing without per-image reviewed rotation lookup.

    The selected default retained EXIF-only output when orientation was unresolved.
    The model acceptance flag was not overridden and no reviewed turn was substituted.
    """
    orientation_policy = 'automatic'

    def __init__(self,root,settings=None,*,on_uncertain='exif_only',orientation_detector=None,
                 orientation_model_dir=None,dataset=None,load_catalog=True):
        self.root=Path(root).resolve()
        self.resource_root=self.root
        self.dataset=dataset
        self.settings=settings or Settings()
        if dataset is not None:
            self.root=dataset.root
            self.metadata=pd.DataFrame(dataset.records)
        elif load_catalog:
            self.metadata=load_metadata(self.root)
        else:
            self.metadata=pd.DataFrame(columns=['image_id','relative_path','status','view'])
        self.index=self.metadata.set_index('image_id',drop=False)
        self.pairs=load_verified_pairs(self.root,self.metadata) if dataset is None and load_catalog else {}
        self.orientation_review=None
        self.reviewed_orientations={}
        self.legacy_rotations={}
        self.rotations={}
        self.rotation_sources={}
        self.on_uncertain=on_uncertain
        self.orientation_model_dir=Path(orientation_model_dir or
            self.resource_root/'models/automatic_orientation/reference_deep_calibrated_v1')
        self._detector=orientation_detector
        self._detector_injected=orientation_detector is not None

    @classmethod
    def for_prediction(cls,resource_root,settings=None,**kwargs):
        """Process files or bytes without loading any dataset catalogue."""
        return cls(resource_root,settings,load_catalog=False,**kwargs)

    @classmethod
    def from_manifest(cls,resource_root,dataset_root,manifest_path,*,dataset_version,
                      columns,status_values,settings=None,**kwargs):
        from .dataset_io import DatasetManifest
        dataset=DatasetManifest(dataset_root,manifest_path,dataset_version=dataset_version,
                                columns=columns,status_values=status_values)
        return cls(resource_root,settings,dataset=dataset,**kwargs)

    @classmethod
    def from_config(cls,path):
        from .dataset_io import load_config
        config=load_config(path)
        settings=Settings(**{key:tuple(value) if isinstance(value,list) else value
                             for key,value in config.get('settings',{}).items()})
        return cls.from_manifest(config.get('resource_root',Path(__file__).resolve().parents[1]),
            config['dataset_root'],config['manifest_path'],dataset_version=config['dataset_version'],
            columns=config['columns'],status_values=config['status_values'],settings=settings,
            on_uncertain=config.get('orientation_fallback','exif_only'),
            orientation_model_dir=config.get('orientation_model_dir'))

    def canonical_record(self,record):
        if self.dataset is None:
            return super().canonical_record(record)
        image_id=record if isinstance(record,str) else str(record['image_id'])
        row=self.dataset.record(image_id)
        if row['status']!='ACCEPT':
            raise ValueError('Expected an explicitly accepted manifest photograph')
        self.dataset.resolve(row['relative_path'])
        if not isinstance(record,str):
            for key in ('relative_path','accepted_stage','view','person_id','dup_group'):
                if key in record and str(record[key])!=row.get(key,''):
                    raise ValueError('Record conflicts with selected manifest: '+key)
            if record.get('mask_path'):
                raise ValueError('External masks are not supported in Section 5.1')
        return row

    def _process(self,record,split,augment=False,seed=None,epoch=0):
        if self.dataset is not None:
            row=self.canonical_record(record)
            if row.get('split') and row['split']!=split:
                raise ValueError('Selected manifest split conflicts with requested operation')
            if split not in {'PREDICT','PREDICTION'} and not row['accepted_stage']:
                raise ValueError('A supplied stage is required for labelled TRAIN/validation/test processing')
        return super()._process(record,split,augment,seed,epoch)

    def _get_detector(self):
        if self._detector is None:
            from .automatic_orientation import AutomaticOrientation
            self._detector=AutomaticOrientation(self.orientation_model_dir)
        return self._detector

    def _orientation_decision(self,row,image,orientation,path):
        from .automatic_preprocessing import resolve_direction
        if self.on_uncertain not in {'stop','exif_only'}:
            raise ValueError('An explicit uncertainty policy is required before automatic processing')
        detector=None
        excluded=[]
        error=None
        try:
            detector=self._get_detector()
            excluded=detector.exclusion_indices(self.resource_root,row,sha256(path))
        except Exception as failure:
            error=failure
        turn,trace=resolve_direction(image,orientation,detector,excluded,self.on_uncertain,
                                     detector_error=error)
        return orientation,turn,None,trace

    def fixed_bytes(self,content):
        from .automatic_preprocessing import preprocess_bytes
        if self.on_uncertain not in {'stop','exif_only'}:
            raise ValueError('An explicit uncertainty policy is required before automatic processing')
        digest=hashlib.sha256(bytes(content)).hexdigest()
        detector=None
        excluded=[]
        error=None
        try:
            detector=self._get_detector()
            excluded=detector.exclusion_indices(self.resource_root,None,digest)
        except Exception as failure:
            error=failure
        return preprocess_bytes(content,detector,self.settings,excluded=excluded,
                                on_uncertain=self.on_uncertain,detector_error=error)

    def fixed_file(self,path):
        path=Path(path).resolve()
        result=self.fixed_bytes(path.read_bytes())
        result['trace']['source_path']=str(path)
        return result


def adapt_split_manifest(frame,workflow,columns,split_values):
    """Validate an externally supplied split table; never create/assign splits.

    columns maps canonical image_id, source_path, split to actual columns.
    Optional mask_path/person_id/dup_group preserve/check supplied identifiers.
    split_values explicitly maps source labels to TRAIN/VALIDATION/TEST/PREDICT.
    Canonical image metadata and all supplied fields are retained separately.
    """
    if not {"image_id","source_path","split"}.issubset(columns):raise ValueError("Configure image_id, source_path and split columns")
    if any(c not in frame.columns for c in columns.values()):raise ValueError("Configured manifest column is missing")
    if frame[columns["image_id"]].duplicated().any():raise ValueError("Repeated image ID in split table")
    adapted=[];groups={}
    for supplied in frame.fillna("").to_dict("records"):
        raw=supplied[columns["split"]]
        if raw not in split_values:raise ValueError("Unmapped external split value: "+str(raw))
        split=str(split_values[raw]).upper()
        if split not in {"TRAIN","VALIDATION","TEST","PREDICT"}:raise ValueError("Invalid canonical split")
        candidate={"image_id":str(supplied[columns["image_id"]]),"relative_path":str(supplied[columns["source_path"]])}
        if "mask_path" in columns:candidate["mask_path"]=str(supplied[columns["mask_path"]])
        row=workflow.canonical_record(candidate)
        for key in ("person_id","dup_group"):
            external=str(supplied[columns[key]]).strip() if key in columns else ""
            canonical=str(row.get(key,"")).strip()
            if external and canonical and external!=canonical:raise ValueError("Group identifier conflict: "+key)
            # IDs are namespaced by source dataset. Blank groups remain independent.
            value=external or canonical
            if value:
                token=(key,row.get("source_dataset",row.get("batch_id","")),value)
                if token in groups and groups[token]!=split:raise ValueError("Known person/duplicate group spans supplied splits")
                groups[token]=split
            if external:row[key]=external
        adapted.append({**row,"split":split,"external_manifest_fields":supplied})
    return adapted
