"""Explicit dataset manifests and read-only input audits for Section 5.1."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

STAGES = {'1', '2', '3', '3 vertex', '4', '5', '6', '7'}
VIEWS = {'FRONT', 'TOP', 'LEFT', 'RIGHT', 'BACK'}
FIELDS = {'image_id', 'relative_path', 'status', 'accepted_stage', 'view',
          'person_id', 'dup_group', 'duplicate_of', 'source_dataset', 'batch_id', 'split', 'mask_path'}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DatasetManifest:
    """Preserve supplied records without consulting the historical catalogue."""

    def __init__(self, dataset_root, manifest_path, *, dataset_version, columns, status_values):
        self.root = Path(dataset_root).resolve()
        self.path = Path(manifest_path).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)
        if not isinstance(dataset_version, str) or not dataset_version.strip():
            raise ValueError('A dataset version is required')
        if not {'image_id', 'relative_path', 'status'} <= columns.keys() or not columns.keys() <= FIELDS:
            raise ValueError('Map image_id, relative_path and status with supported field names')
        if len(set(columns.values())) != len(columns):
            raise ValueError('Manifest columns must have unambiguous mappings')
        if not status_values or not set(status_values.values()) <= {'ACCEPT', 'REVIEW', 'EXCLUDE'}:
            raise ValueError('Explicit status mappings must use ACCEPT, REVIEW or EXCLUDE')
        self.version = dataset_version
        self.columns = dict(columns)
        self.status_values = dict(status_values)
        self.sha256 = file_hash(self.path)
        self.records = []
        ids = set()
        with self.path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError('Missing or duplicate CSV headings')
            if not set(columns.values()) <= set(reader.fieldnames):
                raise ValueError('A mapped manifest column is missing')
            for supplied in reader:
                if None in supplied or any(value is None for value in supplied.values()):
                    raise ValueError('Malformed CSV record')
                row = {key: supplied[name] for key, name in columns.items()}
                key = row['image_id']
                if not key.strip() or key != key.strip() or key in ids:
                    raise ValueError('Empty, repeated or whitespace-padded image ID: ' + key)
                ids.add(key)
                if row['status'] not in status_values:
                    raise ValueError('Unmapped status: ' + row['status'])
                row['status'] = status_values[row['status']]
                if row['status'] == 'ACCEPT' and row.get('accepted_stage') and row['accepted_stage'] not in STAGES:
                    raise ValueError('Unsupported supplied stage: ' + row['accepted_stage'])
                if row['status'] == 'ACCEPT' and row.get('view') and row['view'] not in VIEWS:
                    raise ValueError('Unsupported supplied view: ' + row['view'])
                if row.get('split') and row['split'] not in {'TRAIN', 'VALIDATION', 'TEST', 'PREDICT'}:
                    raise ValueError('Unsupported supplied split')
                self.resolve(row['relative_path'], require_file=False)
                if row.get('mask_path') and row['status'] == 'ACCEPT':
                    raise ValueError('External masks are not supported in Section 5.1. Preserve them separately.')
                for name in ('accepted_stage', 'view', 'person_id', 'dup_group', 'duplicate_of', 'source_dataset', 'batch_id'):
                    row.setdefault(name, '')
                row.update(dataset_version=self.version, dataset_manifest=str(self.path),
                           dataset_manifest_sha256=self.sha256, supplied_fields=dict(supplied))
                self.records.append(row)
        if not self.records:
            raise ValueError('The manifest has no records')
        self.index = {row['image_id']: row for row in self.records}

    def resolve(self, relative_path, *, require_file=True):
        value = Path(relative_path)
        if not relative_path or value.is_absolute() or value.drive or value.root:
            raise ValueError('Use an explicit path relative to the dataset root')
        path = (self.root / value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Source path escapes the dataset root')
        if require_file and not path.is_file():
            raise FileNotFoundError(path)
        return path

    def record(self, image_id):
        if file_hash(self.path) != self.sha256:
            raise ValueError('Manifest changed. Create a new dataset workflow/version.')
        if image_id not in self.index:
            raise ValueError('Unknown manifest image ID: ' + image_id)
        return dict(self.index[image_id])

    def audit(self):
        """Inspect eligible originals without processing images or assigning splits."""
        rows = []
        for supplied in self.records:
            row = self.record(supplied['image_id'])
            item = {'image_id': row['image_id'], 'status': row['status']}
            if row['status'] != 'ACCEPT':
                item['outcome'] = 'SKIPPED_NOT_ACCEPTED'
            else:
                item.update(missing_annotations=[key for key in ('accepted_stage', 'view', 'person_id') if not row[key]])
                try:
                    path = self.resolve(row['relative_path'])
                    with Image.open(path) as source:
                        source.load()
                        raw = int(source.getexif().get(274, 1))
                        item.update(size=list(source.size), mode=source.mode, exif_orientation=raw)
                        if raw not in range(1, 9):
                            raise ValueError('Invalid EXIF orientation')
                        if source.mode not in {'RGB', 'RGBA', 'L', 'LA', 'P', 'CMYK', '1'}:
                            raise ValueError('Unsupported photograph mode')
                    item.update(outcome='READABLE_ORIENTATION_UNVERIFIED', source_sha256=file_hash(path))
                except Exception as error:
                    item.update(outcome='ERROR', error_type=type(error).__name__, error_message=str(error))
            rows.append(item)
        return {'dataset_version': self.version, 'manifest_path': str(self.path),
                'manifest_sha256': self.sha256, 'records': rows,
                'outcomes': dict(Counter(row['outcome'] for row in rows)),
                'stage_counts': dict(Counter(row['accepted_stage'] for row in self.records if row['status'] == 'ACCEPT')),
                'view_counts': dict(Counter(row['view'] for row in self.records if row['status'] == 'ACCEPT')),
                'limits': 'File/metadata audit only. Missing identities limit leakage checks. Readable does not mean upright or model-ready.'}


def load_config(path):
    """Resolve configured paths relative to the JSON file, without guessing inputs."""
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding='utf-8'))
    required = {'dataset_root', 'manifest_path', 'dataset_version', 'columns', 'status_values'}
    if not required <= config.keys():
        raise ValueError('Missing required dataset configuration fields')
    for name in ('dataset_root', 'manifest_path', 'resource_root', 'orientation_model_dir'):
        if name in config and config[name] is not None:
            if not isinstance(config[name], str) or not config[name]:
                raise ValueError('Set an explicit configuration path: ' + name)
            config[name] = str((path.parent / config[name]).resolve())
    if config['dataset_root'] is None or config['manifest_path'] is None:
        raise ValueError('Select the actual dataset root and revised manifest first')
    return config
