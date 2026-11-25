"""Public preprocessing interface for baseline training and future image uploads."""
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

if __package__:
    from .runtime.preprocessing_workflow import Settings, Workflow
    from .runtime.automatic_preprocessing import OrientationUnresolvedError
else:
    from runtime.preprocessing_workflow import Settings, Workflow
    from runtime.automatic_preprocessing import OrientationUnresolvedError

STAGE_LABELS = ('1', '2', '3', '3 vertex', '4', '5', '6', '7')
STAGE_TO_INDEX = {label: index for index, label in enumerate(STAGE_LABELS)}
__all__ = ['Preprocessor', 'Settings', 'STAGE_LABELS', 'STAGE_TO_INDEX', 'close_result']


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close_result(result):
    """Release returned PIL images after tensor conversion or saving."""
    for name in ('image', 'mask', 'valid_region'):
        if result.get(name) is not None:
            result[name].close()


def _preview_records(processor, split=None):
    records = processor.records(split)
    selected = []
    for view in ('FRONT', 'TOP', 'LEFT', 'RIGHT', 'BACK'):
        match = next((row for row in records if row['view'] == view), None)
        if match is not None:
            selected.append(match)
    if not selected:
        selected = records[:3]
    if not selected:
        raise ValueError('No eligible records are available for this comparison')
    return selected


def _preview_thumbnail(image):
    from PIL import Image
    preview = image.convert('RGB')
    preview.thumbnail((310, 220), Image.Resampling.LANCZOS)
    return preview


def _preview_sheet(rows, headings):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=14)
        title_font = ImageFont.load_default(size=17)
    except TypeError:
        font = title_font = ImageFont.load_default()
    sheet = Image.new('RGB', (1020, 330 * len(rows)), '#f0f0f0')
    draw = ImageDraw.Draw(sheet)
    for index, (title, panels) in enumerate(rows):
        top = index * 330
        draw.text((12, top + 5), title, font=title_font, fill='#171717')
        for column, (image, details) in enumerate(panels):
            left = column * 340
            draw.text((left + 12, top + 32), headings[column], font=font, fill='#171717')
            sheet.paste(image, (left + (340 - image.width) // 2, top + 57 + (220 - image.height) // 2))
            draw.multiline_text((left + 12, top + 281), details, font=font, fill='#333333', spacing=3)
            image.close()
    return sheet


def preprocessing_preview(processor):
    """Return a five-view comparison sheet and plain-language result records.

    Only bounded examples are processed. The function does not modify source
    photographs, export the dataset or approve orientation.
    """
    from PIL import Image, ImageOps
    if __package__:
        from .runtime.preprocessing_workflow import photograph_to_rgb
    else:
        from runtime.preprocessing_workflow import photograph_to_rgb
    panels, records = [], []
    for row in _preview_records(processor):
        engine, _ = processor._record(row['image_id'])
        path = engine.dataset.resolve(row['relative_path'])
        with Image.open(path) as source:
            source.load()
            original_size = source.size
            original = photograph_to_rgb(source)
            exif_source = ImageOps.exif_transpose(source)
            corrected = photograph_to_rgb(exif_source)
            exif_size = corrected.size
            before = _preview_thumbnail(original)
            after_exif = _preview_thumbnail(corrected)
            original.close()
            corrected.close()
            exif_source.close()
        result = processor.fixed(row['image_id'])
        try:
            trace = result['trace']
            size = result['image'].size
            content = tuple(trace['geometry']['resized_size'])
            left, top = trace['geometry']['padding_offset']
            right, bottom = size[0] - content[0] - left, size[1] - content[1] - top
            orientation = ('Unresolved: EXIF only' if result['orientation_status'] == 'UNRESOLVED_EXIF_ONLY'
                           else result['orientation_status'])
            records.append({'Image': row['image_id'], 'Supplied view': row['view'],
                            'Original size': f'{original_size[0]} x {original_size[1]}',
                            'Output size': f'{size[0]} x {size[1]}',
                            'Colour': 'RGB, three channels',
                            'Padding L/T/R/B': f'{left}/{top}/{right}/{bottom}',
                            'Orientation result': orientation})
            panels.append((row['view'] + ' | ' + row['image_id'], [
                (before, f'Original: {original_size[0]} x {original_size[1]} pixels'),
                (after_exif, f'After valid EXIF: {exif_size[0]} x {exif_size[1]}'),
                (_preview_thumbnail(result['image']),
                 f'Output: {size[0]} x {size[1]} RGB\n{orientation}')]))
        finally:
            close_result(result)
    return _preview_sheet(panels, ('1. Original stored photograph', '2. After EXIF correction', '3. Fixed preprocessing output')), records


def augmentation_preview(processor, *, seed=None):
    """Return unaugmented and two TRAIN variations for available supplied views."""
    panels, records = [], []
    for row in _preview_records(processor, 'TRAIN'):
        reference = processor.fixed(row['image_id'])
        row_panels = [(_preview_thumbnail(reference['image']), 'No random augmentation')]
        close_result(reference)
        for epoch in (0, 1):
            result = processor.training(row['image_id'], seed=seed, epoch=epoch)
            try:
                parameters = result['trace']['augmentation']
                angle = parameters['clockwise_degrees']
                brightness = (parameters['brightness'] - 1) * 100
                contrast = (parameters['contrast'] - 1) * 100
                row_panels.append((_preview_thumbnail(result['image']),
                                   f'Rotation {angle:+.1f} deg clockwise\nBrightness {brightness:+.1f}%, contrast {contrast:+.1f}%'))
                records.append({'Image': row['image_id'], 'Supplied view': row['view'],
                                'Variation': epoch + 1,
                                'Clockwise rotation': f'{angle:+.1f} degrees',
                                'Brightness change': f'{brightness:+.1f}%',
                                'Contrast change': f'{contrast:+.1f}%',
                                'Orientation result': result['orientation_status']})
            finally:
                close_result(result)
        panels.append((row['view'] + ' | ' + row['image_id'], row_panels))
    return _preview_sheet(panels, ('1. Fixed reference', '2. Training variation 1', '3. Training variation 2')), records


__all__ += ['preprocessing_preview', 'augmentation_preview']


class Preprocessor:
    """One interface for manifest records and catalogue-independent prediction.

    Images are RGB PIL objects. Tensor conversion and model-specific
    normalisation belong to the baseline. Orientation flags remain explicit.
    """

    def __init__(self, dataset_root=None, config_path=None, *, load_dataset=False):
        self.config_path = Path(config_path or Path(__file__).parent / 'configs/preprocessing.json').resolve()
        self.config = json.loads(self.config_path.read_text(encoding='utf-8'))
        self.settings = Settings(**{key: tuple(value) if isinstance(value, list) else value
                                    for key, value in self.config.get('settings', {}).items()})
        self.resource_root = self._path(self.config['resource_root'])
        self.policy = self.config.get('orientation_fallback', 'exif_only')
        if self.policy not in {'exif_only', 'stop'}:
            raise ValueError('Select exif_only or stop explicitly')
        self._prediction = Workflow.for_prediction(self.resource_root, self.settings, on_uncertain=self.policy)
        if type(load_dataset) is not bool:
            raise ValueError('load_dataset must be a boolean')
        selected_root = Path(dataset_root).resolve() if dataset_root is not None else (
            self._path(self.config['dataset_root']) if load_dataset and self.config.get('dataset_root') else None)
        if load_dataset and selected_root is None:
            raise ValueError('Configure a dataset root before selecting dataset mode')
        self._dataset = None
        self.manifest_path = None
        if selected_root is not None:
            self.manifest_path = self._path(self.config['manifest_path'])
            expected = self.config.get('manifest_sha256')
            if expected and _hash(self.manifest_path) != expected:
                raise ValueError('The configured manifest changed. Review and version the configuration.')
            self._dataset = Workflow.from_manifest(
                self.resource_root, selected_root, self.manifest_path,
                dataset_version=self.config['dataset_version'], columns=self.config['columns'],
                status_values=self.config['status_values'], settings=self.settings, on_uncertain=self.policy)

    @classmethod
    def for_dataset(cls, config_path=None):
        """Use the configured folder, which defaults to package-local data/."""
        return cls(config_path=config_path, load_dataset=True)

    def _path(self, value):
        return (self.config_path.parent / value).resolve()

    def _require_dataset(self):
        if self._dataset is None:
            raise ValueError('Pass dataset_root to process manifest records. Files/bytes do not require it.')
        return self._dataset

    def records(self, split=None):
        """Return the supplied rows without generating or changing membership."""
        engine = self._require_dataset()
        if split is not None and split not in {'TRAIN', 'VALIDATION', 'TEST'}:
            raise ValueError('Use TRAIN, VALIDATION or TEST')
        return [engine.dataset.record(row['image_id']) for row in engine.dataset.records
                if split is None or row.get('split') == split]

    def _record(self, image_id):
        engine = self._require_dataset()
        row = engine.canonical_record(image_id)
        expected = row['supplied_fields'].get('source_sha256')
        if expected and _hash(engine.dataset.resolve(row['relative_path'])) != expected:
            raise ValueError('Original photograph changed since split creation: ' + image_id)
        return engine, row

    def fixed(self, image_id):
        """Apply unaugmented preprocessing using the saved membership."""
        engine, row = self._record(image_id)
        if row['split'] == 'TRAIN':
            return engine.training(row, split='TRAIN', augment=False)
        return engine.fixed(row, split=row['split'])

    def training(self, image_id, *, seed=None, epoch=0, augment=True):
        """Augment TRAIN only. Advance epoch once per real training epoch."""
        engine, row = self._record(image_id)
        if row['split'] != 'TRAIN':
            raise ValueError('Training augmentation requires a saved TRAIN record')
        if seed is None:
            seed = self.config.get('seed', 42)
        return engine.training(row, split='TRAIN', augment=augment, seed=seed, epoch=epoch)

    def process_file(self, path):
        """Fixed prediction preprocessing without ID, stage, view or manifest."""
        return self._prediction.fixed_file(path)

    def process_bytes(self, content):
        """Fixed preprocessing for future camera/upload bytes."""
        return self._prediction.fixed_bytes(content)

    def iter_split(self, split, *, augment=False, seed=None, epoch=0):
        """Yield (record, result). The consumer must close each result."""
        if augment and split != 'TRAIN':
            raise ValueError('Validation and test cannot receive random augmentation')
        for row in self.records(split):
            result = self.training(row['image_id'], seed=seed, epoch=epoch) if augment else self.fixed(row['image_id'])
            yield row, result

    def export_fixed(self, destination, image_ids=None):
        """Export fixed RGB PNGs and per-item traces to a new folder.

        This cache is for fixed inspection/evaluation. TRAIN augmentation must
        still run from originals, before fit/pad, through training(). No resume
        or implicit retry is performed. Failures remain explicit records.
        """
        engine = self._require_dataset()
        rows = self.records()
        requested = [r['image_id'] for r in rows] if image_ids is None else list(image_ids)
        if not requested or len(requested) != len(set(requested)):
            raise ValueError('Supply a nonempty list of unique IDs')
        for key in requested:
            engine.canonical_record(key)
        destination = Path(destination).resolve()
        destination.mkdir(parents=True, exist_ok=False)
        runtime = Path(__file__).parent / 'runtime'
        model = self.resource_root / 'models/automatic_orientation/reference_deep_calibrated_v1'
        provenance = {
            'settings': asdict(self.settings), 'orientation_fallback': self.policy,
            'manifest_sha256': _hash(self.manifest_path), 'requested_ids': requested,
            'code_sha256': {p.name: _hash(p) for p in [Path(__file__), *sorted(runtime.glob('*.py'))]},
            'model_sha256': {p.name: _hash(p) for p in model.glob('*') if p.is_file()},
            'dependency_versions': {name: version(name) for name in ('Pillow', 'numpy', 'pandas', 'torch')},
            'augmented': False,
        }
        (destination / 'run.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        counts = Counter()
        unresolved = 0
        with (destination / 'processed_manifest.csv').open('x', encoding='utf-8', newline='') as table, \
             (destination / 'records.jsonl').open('x', encoding='utf-8') as traces:
            fields = ['image_id', 'split', 'accepted_stage', 'view', 'output_path', 'status',
                      'orientation_status', 'ready_for_model', 'error_type', 'error_message']
            writer = csv.DictWriter(table, fieldnames=fields)
            writer.writeheader()
            for key in requested:
                row = engine.canonical_record(key)
                record = {name: row[name] for name in ('image_id', 'split', 'accepted_stage', 'view')}
                result = None
                try:
                    result = self.fixed(key)
                    relative = Path(row['split']) / (hashlib.sha256(key.encode()).hexdigest() + '.png')
                    (destination / relative.parent).mkdir(exist_ok=True)
                    result['image'].save(destination / relative, format='PNG')
                    record.update(status='SUCCESS', output_path=relative.as_posix(),
                                  orientation_status=result['orientation_status'],
                                  ready_for_model=result['ready_for_model'])
                    trace = result['trace']
                    unresolved += result['orientation_status'] == 'UNRESOLVED_EXIF_ONLY'
                except Exception as error:
                    record.update(status='HELD' if isinstance(error, OrientationUnresolvedError) else 'ERROR',
                                  error_type=type(error).__name__, error_message=str(error), ready_for_model=False)
                    trace = None
                finally:
                    if result is not None:
                        close_result(result)
                counts[record['status']] += 1
                writer.writerow(record)
                traces.write(json.dumps({**record, 'trace': trace}, allow_nan=False) + '\n')
                table.flush()
                traces.flush()
        summary = {'requested': len(requested), 'success': counts['SUCCESS'], 'held': counts['HELD'],
                   'errors': counts['ERROR'], 'unresolved_outputs': unresolved, 'augmented': False,
                   'all_ready_for_model': counts['SUCCESS'] == len(requested) and unresolved == 0,
                   'scope': 'SUCCESS means an image was produced. It does not certify orientation or baseline integration.'}
        (destination / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        (destination / 'complete.json').write_text(json.dumps({'complete': True, **summary}, indent=2), encoding='utf-8')
        return summary
