"""Automatic orientation resolution with an explicit uncertainty policy."""
import hashlib
import io
import math
from dataclasses import asdict
from PIL import Image
from .preprocessing_workflow import orient_pair, fit_and_pad


class OrientationUnresolvedError(ValueError):
    """No model input was produced for an unresolved orientation."""
    def __init__(self, message, prediction=None):
        super().__init__(message)
        self.prediction = prediction or {}
        self.orientation_status = 'UNRESOLVED'


def resolve_direction(image, raw_exif, detector, excluded, on_uncertain, detector_error=None):
    if on_uncertain not in {'stop', 'exif_only'}:
        raise ValueError('Select on_uncertain=stop or exif_only explicitly')
    if type(raw_exif) is not int or raw_exif not in range(1, 9):
        raise OrientationUnresolvedError('Invalid original EXIF. No saved override was applied.')
    exif_image, _ = orient_pair(image.copy(), None, raw_exif, 0)
    try:
        if detector_error is not None:
            raise detector_error
        prediction = detector.predict_image(exif_image, exclude_indices=excluded)
        if not isinstance(prediction,dict):
            raise ValueError('The orientation checker returned an invalid result')
    except Exception as error:
        prediction = {'automatic_clockwise':None,'suggested_clockwise':None,
                      'requires_confirmation':True,'reason':'Automatic checker failed',
                      'error_type':type(error).__name__,'error_message':str(error)}
    finally:
        exif_image.close()
    angle = prediction.get('automatic_clockwise')
    config = detector.config if detector is not None else {}
    try:
        scores_valid = all(math.isfinite(prediction.get(key, float('nan')))
                           for key in ['similarity', 'margin'])
    except (ValueError,TypeError):
        scores_valid = False
    accepted = (config.get('automatic_enabled') is True
                and prediction.get('requires_confirmation') is False
                and type(angle) is int and angle in (0, 90, 180, 270)
                and scores_valid
                and prediction['similarity'] >= config.get('minimum_similarity', float('inf'))
                and prediction['margin'] >= config.get('minimum_margin', float('inf')))
    if not accepted and on_uncertain == 'stop':
        raise OrientationUnresolvedError(
            'Automatic orientation was not accepted. No model input was produced.', prediction)
    turn = angle if accepted else 0
    trace = {'orientation_policy': 'automatic',
             'uncertainty_policy': on_uncertain,
             'orientation_method': 'automatic_model' if accepted else 'unresolved_exif_only',
             'orientation_status': 'AUTOMATIC_ACCEPTED' if accepted else 'UNRESOLVED_EXIF_ONLY',
             'canonical_review_lookup': False,
             'automatic_clockwise_rotation': angle if accepted else None,
             'applied_clockwise_rotation': turn,
             'orientation_prediction': prediction,
             'excluded_references': len(excluded),
             'ready_for_model': accepted,
             'readiness_scope': 'Orientation gate only. Downstream model integration remains unvalidated.'}
    return turn, trace


def preprocess_bytes(content, detector, settings, *, excluded, on_uncertain, detector_error=None):
    """Apply automatic fixed preprocessing without dataset IDs or saved rotations."""
    content = bytes(content)
    with Image.open(io.BytesIO(content)) as source:
        source.load()
        raw = int(source.getexif().get(274, 1))
        transparency = source.mode in {'RGBA','LA'} or 'transparency' in source.info
        turn, orientation_trace = resolve_direction(source, raw, detector, excluded, on_uncertain,
                                                   detector_error=detector_error)
        image, _ = orient_pair(source.copy(), None, raw, turn, settings.padding_rgb)
        oriented_size = image.size
        valid = Image.new('L', image.size, 255)
        photo, _, region, geometry = fit_and_pad(image, None, valid, settings)
        image.close()
        valid.close()
        return {'image': photo, 'mask': None, 'valid_region': region,
                'orientation_status':orientation_trace['orientation_status'],
                'ready_for_model':orientation_trace['ready_for_model'],
                'trace': {'input_kind': 'unseen_image',
                          'source_sha256': hashlib.sha256(content).hexdigest(),
                          'raw_size': source.size, 'oriented_size': oriented_size,
                          'source_mode': source.mode, 'output_mode': 'RGB',
                          'rgb_conversion':'alpha composite onto padding_rgb' if transparency else 'Pillow RGB conversion',
                          'rgb_background':settings.padding_rgb if transparency else None,
                          'exif_orientation': raw, 'effective_exif_orientation': raw,
                          'exif_orientation_override': None, 'manual_clockwise_rotation': None,
                          'view_inferred': False, 'stage_inferred': False,
                          'augmented': False, 'geometry': geometry,
                          'split':'PREDICT',
                          'orientation_order':'original -> EXIF once -> automatic policy -> RGB -> fit/pad',
                          'valid_region_values':{'0':'outside source canvas','255':'source canvas'},
                          'settings': asdict(settings), **orientation_trace}}
