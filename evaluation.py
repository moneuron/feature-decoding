'''Feature decoding evaluation.'''


import ctypes
import gc
from itertools import product
import os
import re

from bdpy.dataform import Features, DecodedFeatures, SQLite3KeyValueStore
from bdpy.pipeline.config import init_hydra_cfg
import hdf5storage
import numpy as np
import pandas as pd


_METRIC_FEATURE_CHUNK_SIZE = 50_000


try:
    _malloc_trim = ctypes.CDLL('libc.so.6').malloc_trim
except (OSError, AttributeError):
    _malloc_trim = None
else:
    _malloc_trim.argtypes = [ctypes.c_size_t]
    _malloc_trim.restype = ctypes.c_int


def _chunked_profile_correlation(x, y, chunk_size=_METRIC_FEATURE_CHUNK_SIZE):
    """Compute profile correlation without full-size float64 copies."""
    n_sample = x.shape[0]
    feature_shape = x.shape[1:]
    x = x.reshape(n_sample, -1)
    y = y.reshape(n_sample, -1)
    result = np.empty(x.shape[1], dtype=np.float32)

    for start in range(0, x.shape[1], chunk_size):
        stop = start + chunk_size
        xc = x[:, start:stop].astype(np.float64)
        yc = y[:, start:stop].astype(np.float64)
        xc -= xc.mean(axis=0, keepdims=True)
        yc -= yc.mean(axis=0, keepdims=True)
        denominator = np.linalg.norm(xc, axis=0) * np.linalg.norm(yc, axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            result[start:stop] = np.sum(xc * yc, axis=0) / denominator

    return result.reshape((1,) + feature_shape)


def _chunked_pattern_correlation(x, y, mean, std, chunk_size=_METRIC_FEATURE_CHUNK_SIZE):
    """Compute pattern correlation while retaining only feature chunks."""
    n_sample = x.shape[0]
    x = x.reshape(n_sample, -1)
    y = y.reshape(n_sample, -1)
    mean = mean.reshape(1, -1)
    std = std.reshape(1, -1)
    n_feature = x.shape[1]

    sum_x = np.zeros(n_sample, dtype=np.float64)
    sum_y = np.zeros(n_sample, dtype=np.float64)
    n_valid_feature = 0

    for start in range(0, n_feature, chunk_size):
        stop = start + chunk_size
        with np.errstate(divide='ignore', invalid='ignore'):
            xc = (x[:, start:stop] - mean[:, start:stop]) / std[:, start:stop]
            yc = (y[:, start:stop] - mean[:, start:stop]) / std[:, start:stop]
        valid = ~np.isnan(xc).any(axis=0) & ~np.isnan(yc).any(axis=0)
        n_valid_feature += np.count_nonzero(valid)
        if valid.any():
            sum_x += np.sum(xc[:, valid], axis=1, dtype=np.float64)
            sum_y += np.sum(yc[:, valid], axis=1, dtype=np.float64)

    with np.errstate(divide='ignore', invalid='ignore'):
        mean_x = (sum_x / n_valid_feature)[:, None]
        mean_y = (sum_y / n_valid_feature)[:, None]

    numerator = np.zeros(n_sample, dtype=np.float64)
    variance_x = np.zeros(n_sample, dtype=np.float64)
    variance_y = np.zeros(n_sample, dtype=np.float64)
    for start in range(0, n_feature, chunk_size):
        stop = start + chunk_size
        with np.errstate(divide='ignore', invalid='ignore'):
            xc = (x[:, start:stop] - mean[:, start:stop]) / std[:, start:stop]
            yc = (y[:, start:stop] - mean[:, start:stop]) / std[:, start:stop]
        valid = ~np.isnan(xc).any(axis=0) & ~np.isnan(yc).any(axis=0)
        if not valid.any():
            continue
        xc = xc[:, valid].astype(np.float64) - mean_x
        yc = yc[:, valid].astype(np.float64) - mean_y
        numerator += np.sum(xc * yc, axis=1)
        variance_x += np.sum(xc * xc, axis=1)
        variance_y += np.sum(yc * yc, axis=1)

    with np.errstate(divide='ignore', invalid='ignore'):
        return (numerator / np.sqrt(variance_x * variance_y)).astype(np.float32)


def _chunked_pairwise_identification(
        pred, true, chunk_size=_METRIC_FEATURE_CHUNK_SIZE,
        pred_labels=None, true_labels=None):
    """Compute pairwise correlation identification using feature chunks."""
    n_pred = pred.shape[0]
    pred = pred.reshape(n_pred, -1)
    true = true.reshape(true.shape[0], -1)
    n_feature = pred.shape[1]

    sum_pred = np.zeros(n_pred, dtype=np.float64)
    sum_true = np.zeros(true.shape[0], dtype=np.float64)
    n_valid_feature = 0

    for start in range(0, n_feature, chunk_size):
        stop = start + chunk_size
        pred_chunk = pred[:, start:stop]
        true_chunk = true[:, start:stop]
        valid = ~np.isnan(pred_chunk).any(axis=0) & ~np.isnan(true_chunk).any(axis=0)
        n_valid_feature += np.count_nonzero(valid)
        if valid.any():
            sum_pred += np.sum(pred_chunk[:, valid], axis=1, dtype=np.float64)
            sum_true += np.sum(true_chunk[:, valid], axis=1, dtype=np.float64)

    with np.errstate(divide='ignore', invalid='ignore'):
        mean_pred = (sum_pred / n_valid_feature)[:, None]
        mean_true = (sum_true / n_valid_feature)[:, None]

    dot = np.zeros((n_pred, true.shape[0]), dtype=np.float64)
    norm_pred = np.zeros(n_pred, dtype=np.float64)
    norm_true = np.zeros(true.shape[0], dtype=np.float64)
    for start in range(0, n_feature, chunk_size):
        stop = start + chunk_size
        pred_chunk = pred[:, start:stop]
        true_chunk = true[:, start:stop]
        valid = ~np.isnan(pred_chunk).any(axis=0) & ~np.isnan(true_chunk).any(axis=0)
        if not valid.any():
            continue
        pred_chunk = pred_chunk[:, valid].astype(np.float64) - mean_pred
        true_chunk = true_chunk[:, valid].astype(np.float64) - mean_true
        dot += pred_chunk @ true_chunk.T
        norm_pred += np.sum(pred_chunk * pred_chunk, axis=1)
        norm_true += np.sum(true_chunk * true_chunk, axis=1)

    with np.errstate(divide='ignore', invalid='ignore'):
        correlations = dot / np.outer(np.sqrt(norm_pred), np.sqrt(norm_true))

    if pred_labels is None:
        matched_indices = np.arange(n_pred)
    else:
        matched_indices = [
            np.where(np.asarray(true_labels) == label)[0][0]
            for label in pred_labels
        ]

    accuracy = np.empty(n_pred, dtype=np.float32)
    for index, matched_index in enumerate(matched_indices):
        differences = correlations[index] - correlations[index, matched_index]
        differences = differences[~np.isnan(differences)]
        with np.errstate(divide='ignore', invalid='ignore'):
            accuracy[index] = np.sum(differences < 0) / (len(differences) - 1)

    return accuracy


# Main #######################################################################

class ResultsStore(SQLite3KeyValueStore):
    """Results store for feature decoding evaluation."""
    pass


def featdec_eval(
        decoded_feature_path,
        true_feature_path,
        output_file='./evaluation.db',
        subjects=None,
        rois=None,
        layers=None,
        feature_index_file=None,
        feature_decoder_path=None,
        average_sample=True,
):
    '''Evaluation of feature decoding.

    Input:

    - deocded_feature_path
    - true_feature_path

    Output:

    - output_file

    Parameters:

    TBA
    '''

    # Display information
    print('Subjects: {}'.format(subjects))
    print('ROIs:     {}'.format(rois))
    print('')
    print('Decoded features: {}'.format(decoded_feature_path))
    print('')
    print('True features (Test): {}'.format(true_feature_path))
    print('')
    print('Layers: {}'.format(layers))
    print('')
    if feature_index_file is not None:
        print('Feature index: {}'.format(feature_index_file))
        print('')

    # Loading data ###########################################################

    # True features
    if feature_index_file is not None:
        features_test = Features(true_feature_path, feature_index=feature_index_file)
    else:
        features_test = Features(true_feature_path)

    # Decoded features
    decoded_features = DecodedFeatures(decoded_feature_path)

    # Metrics ################################################################
    metrics = ['profile_correlation', 'pattern_correlation', 'identification_accuracy']

    # Evaluating decoding performances #######################################

    if os.path.exists(output_file):
        print('Loading {}'.format(output_file))
        results_db = ResultsStore(output_file)
    else:
        print('Creating new evaluation result store')
        keys = ["layer", "subject", "roi", "metric"]
        results_db = ResultsStore(output_file, keys=keys)

    for layer in np.random.permutation(layers):
        print('Layer: {}'.format(layer))

        # Check if all subject/roi/metric combos for this layer are already done
        # BEFORE loading true_y into RAM
        if all(
            results_db.exists(layer=layer, subject=s, roi=r, metric=m)
            for s, r in product(subjects, rois)
            for m in metrics
        ):
            print('Layer already done. Skipped.')
            continue

        true_y = features_test.get(layer=layer).astype(np.float32, copy=False)
        true_labels = features_test.labels

        for subject, roi in np.random.permutation(list(product(subjects, rois))):
            print('Subject: {} - ROI: {}'.format(subject, roi))

            exists = all(
                results_db.exists(layer=layer, subject=subject, roi=roi, metric=m)
                for m in metrics
            )
            if exists:
                print('Already done. Skipped.')
                continue

            # Load decoded features as float32
            pred_y = decoded_features.get(layer=layer, subject=subject, roi=roi).astype(np.float32, copy=False)
            pred_labels = decoded_features.selected_label

            if not average_sample:
                pred_labels = [re.match(r'sample\d*-(.*)', x).group(1) for x in pred_labels]

            if not np.array_equal(pred_labels, true_labels):
                y_index = [np.where(np.array(true_labels) == x)[0][0] for x in pred_labels]
                if average_sample and len(subjects) == 1 and len(rois) == 1:
                    true_y = true_y[y_index]  # drops the unsorted copy immediately
                    true_y_sorted = true_y
            else:
                true_y_sorted = true_y

            # Load Y mean and SD
            # Proposed by Ken Shirakawa. See https://github.com/KamitaniLab/brain-decoding-cookbook/issues/13.
            norm_param_dir = os.path.join(
                feature_decoder_path,
                layer, subject, roi,
                'model'
            )

            train_y_mean = hdf5storage.loadmat(os.path.join(norm_param_dir, 'y_mean.mat'))['y_mean'].astype(np.float32, copy=False)
            train_y_std = hdf5storage.loadmat(os.path.join(norm_param_dir, 'y_norm.mat'))['y_norm'].astype(np.float32, copy=False)

            # Evaluation ---------------------------

            # Profile correlation
            if not results_db.exists(layer=layer, subject=subject, roi=roi, metric='profile_correlation'):
                results_db.set(layer=layer, subject=subject, roi=roi, metric='profile_correlation', value=np.array([]))
                r_prof = _chunked_profile_correlation(pred_y, true_y_sorted)
                results_db.set(layer=layer, subject=subject, roi=roi, metric='profile_correlation', value=r_prof)
                print('Mean profile correlation:     {}'.format(np.nanmean(r_prof)))
                del r_prof

            # Pattern correlation
            if not results_db.exists(layer=layer, subject=subject, roi=roi, metric='pattern_correlation'):
                results_db.set(layer=layer, subject=subject, roi=roi, metric='pattern_correlation', value=np.array([]))
                r_patt = _chunked_pattern_correlation(pred_y, true_y_sorted, mean=train_y_mean, std=train_y_std)
                results_db.set(layer=layer, subject=subject, roi=roi, metric='pattern_correlation', value=r_patt)
                print('Mean pattern correlation:     {}'.format(np.nanmean(r_patt)))
                del r_patt

            # Pair-wise identification accuracy
            if not results_db.exists(layer=layer, subject=subject, roi=roi, metric='identification_accuracy'):
                results_db.set(layer=layer, subject=subject, roi=roi, metric='identification_accuracy', value=np.array([]))
                if average_sample:
                    ident = _chunked_pairwise_identification(pred_y, true_y_sorted)
                else:
                    ident = _chunked_pairwise_identification(
                        pred_y, true_y, pred_labels=pred_labels, true_labels=true_labels
                    )
                results_db.set(layer=layer, subject=subject, roi=roi, metric='identification_accuracy', value=ident)
                print('Mean identification accuracy: {}'.format(np.nanmean(ident)))
                del ident

            # Free per-subject arrays immediately
            del pred_y, true_y_sorted, train_y_mean, train_y_std
            gc.collect()

        # Free layer array BEFORE loading the next layer
        del true_y
        gc.collect()
        if _malloc_trim is not None:
            _malloc_trim(0)

    print('All done')

    return output_file


# Entry point ################################################################

if __name__ == '__main__':

    cfg = init_hydra_cfg()

    decoded_feature_path = cfg["decoded_feature"]["path"]
    gt_feature_path      = cfg["decoded_feature"]["features"]["paths"][0]  # FIXME

    feature_decoder_path = cfg["decoded_feature"]["decoder"]["path"]
    subjects = [s["name"] for s in cfg["decoded_feature"]["fmri"]["subjects"]]
    rois = [r["name"] for r in cfg["decoded_feature"]["fmri"]["rois"]]
    layers = cfg["decoded_feature"]["features"]["layers"]

    feature_index_file = cfg.decoder.features.get("index_file", None)
    average_sample = cfg["decoded_feature"]["parameters"]["average_sample"]

    featdec_eval(
        decoded_feature_path,
        gt_feature_path,
        output_file=os.path.join(decoded_feature_path, 'evaluation.db'),
        subjects=subjects,
        rois=rois,
        layers=layers,
        feature_index_file=feature_index_file,
        feature_decoder_path=feature_decoder_path,
        average_sample=average_sample
    )
