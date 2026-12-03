"""Offline metric-depth diagnostics. Never qualifies or commands a vehicle.

All statistics use native meters without fitting a scale/shift to reference.
Signed error is prediction minus optical-axis ground truth (positive is risky).
"""
from dataclasses import asdict
import numpy as np

from tello_nav.controller.sectors import SectorConfig, sector_rectangles, analyze

DISTANCE_BINS = (0., .5, 1., 1.5, 2., 3., 5., 8., 12., 20.)


def error_statistics(prediction, reference, mask=None):
    p, g = np.asarray(prediction), np.asarray(reference)
    if p.shape != g.shape or p.ndim != 2:
        raise ValueError('expected aligned HxW prediction/reference')
    selection = np.ones(g.shape, bool) if mask is None else np.asarray(mask, bool)
    if selection.shape != g.shape:
        raise ValueError('mask shape differs')
    known = selection & np.isfinite(g) & (g > 0)
    valid = known & np.isfinite(p) & (p > 0)
    result = dict(reference_pixels=int(known.sum()), valid_pixels=int(valid.sum()),
                  missing_prediction_pixels=int((known & ~valid).sum()))
    if not valid.any():
        return result
    p, g = p[valid].astype('f8'), g[valid].astype('f8')
    e = p-g
    # Release full-resolution population copies before percentile workspace is
    # allocated. Important for multi-scene corpora on the 15GB target machine;
    # formulas and full-pixel precision remain unchanged.
    absrel=float(np.mean(abs(e)/g));ratio=float(np.median(p/g))
    over_relative=float(np.mean(e/g > .25))
    near_count=int(np.sum(g<=1.8));false_free_count=int(np.sum((g<=1.8)&(p>1.8)))
    del p,g
    result.update(paired_coverage=float(valid.sum()/known.sum()),
        signed_bias_m=float(e.mean()), RMSE_m=float(np.sqrt(np.mean(e**2))),
        AbsRel=absrel, median_scale_ratio=ratio,
        signed_error_percentiles_m=dict(zip(('p01','p05','p50','p95','p99'),
            map(float, np.percentile(e,[1,5,50,95,99])))),
        absolute_error_percentiles_m=dict(zip(('p50','p90','p95','p99'),
            map(float,np.percentile(abs(e),[50,90,95,99])))),
        overestimate_gt_025m_fraction=float(np.mean(e > .25)),
        overestimate_gt_050m_fraction=float(np.mean(e > .5)),
        overestimate_gt_25pct_fraction=over_relative,
        maximum_overestimate_m=float(max(0., e.max())),
        # Pixel diagnostic only: NOT a controller-level miss/clearance guarantee.
        near_reference_pixels=near_count,
        dangerous_false_free_pixels=false_free_count)
    return result


def evaluate(prediction, reference):
    h,w = reference.shape
    roi = np.zeros((h,w),bool)
    for x0,y0,x1,y1 in sector_rectangles((h,w), SectorConfig()).values():
        roi[y0:y1,x0:x1] = True
    result = dict(all=error_statistics(prediction,reference),
                  controller_roi=error_statistics(prediction,reference,roi),
                  near_obstacle=error_statistics(prediction,reference,reference<=1.8),
                  near_controller_roi=error_statistics(prediction,reference,roi & (reference<=1.8)), bins={})
    for lo,hi in zip(DISTANCE_BINS[:-1],DISTANCE_BINS[1:]):
        result['bins'][f'{lo:g}..{hi:g}m'] = error_statistics(
            prediction,reference,(reference>lo)&(reference<=hi))
    # Static sector diagnostic, with the actual any-close-pixel/minimum rule.
    # This is not a stateful controller decision, trajectory, or flight result.
    ps,gs=analyze(prediction,SectorConfig()),analyze(reference,SectorConfig())
    result['sector_statistics']=dict(prediction={k:asdict(v) for k,v in ps.items()},
                                     reference={k:asdict(v) for k,v in gs.items()})
    result['static_sector_diagnostic']={}
    for threshold in (1.8,2.15):
        false_clear=[name for name in gs if gs[name].known and not gs[name].clear(threshold)
                     and ps[name].clear(threshold)]
        result['static_sector_diagnostic'][f'{threshold:g}m']=dict(
            false_clear_sectors=false_clear,
            false_blocked_sectors=[name for name in gs if gs[name].clear(threshold) and ps[name].known and not ps[name].clear(threshold)],
            unknown_prediction_sectors=[name for name in ps if not ps[name].known],
            false_stop_frame=all(s.clear(threshold) for s in gs.values()) and
                any(s.known and not s.clear(threshold) for s in ps.values()),
            false_free_frame=all(s.clear(threshold) for s in ps.values()) and
                any(s.known and not s.clear(threshold) for s in gs.values()))
    return result
