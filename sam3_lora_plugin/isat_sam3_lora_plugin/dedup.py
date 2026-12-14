"""Conservative duplicate suppression for instance masks and existing polygons."""
import numpy as np

EXCLUSIVE_GROUPS = (
    frozenset(('fastner', 'fastner_1', 'fastener_2')),
    frozenset(('structuralparts', 'structuralparts_1')),
    frozenset(('copperbar', 'copperbar_1')),
)


def comparable(a, b, cross_class):
    if a == b:
        return True
    return cross_class and any(a in group and b in group for group in EXCLUSIVE_GROUPS)


def prepare(category, score, mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('掩码必须是二维数组')
    yy, xx = np.where(mask)
    if not len(xx):
        return None
    return (category, float(score), mask, (int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1), len(xx))


def mask_iou(a, b):
    x1, y1 = max(a[3][0], b[3][0]), max(a[3][1], b[3][1])
    x2, y2 = min(a[3][2], b[3][2]), min(a[3][3], b[3][3])
    if x1 >= x2 or y1 >= y2:
        return 0.0
    inter = int(np.count_nonzero(a[2][y1:y2, x1:x2] & b[2][y1:y2, x1:x2]))
    return inter / float(a[4] + b[4] - inter)


def filter_duplicates(records, existing, threshold=0.8, cross_class=True):
    """Keep highest scores; existing masks always take precedence.

    Inputs are (category, score, binary_mask); all masks must share a size.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError('去重 IoU 必须在 (0, 1] 内')
    prior = [v for v in (prepare(*r) for r in existing) if v is not None]
    candidates = [v for v in (prepare(*r) for r in records) if v is not None]
    shapes = {v[2].shape for v in prior + candidates}
    if len(shapes) > 1:
        raise ValueError('去重掩码尺寸不一致')
    candidates.sort(key=lambda x: -x[1])
    kept, against_existing, against_new = [], 0, 0
    for candidate in candidates:
        if any(comparable(candidate[0], old[0], cross_class) and mask_iou(candidate, old) >= threshold for old in prior):
            against_existing += 1
        elif any(comparable(candidate[0], old[0], cross_class) and mask_iou(candidate, old) >= threshold for old in kept):
            against_new += 1
        else:
            kept.append(candidate)
    return [(v[0], v[1], v[2]) for v in kept], {
        'existing': against_existing, 'new': against_new,
        'empty': len(records) - len(candidates),
    }
