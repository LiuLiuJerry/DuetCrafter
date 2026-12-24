"""Assembly acceptance on fixed reference pixel grids."""
import numpy as np
from scipy.ndimage import find_objects


def box_iou(a, b):
    """Top-left origin, right and bottom bounds exclusive."""
    width = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(intersection / (area_a + area_b - intersection))


def visible_boxes(owners, part_ids):
    """Extract visible pixels per part before the renderer discards the depth pass."""
    labels = owners + 1  # background -1 becomes 0
    bounds = find_objects(labels, max_label=len(part_ids))
    counts = np.bincount(labels.ravel(), minlength=len(part_ids) + 1)
    rows = {}
    for index, pid in enumerate(part_ids):
        box = None
        if bounds[index] is not None:
            y, x = bounds[index]
            box = [x.start, y.start, x.stop, y.stop]
        rows[pid] = dict(visible_box=box, visible_pixels=int(counts[index + 1]))
    return rows


def compare_box(view, visible_box, visible_pixels, threshold):
    row = dict(reference_box=view.image_box if view else None,
               reference_visibility=view.visibility if view else None,
               visible_box=visible_box, visible_pixels=visible_pixels, iou=None, passed=None)
    if view is None or view.image_box is None:
        row['status'] = 'no_reference_box'
    elif view.visibility == 'hidden':
        row['status'] = 'reference_hidden'
    elif visible_box is None and view.visibility is None:
        row['status'] = 'no_visible_pixels'
    else:
        score = box_iou(visible_box, view.image_box) if visible_box else 0.
        row.update(iou=score, passed=score >= threshold,
                   status='missing_projection' if visible_box is None else
                          'passed' if score >= threshold else 'below_threshold')
    return row


def evaluate_front_boxes(owners, part_ids, nodes, threshold):
    rows = {pid: compare_box(nodes[pid].views.get('front'), **bounds, threshold=threshold)
            for pid, bounds in visible_boxes(owners, part_ids).items()}
    failed = [p for p, row in rows.items() if row['passed'] is False]
    excluded = [p for p, row in rows.items() if row['passed'] is None]
    evaluated = len(rows) - len(excluded)
    return dict(role='diagnostic_only', threshold=threshold, canvas_size=list(owners.shape[::-1]),
                evaluated=evaluated, failed_parts=failed, excluded_parts=excluded,
                passed=not failed if evaluated else None, parts=rows)


def projection_feedback(row, policy):
    """Positive center error is right/down on the reference canvas, independent of world axes."""
    tol = policy.front_size_tolerance
    limit = policy.front_center_tolerance
    ref, box = row['reference_box'], row['visible_box']
    errors = []
    result = dict(reference_box=ref, visible_box=box, reference_visibility=row['reference_visibility'],
                  size_ratio_range=[1-tol, 1+tol], max_abs_center_offset=limit,
                  width_ratio=None, height_ratio=None, center_offset_xy=None, center_offset_px=None,
                  iou_diagnostic=row['iou'], violations=errors, passed=None, status=row['status'])
    if row['iou'] is None:
        return result
    if box is None:
        errors.append('missing_projection')
    else:
        w, h = ref[2]-ref[0], ref[3]-ref[1]
        width, height = (box[2]-box[0])/w, (box[3]-box[1])/h
        dx, dy = [(box[i]+box[i+2]-ref[i]-ref[i+2])/2 for i in (0,1)]
        result.update(width_ratio=width, height_ratio=height,
                      center_offset_xy=[dx/w, dy/h], center_offset_px=[dx, dy])
        checks = [
                (width-1, tol, 'too_narrow', 'too_wide'),
                (height-1, tol, 'too_short', 'too_tall'),
                (dx/w, limit, 'too_far_left', 'too_far_right'),
                (dy/h, limit, 'too_high', 'too_low')]
        for value, bound, low, high in checks:
            if abs(value) > bound + 1e-12:
                errors.append(low if value < 0 else high)
    result.update(passed=not errors, status='outside_limits' if errors else 'passed')
    return result


def fit_projection(raster, camera, owner, view, policy):
    """Undo the single isotropic scale applied by resized_camera, including non-square views."""
    visible = raster['visible_boxes'][owner]
    box = visible['visible_box']
    ratio = max(camera['size']) / max(raster['camera']['size'])
    native = [x * ratio for x in box] if box else None
    row = compare_box(view, native, visible['visible_pixels'], policy.min_front_box_iou)
    return projection_feedback(row, policy)


def validate_projection_review(projection, action, occlusion_explanation):
    """Only a visible, measured deviation can be accepted with occlusion evidence."""
    if action == 'done' and projection and projection['passed'] is False:
        if projection['visible_box'] is None:
            raise ValueError('Expected visible front projection is missing. Adjust or mark unresolved.')
        if not (occlusion_explanation or '').strip():
            raise ValueError('Front projection outside limits. Adjust, give a supported occlusion_explanation for done, or mark unresolved.')
    elif occlusion_explanation is not None:
        raise ValueError('occlusion_explanation is only for done with measured front deviations')


def projection_report(diagnostics, policy, reviews):
    """Recheck the completed scene. A prior occlusion review covers only the same deviations."""
    rows, explained, failed = {}, [], []
    for pid, box in diagnostics['parts'].items():
        result = rows[pid] = projection_feedback(box, policy)
        if result['passed'] is not False:
            continue
        review = reviews.get(pid, {})
        explanation = review.get('occlusion_explanation')
        if (explanation and box['visible_box'] is not None
                and set(result['violations']) <= set(review['front_projection']['violations'])):
            explained.append(pid)
            result.update(status='occlusion_explained', passed=True, occlusion_explanation=explanation)
        else:
            failed.append(pid)
    return dict(canvas_size=diagnostics['canvas_size'], evaluated=diagnostics['evaluated'],
                excluded_parts=diagnostics['excluded_parts'], explained_parts=explained,
                failed_parts=failed, passed=not failed if diagnostics['evaluated'] else None, parts=rows)


def measure_front_boxes(meshes, nodes, camera, threshold):
    """One full-scene depth pass after all placements and deformations."""
    from ..render.raster import renderer
    raster = renderer()
    scene = raster.prepare(meshes, namespace='assembly')
    front = raster.render(scene, camera, identity_only=True)
    return evaluate_front_boxes(front['owners'], list(meshes), nodes, threshold)


def _union(boxes):
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    return [op(b[i] for b in boxes) for i, op in enumerate((min, min, max, max))]


def check_groups(graph, report, policy):
    """Compare completed mounting families and symmetry sets in the same front depth pass."""
    rows = report['parts']
    parents = {edge.child: edge.parent for edge in graph.edges}
    families = {}
    for child, parent in parents.items():
        families.setdefault(parent, [parent]).append(child)

    def groups():
        for root, members in families.items():
            yield 'mount:' + root, members, parents.get(root)
        for group in graph.groups:
            mounts = {parents.get(p) for p in group.members}
            yield 'symmetry:' + group.id, group.members, next(iter(mounts)) if len(mounts) == 1 else None

    results = {}
    for key, members, parent in groups():
        ids = [p for p in members if p in rows and rows[p]['passed'] is not None]
        if len(ids) < 2:
            continue
        ref = _union(rows[p]['reference_box'] for p in ids)
        box = _union(rows[p]['visible_box'] for p in ids)
        result = projection_feedback(dict(reference_box=ref, visible_box=box,
            reference_visibility='combined', iou=box_iou(ref, box) if box else 0., status='measured'), policy)
        result['members'] = ids
        # Dividing the two scale ratios compares group-to-parent proportions
        # independently of a common camera zoom. Never divide by a hidden parent.
        anchor = rows.get(parent)
        if box and anchor and anchor['passed'] is not None and anchor['visible_box']:
            relative = {}
            for axis, low, high in [('width', 'narrow', 'wide'), ('height', 'short', 'tall')]:
                ratio = result[axis+'_ratio'] / anchor[axis+'_ratio']
                relative[axis+'_ratio'] = ratio
                if abs(ratio - 1) > policy.front_size_tolerance + 1e-12:
                    result['violations'].append('relative_too_' + (low if ratio < 1 else high))
            result['relative_to_parent'] = dict(part_id=parent, **relative)
            if result['violations']:
                result.update(passed=False, status='outside_limits')
        results[key] = result
    report['groups'] = results
    report['failed_groups'] = [key for key, row in results.items() if not row['passed']]
    if report['failed_groups']:
        report['passed'] = False
