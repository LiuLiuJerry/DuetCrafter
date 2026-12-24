"""Head hair uses the opposite cameras only during neural geometry inference."""
import re

import numpy as np

HAIR = 'hair_reverse_xz'
OPPOSITE = {'front': 'back', 'back': 'front', 'left': 'right', 'right': 'left'}


def is_hair_label(label):
    """Recognize common source IDs in older plans/scripts without semantic tags."""
    words = re.sub(r'([a-z])([A-Z])', r'\1 \2', label).lower()
    words = set(re.findall('[a-z]+', words))
    if words.intersection({'pin', 'pins', 'clip', 'clips', 'band', 'tie', 'ribbon', 'bow',
                           'ornament', 'accessory', 'charm', 'jewelry', 'facial', 'beard',
                           'body', 'face', 'with'}):
        return False
    return bool(words.intersection({'hair', 'hairstyle', 'hairdo', 'wig', 'ponytail', 'bangs',
                                    'pigtails', 'coiffure', 'forelock', 'topknot'})
                or re.search('\u5934\u53d1|\u53d1\u578b|\u957f\u53d1|\u77ed\u53d1|\u5218\u6d77|\u53d1\u9afb|\u53d1\u675f|\u9a6c\u5c3e\u8fab', label))


def conditioning_mapping(mapping, orientation):
    """Compose each model camera with the reviewed view it should actually see."""
    if orientation == HAIR:
        return {camera: OPPOSITE[view] for camera, view in mapping.items()}
    return mapping


def restore_matrix():
    """180 degrees about harness Y, after the backend's coordinate conversion."""
    return np.diag([-1., 1., -1., 1.])


def restore_mesh(path):
    import trimesh
    from .storage import sha
    before = sha(path)
    mesh = trimesh.load(path, force='mesh', process=False)
    matrix = restore_matrix()
    mesh.apply_transform(matrix)
    mesh.export(path)
    return dict(contract=HAIR, matrix=matrix.tolist(), input_sha256=before,
                output_sha256=sha(path), view_mapping=OPPOSITE)
