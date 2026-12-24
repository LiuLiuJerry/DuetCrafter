## arap

**Purpose**
Use as-rigid-as-possible deformation to move a local region while preserving nearby shape detail.

**When to use**
Prefer ARAP whenever a neural mesh needs local deformation. Use it to correct local pose, close a gap, relieve an intersection or adapt a surface to its surroundings. Let ARAP solve the transition instead of directly overwriting a patch of vertices or stretching the entire mesh.

**Control selection**

Choose freely between rendered image annotations and direct vertex inputs on each call. Neither requires trying the other first.

**When to use another operation**
For a whole-part placement error, first correct translation, rotation or uniform scale. For a procedural shape, prefer revising the construction rule. ARAP preserves topology and cannot reconstruct missing geometry. Inspect the resulting contacts and proportions from all sides.

**Render annotations**

Choose this method when it is easier to identify the desired motion or a protected boundary visually. In the assembly script call `views = arap.render(mesh, directory, size=640)` with a separate output directory per part and step, e.g. `Path(__file__).parent / "arap_views" / part_id`. Inspect the individual `clay_front.png`, `clay_back.png`, `clay_left.png`, `clay_right.png` or corresponding textured images. On the next compile keep the render call at the same pose and pass its return value to `arap(mesh, views=views, annotations=points, iterations=50)`.

Use at least four spread, noncollinear surface points. Give each a unique id, source_view, source_pixel in the original render, feature and mode. A moving point needs offsets in at least two independent views, measured from its current projection in each camera. Positive X points right and positive Y down. A zero offset preserves that projection. Fixed points omit targets. For example, two entries in the list could be

```python
dict(id="a", source_view="front", source_pixel=[250, 160], feature="ridge",
     mode="moving", targets=[dict(view="front", offset_pixel=[4, 0]),
                             dict(view="left", offset_pixel=[0, 0])])
dict(id="b", source_view="back", source_pixel=[300, 320], feature="base", mode="fixed")
```

Select real visible surface pixels and leave space between moving and fixed regions. The tool triangulates each displacement and applies it to the nearest vertex on the picked triangle. Recheck picks if the mesh or framing changes.

**Direct vertex controls**

Choose this method for a geometric selection or a known 3D movement. No render or pixel selection is required. Choose one control mode in the input mesh's current 3D coordinate frame.

- Relative displacement uses `arap(mesh, moving=..., direction=..., magnitude=..., fixed=..., iterations=50)`. Supply a nonzero XYZ direction and a nonnegative distance in mesh units. The tool normalizes the direction. You may supply one direction and distance for the entire moving region or one per moving vertex in selection order.
- Absolute placement uses `arap(mesh, targets={vertex_id: [x, y, z], ...}, fixed=..., iterations=50)`. Each value is a desired position.
- `moving` and `fixed` accept vertex indices or a boolean mask over all vertices. Keep them disjoint. Anchor the areas that should stay still and leave an unconstrained transition band. Use at least three distinct constrained positions after coincident seam vertices are welded. Avoid leaving disconnected components unanchored.

**Returns**
A deformed copy with the original faces, UVs and materials. Use the returned mesh in the assembly.

**Example**
Move a local patch selected around a 3D location. Keep the surrounding surface fixed beyond the transition band.
```python
import numpy as np

def move_patch(arap, mesh, center, radius, direction, distance):
    d = np.linalg.norm(mesh.vertices - center, axis=1)
    return arap(mesh, moving=d <= radius, fixed=d >= 2*radius,
                direction=direction, magnitude=distance)
```
