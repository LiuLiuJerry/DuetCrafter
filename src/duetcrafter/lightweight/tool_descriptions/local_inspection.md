## Local inspection

Use the `mesh` path from the latest review. Select a square in pixels on a single view such as `textured_back.png`. Use the top-left origin and include the surrounding surfaces in the window. Run this helper in the same Python environment on an available render GPU. It renders the complete scene through a narrower camera window, preserving occlusion and the revision's part colors. It does not rerun the assembly script or load generation models.

```python
import json
from pathlib import Path
import trimesh
from duetcrafter.assembly.landmark_pose import render
from duetcrafter.harness.local_assembly_views import zoom_camera
from duetcrafter.render.part_colors import colored_clay

def inspect_interface(mesh, view, box, output, size=640):
    revision = Path(mesh).parent
    camera = json.loads((revision / f"{view}_raster.json").read_text())["camera"]
    colors = json.loads((revision / "part_colors.json").read_text())["parts"]
    scene = trimesh.load_scene(mesh, process=False)
    parts = {}
    for name in scene.graph.nodes_geometry:
        transform, key = scene.graph[name]
        parts[name] = scene.geometry[key].copy().apply_transform(transform)
    row = render(parts, zoom_camera(camera, box, size), size)
    row["part_colored"] = colored_clay(row, colors)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for mode in ("textured", "clay", "part_colored"):
        row[mode].save(output / f"{mode}_{view}.png")
```

Call `inspect_interface(mesh, view, [left, top, right, bottom], output)` with a separate output directory under `RUN/tmp/` for each revision and region. Inspect the resulting images and check another view if the contact is still ambiguous. Recenter the window if the revision changes the framing.
