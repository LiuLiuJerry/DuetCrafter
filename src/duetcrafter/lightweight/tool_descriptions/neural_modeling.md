## neural_modeling

**Purpose**
Generate a textured local mesh from a four-view sheet of one part.

**When to use**
Choose this tool when the construction rule would lose characteristic geometry at the final scale. Describe the visible form, important surface variations, material, pose, boundaries and exclusions. For a repeated form, generate one canonical source and place independent copies.

**When to use another operation**
Use direct Python construction when it can preserve the defining details. Reposition existing geometry with mesh transforms. Prefer ARAP for local shape changes on an existing neural mesh. Regenerate only when the source geometry or appearance needs replacement.

**Parameters**
`neural_modeling(name, description)` takes a stable source ID and a nonempty description. On a cache miss, use the host image generator for the `four_views` event. Inspect the output against the supplied reference and orientation contract, then reply with `{"id":"...","sheet":"/absolute/path.png"}`. Geometry and texture generation continue in the same call. Keep the ID and description unchanged across placement edits to reuse the source. For an intentional replacement send `{"op":"refine","regenerate":["id"]}`.

For every isolated head-hair mesh, including individual sections of a hairstyle, call `neural_modeling(name, description, is_hair=True)`. Keep the sheet in normal front, back, left, right order. The tool swaps front with back and left with right for geometry, rotates the mesh 180 degrees around Y, then textures it from the original front. Place the returned mesh in the usual coordinates without repeating the rotation. Leave the flag off for hair accessories and other objects.

**Returns**
An independent copy of the canonical textured `trimesh.Trimesh`. Inspect its bounds and orientation before placing it in the scene. Edits leave the cached source unchanged.

**Example**
```python
part = neural_modeling("relief", "Asymmetric layered relief with irregular undercuts and a matte finish. Exclude adjacent surfaces.")
part.apply_translation(-part.bounds.mean(axis=0))
```
