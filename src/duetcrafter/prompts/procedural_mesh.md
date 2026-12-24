Use this prompt, the expanded shared rules, and the current context and response schema.

Follow the generation permissions in [Organization plan](organization_plan.md).

{{organization_rule:deformable_generation}}

{{organization_rule:exterior_extent}}

Use the supplied visible reference crops to write a complete Python model for the current regular part. Use the crops as the only images for this step. Submit source_fingerprint, python_code, parameters, assumptions, and observations through submit or submit_and_advance.

Define build_mesh(parameters) in python_code and return trimesh.Trimesh or trimesh.Scene. Use the installed numpy, trimesh, scipy, and math for primitives, profile extrusion, surfaces of revolution, sweeps, or direct triangle construction. Use complex booleans only when dependencies are already available. Keep the program local and self-contained. Omit package installation, networking, subprocesses, run-state or weight access, and external file I/O. The harness executes the program in a separate Python process and manages export, integrity checks, logs, timeout, and budget.

The reference_views are original-size RGBA crops of the current part from whole-object views. Read visibility, crop bounds, and crop_to_reference in reference_crops. Hidden views have no image. Inspect every visible fragment in partially_visible views. Exclude any background, occluders, or neighbors included in the crop. Match visible silhouettes, holes, layers, cross-sections, proportions and the placement and relief of owned ornaments. Record short local connections under coverings and the necessary wall thickness, closure and mating surface in assumptions.

Use local coordinates with Y up and front toward +Z. Preserve pose and proportion. The assembly stage sets world position and uniform scale. Model the complete current part and its assigned simple ornamentation using actual geometry. For symmetric or repeated parts, write only the canonical program. The harness handles reuse or reflection.

For a deformable part, sample curves and contact areas with enough connected triangles for local adjustment. Preserve the planned openings and fit surfaces.

For revisions, read previous_program and previous_error and return the complete revised code and parameters. Execution errors and integrity failures share the same max_attempts budget, including the first execution. Check remaining_attempts before retrying. Preserve fixed references, boxes, and requirements. The harness checks the resulting mesh and saves four-view renders.

The harness saves the code, parameters, logs, raw mesh, and cleaned mesh. A successful generation requires actual execution and an actual artifact. Reuse the canonical program and mesh for mirror or repeat members through the sharing workflow. Prefer the original front RGBA crop for texturing when available. Treat it as an image crop. With stop_after=images, skip this stage. Preserve frozen runs.
