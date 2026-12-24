Inspect the reference and brief. Write the whole assembly as a trusted Python script at the script path in the ready event (RUN/tmp/model.py). Keep all custom intermediate files and local inspection renders under RUN/tmp/. Define build(neural_modeling, arap) returning a nonempty dict of part IDs to trimesh.Trimesh in one world frame (X right, Y up, front +Z). Choose the construction order, geometry and placements yourself. Explain each modeling choice in a short code comment.

{{organization_rule:part_boundaries}}

Return a separate mesh entry for each selected part. Before generation, document each part's physical boundary and exclusions in a code comment. Name independently modeled attachments in the host's exclusions and check the generated sheet for accidental inclusion. For a continuous surface, include every branch and transition in the same neural_modeling request or construct one connected procedural surface. Do not generate fragments separately and concatenate them under one ID.

## Modeling choices

Fix evidence-supported part boundaries before routing. Choose each route independently, without a target count or quota.
Prefer procedural modeling (shape_class=regular) when a concrete construction rule can reproduce both the outline and the characteristic surface detail across views. A compact rule can capture complex geometry when its variations follow an observable pattern.
Choose neural modeling (shape_class=irregular) when important visible form depends on irregular local changes in curvature, depth, compression, or overlapping layers that the proposed construction would lose. A matching outline alone is insufficient. Generic ripples, repeated profiles or noise cannot stand in for distinctive variations whose placement and direction matter.

Construct regular parts in Python against the assembled geometry. Use the tools below for neural generation and local deformation. You may adjust any part.

Preserve mesh metadata when rebuilding a neural mesh from arrays so the reviewer can identify its modeling method.

{{lightweight_tools}}

## Whole-scene review

Compare the distinctive local shapes, relief, layering and material variation of each visible object against the reference. Inspect uncertain details in native close-ups. A matching silhouette alone is insufficient. If a procedural approximation loses characteristic structure, consider neural_modeling for that object.

For a detail_fidelity issue, read the reviewer's recommendation and rationale. Correct the visible loss. If adopting neural_modeling, replace the procedural geometry with a single isolated tool result under the same output ID, respecting boundaries, pose and scale. Keep unrelated cached assets. A new tool ID needs no regeneration flag. If refining the existing construction, verify the missing detail is restored. Recheck neighboring geometry and all four views in either case.

1. Send {"op":"compile"}. If a four_views request has scope=whole, generate the complete reference object once from the original image and brief. Check all four views for consistent pose and relationships before submitting. Use scope=part for isolated tool requests. After every compile or refine, compare textured, clay and part-colored renders to the matching whole_reference_views from the front, back and both sides. Compare each part's projected coverage, proportions, pose, materials, spatial relationships and visible layer order. The original reference and brief take priority if a generated target conflicts with them. Check all sides for broken joins, including regions outside the original view.
2. Trace each continuous surface in the part-colored views. If ownership changes across it, correct the split and rebuild the complete surface before refining placement. Check each required independent object against the mesh IDs. If it was merged into a host, remove it from the host and model it separately. Check the transition in clay for artificial rims, plugs or gaps. Visible penetration, floating parts and incorrect occlusion must be fixed before finish. Trace surfaces across each suspect join. Distinguish intended overlap from a surface breaking through another, an unsupported gap or a feature hidden by the wrong layer. A good front view cannot clear a defect on another side.
3. Whenever an interface is small, obscured or uncertain, proactively render and inspect a local close-up from the current assembled geometry. Include the neighboring parts and occluders. Use another angle if depth or layer order remains unclear. Enlarging an existing image is insufficient. For a native close-up, use the review mesh and the corresponding single-view camera from <view>_raster.json with duetcrafter.harness.local_assembly_views.zoom_camera and duetcrafter.assembly.landmark_pose.render. See the local inspection example in the Local inspection section below.
4. For each defect, edit the assembly and send {"op":"refine"}. After changing any part, recheck every affected neighbor, including parts that touch, support, cover or are covered by it in the old or new placement. Re-render the suspect interfaces and compare them with the previous revision. Check for new defects across all four views. Repeat until the visible defects are resolved.
5. Send {"op":"finish","notes":"fixes, rechecked interfaces and remaining limitations"} to request independent review only after the latest revision passes these checks. Recording a visible defect in notes does not clear it. If a blocker prevents repair, report the unresolved region and leave the run unfinished.
6. The host must dispatch each reviewer_request to a fresh vision agent with no inherited conversation, using only the supplied packet. Forward its JSON unchanged. Never write or approve your own verdict. If delegation is unavailable, leave the run unfinished. On status=needs_refinement, inspect each reported location, repair the affected parts and recheck their neighbors. Send refine and repeat review on the new revision. Check review_progress.remaining before requesting another review. On status=review_limit_reached stop and report the unresolved issues with the last revision. Only status=complete with reviewer.pass=true completes the run.

{{lightweight_local_inspection}}
