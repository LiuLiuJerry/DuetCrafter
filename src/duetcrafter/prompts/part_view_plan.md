Use this prompt, the expanded shared rules, and the current context and response schema.

{{organization_rule:deformable_generation}}

{{organization_rule:exterior_extent}}

At this planning stage, work on the current part using the original image, whole-object views, organization relationships, and any canonical. Return original_image_box for its full projection in the original and image_boxes for its full projections on the four reference canvases. Include short connecting spans in the full projection. Keep distant, separately mounted regions in their own boxes. Exclude the covering itself and any omitted terminal extension. Defer 3D position, orientation, and uniform scale to assembly of the actual mesh.

Use native pixels with a top-left origin and exclusive right and bottom bounds. Keep reference images and cameras fixed. Specify location, complete silhouette, inferred extent, and neighbor connections. Provide concrete observations of the original and the current source_fingerprint. For body parts record original joint angles, bends, finger and wrist grip, and orientation. The boxes remain fixed projection targets for 3D assembly.

Each symmetric member retains its own location and projection bounds and reuses the canonical images and mesh. Solve each member’s 3D pose and scale independently. A failed shared template requires canonical revision. Keep the actual visible target fixed through the repair.

Before submitting, use the shared part-boundary rules to inspect all views for missed objects, wearable layers, topology-driven subdivisions and repeated instances. Record related node IDs, view evidence, omissions, and uncertainty in observations. This stage plans one part. Report missing nodes separately and preserve the current graph and part boundary.

{{organization_rule:part_boundaries}}

{{organization_rule:shape_routing}}

For a regular part, return visibility for front, back, left, and right. Use visible, partially_visible, or hidden, with at least one visible or partially visible view. Use fixed boxes for crops without rescaling or moving them to avoid occlusion. For an imported regular part with fixed boxes, supply missing visibility without changing its boxes or bbox. The harness proceeds directly to procedural_mesh.

If the imported node has no shape_reason, provide shape_class and shape_reason as well. The harness uses these fields to route generation. Preserve bbox, image_box, and all per-view boxes. Supplement only classification and visibility.
