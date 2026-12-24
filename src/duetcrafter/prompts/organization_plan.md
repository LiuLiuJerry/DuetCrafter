Use this prompt, the expanded shared rules, and the current context and response schema.

This prompt defines the shared rules for part boundaries, ornament ownership, connection classification, and generation routing. The harness expands organization_rule references when issuing tasks. Each execution stage defines its own budget, transform limits, and solver procedure.

<!-- organization-rule:deformable_generation -->
Prefer agent-written Python for simple geometry governed by predictable parameters. Preserve visible form when choosing a generation method, including for deformable parts, fit children and shared groups. Deformable controls local assembly adjustments only. Keep fit children deformable=true regardless of the generation method.
<!-- /organization-rule:deformable_generation -->

<!-- organization-rule:exterior_extent -->
Exterior visibility and continuity
- Omit fully concealed components. Count any exterior view, including through openings or transparent layers.
- Judge gaps relative to the local form. Keep one continuous part across a short covering when both sides clearly continue the same structure. Mount the covering separately.
- Split distant exposed regions when joining them would require a substantial hidden structure. Attach each at its local interface. Shared identity alone does not justify a hidden connection.
- Where the object disappears into permanent coverage without reappearing, end it at the interface with minimal overlap or closure. Apply this to the root as well.
<!-- /organization-rule:exterior_extent -->

Plan the part organization first. Use original and the full reference views to identify actual objects and structurally grounded modeling components. The original is the authority for observed appearance, while generated backs provide inferred evidence. Defer images, meshes, and numerical bounds.

Read the expanded JSON format example below or open [Organization plan example](organization_plan.example.json). Follow the current response_schema. Derive object identities, count, groups, physical types, and connections from the current references independently of the example. Use [] for groups and assembly_precedence when there is no evidence for them. Node order defines build_order. Omit separate build_order, numerical bbox, size, pose, and rule fields at this stage. Include every externally visible independent part. For each node, record visible evidence, continuity under coverings, actual endpoints and interfaces in its description or requirements.

- Use L0 for an externally visible load-bearing form, L1 for major attachments, and L2 for physical subparts or topology-driven subdivisions. Apply the shared decomposition rules to determine part boundaries and ornament ownership independently of these levels.
- Put the actual L0 root first. List the connected L0 structure consecutively, then place attachments from inside out according to coverage. Node order becomes build_order. Every nonroot node needs a mounting parent earlier in the list. Keep one connected tree without cycles. Place inner interfaces before any outer parts that would hide them.
- In assembly_precedence, use before for the inner part, after for the covering part, and reason for the observed coverage and interface evidence. Precedence is independent of the mounting tree and may span branches. Preserve actual attachment edges and parents. Place covers that obstruct inner fit regions after those regions have been fitted and checked. Examples include trousers before a belt and coat, or a close-fitting necklace before the coat that covers it. Use an empty list when there is no such ordering. Projection overlap alone adds no constraint. Record uncertainty or entanglement in observations and avoid circular dependencies.
- Confirm node order satisfies parent before child, canonical before member, and all assembly_precedence constraints. L0/L1/L2 describe mounting levels. Assembly follows the saved build_order regardless of generation order.
- In each description, identify the part, its location, connection partner, relative proportions, shape, orientation, and pose. Keep estimates qualitative until the second stage.
- Choose innermost or largest for root_reason. Edges form the complete mounting tree. Set connection_type to fit, slot, or hang on each edge. In relation, describe actual contact, inner and outer coverage, openings, and intended exposure. Preserve the full relation through later checks.
- Keep mirrored and repeated instances of independent objects as separate nodes. Resolve ownership before grouping. Record node.group and members, canonical, kind, axis, and note in groups. Place the canonical first. Share its images and geometry, and let the engine reflect mirrored meshes. Group shapes only if they match after uniform scaling and any necessary reflection. Members keep independent boxes, poses, and uniform scales.
- Record physical_type and explicitly set deformable for every node. Nondeformable parts allow whole-part transforms. Deformable parts also permit bounded local deformation. Fit children always require deformable=true. Determine physical_type and permission from evidence rather than the part name.

Return name, root, root_reason, nodes, edges, groups, assembly_precedence, and observations as required by the schema. Report sufficient independent parts based on evidence. Reserve procedural code and assets for later stages.

<!-- organization-rule:connections -->
For every mounting edge, assign connection_type=fit, slot, or hang. Inspect the references and decide whether localized directional contacts suffice or whether the parts must match surfaces, a larger contour, or a containing space. Classify from the interface rather than words such as hanging, sitting, or supporting.
- fit requires a child to match a parent’s overall surface, contour, or containing space. Examples include hair wrapping a head, a belt following clothing, and a cape fitting around shoulders and back. In relation, describe the mating regions, inner and outer layers, required shape and spatial fit, openings, intended exposure, and actual support. Use geometry and the expected connection to assess fit.
- slot joins or inserts parts at corresponding bounded surfaces. The interfaces can be flat, curved, recessed, or actual ring openings. Examples include a body meeting a waistband, an arm meeting a cuff, and a trouser leg meeting a boot opening. Use slot_receiver=parent or child independently of tree direction. Describe the complete matching interfaces and the insertion or end-to-end joint. Ordinary surface contact alone is insufficient.
- hang uses localized directional contact for mounting, support, or grasping while the child keeps its shape. Examples include an earring attachment, a hand holding a spear, an eagle gripping a chair post with both claws, or chair feet resting on a base. In relation, record the actual surfaces, all supported independent points of attachment or support, and direction constraints. Several contacts can belong to one hang edge.
Use slot_receiver only for slot and null otherwise. Keep the existing schema for point mounting and grip. Defer numerical section, depth, and mesh-face annotations. Explain the classification in each relation.

Apply these rules at the boundaries between connection types.
1. Use slot for insertion or end-to-end joints with complete corresponding interfaces, including end surfaces and ring openings. Distinguish hang and fit by whether local contacts suffice or broader matching is needed.
2. The number and area of contacts do not determine the type. A box resting on a table can be hang. Two claws or several chair feet can be separate contacts in a single hang. Avoid thresholds based on size, count, or part name.
3. A seated figure whose shape already fits can use hang with seat support and back contact recorded independently. Use fit when the figure or garment must conform to the available space between the seat, back, and armrests. Classify the actual required matching.
4. Record material and deformation permission independently of connection type, with deformable=true required for fit children. Preserve their actual physical_type. For other nodes, use explicit evidence rather than inferring permission from soft or an omitted field.
5. For hang, explain why local contacts suffice. For fit, identify the shapes or space that must match and why local contact is insufficient. For slot, describe corresponding interfaces and their joint. Record occlusion, inference, and uncertainty in observations, and distinguish them from visible evidence.
6. Classify before solving. Preserve the actual type through annotation failures, transform constraints, and budget limits. Report geometric defects such as caps closing expected openings, filled grip space, or missing mating faces. Supply only fit, slot, or hang in connection_type and omit rule and obsolete types. Use a new branch for formal replanning and preserve frozen graph, policy, and state.
<!-- /organization-rule:connections -->

<!-- organization-rule:part_boundaries -->
Part decomposition rules (entity_layers_topology_v11)
Work in this order. Preserve decisions from each pass when starting the next. Base splits on the original and corroborating views. Treat unseen surfaces as inferred and resolve conflicting generated details in favor of the original.

1. Inventory independent objects across all views. Trace each object across occlusions before selecting the root or splitting objects. Revisit every subject, including partly hidden ones. Keep objects separate from their supports. Identify whole objects by their functional identity before enumerating independent instances. Share generation only for genuinely matching local geometry.
2. Separate wearable layers and attachments on each host, from inside out, BEFORE evaluating geometric continuity.
- Follow hems, seams, cuffs, collars, openings, overlap, straps, fasteners, changes in thickness and attachment points across views. Require evidence of an independently worn or used item. Keep integral construction details with their owner even when a distinct inner surface is visible. Give every supported distinct garment or accessory its own node even if it touches, closely follows or is sculpted into its host. A shared silhouette, a continuous mesh, small size, occlusion or a difficult fit cannot by itself justify merging.
- Preserve the functional identity of each object. Keep subordinate decorative elements with their owning object unless the topology rule below requires subdivision. Separate attachment points, repetition or distinct materials alone do not justify splitting.
- Distinguish an independently worn or used item from details that only embellish it. Describe those details, their layout and relief in the owner's node. Do not invent hidden items or supports.
3. Topology-driven subdivision. Keep each independent object or wearable layer intact by default. Subdivide only when multiple loops or interwoven structures create complex topological interactions with another object. Ordinary contact or fit does not qualify.
- Intrinsic openings, folds and shape complexity alone must not trigger subdivision.
- Use the minimum necessary subdivisions. When uncertain, keep the component intact.
- Give each resulting component a real node, its original item identity, owned shape, mating interface and explicit exclusions. Replace the whole with its components. Never emit both the intact object and the same geometry as children. Preserve the union, openings and silhouette. Mount against the actual supporting region. Distinguish modeling boundaries from detachable seams.
- Keep independent layers separate when choosing attachment types, generation routes or build order. Each visible feature has exactly one owner. The evidence determines the count. Do not aim for a fixed number of pieces or combine unrelated items to save work. Only the planning or repair stage may change those boundaries. When a later task has a frozen graph, report any missed object, layer or topology-driven split for replanning and preserve the assigned boundary.
<!-- /organization-rule:part_boundaries -->

<!-- organization-rule:shape_routing -->
Shape classification and generation routing (shape_routing_v5)
- Fix part boundaries first. Classify the complete owned geometry, including its silhouette, openings, interfaces and ornamentation. A shared group uses one classification and one canonical mesh.
- Prioritize faithful reconstruction of complex surfaces. Use irregular (native 3D) for organic volumes, intricate compound curvature, sculpted transitions, and surfaces shaped by pose, compression or drape. Preserve the actual bulges, hollows, twists and irregular folds between boundaries. Procedural feasibility alone is insufficient.
- Prefer regular (agent-written Python) for simple geometry when predictable construction rules reliably reproduce the visible surface, silhouette, openings and interfaces. Distinguish true relief from texture. Repetition, incidental roughness and small variations can be modeled in code.
- In shape_reason describe how the construction captures the surface or identify the visible relationship it would lose. If the outline is predictable but the characteristic surface between contours is not, choose native 3D. Judge from visible evidence at the reference scale.
- For regular, use image_mode=reference_crops, image_count=0, and geometry_method=procedural_python. Model from the visible regions cropped from the full references.
- For irregular, use image_mode=four_views, image_count=4, and geometry_method=native_3d. Generate four views of the complete single part in a fixed pose and call the specified native backend. Use actual generated views and meshes in place of placeholders.
- Reevaluate the class after any change to part boundaries. Keep geometry classification independent of backend availability.
- These counts apply to conditioning images alone. Preserve the full references and downstream checks on actual meshes, connections, and assembly. Generate each canonical’s images and geometry once while keeping members’ placement and orientation independent.
- Submit shape_class and shape_reason on the node as required by response_schema. Leave pending asset paths empty and omit dummy recipes. The harness routes regular parts to reference crops and procedural_mesh.
<!-- /organization-rule:shape_routing -->

<!-- organization-rule:planning_checks -->
Before submission audit the proposed graph against the references again. Correct omissions before freezing the plan. Record the following findings in observations where available, otherwise in the affected nodes' requirements.
1. Inventory and layers. Inspect front, back, left and right individually. For each host trace the visible layers from inner to outer, recording node IDs and evidence. Look for garments or accessories buried in descriptions of a whole figure, rider, outfit, hair or equipment. For disputed boundaries, identify the owner and the evidence for independent use or wear. Return subordinate details to their owner and preserve their visible geometry. Mark unavailable views and uncertainty.
2. Topology review. For each topology-driven split, name the other object and trace the looping or interweaving across objects. Identify the affected node IDs, the reconstruction risk and how the split reduces it. Undo unsupported splits. Check openings, retained details, ownership, counterparts and sharing across views.
3. Mounting and routing. Check both errors: cutting a continuous local span and inventing a large hidden connection between distant regions. Omit fully concealed items and unsupported extensions. Check actual parents, canonical order, coverage precedence and deformation permissions. Recheck both routes against the views. Reject a procedural approximation that keeps only the outline or replaces distinctive surface variation with generic detail. Confirm every independent item and resulting component is represented exactly once.
<!-- /organization-rule:planning_checks -->

Set generation_orientation=hair_reverse_xz for every isolated head-hair part, including separately modeled sections of a hairstyle. Use standard for other objects, including hair accessories. Shared members inherit the canonical orientation. Keep all images in normal view order. The geometry worker handles the camera swap and rotation.

```json
{{organization_plan_example}}
```
