Use this prompt, the expanded shared rules, and the current context and response schema.

When face_on_required=true, first use default_contact_views: these contact_* images are already attached for BOTH endpoints. Cameras look along the placed component-center line, converted through each endpoint's inverse source-to-world linear transform into source coordinates. No extra inspect call is required if this view shows the correct surface. If needed use inspect_contact_regions to change only the endpoint requiring another direction; omitted yaw/pitch reuse the default direction, and neighbor_part_id selects a pair when there are multiple neighbors. Annotate polygons only on those returned contact_* images, never directly on the original fixed views. Every endpoint of every named contact must include face_on_view and face_on_observations; its anchor and at least one region use that declared inspected view. The anchor outward normal must face the camera within {{face_on_limit_degrees}} degrees. Use check_contact_regions on the paired draft before final submission. It directly attaches FOUR annotated source views per endpoint, actual source/world triangle normals, errors for BOTH sides, and suggested source-space yaw/pitch. Suggestions do not automatically move cameras/points or guarantee visibility; inspect semantic correctness and occlusion before changing a view. Different mounts and curved surfaces may need different views. Describe why the surface is seen face-on, what is covered and any uncertainty.

For a hand grip, identify the palm and back of the hand from the thumb base, creases and pads, knuckles, nail orientation, and multiple views. The side facing the camera can be either. Place each contact region and anchor inside the grip, on the palm, inner bent fingers, or inner thumb surface facing the held object. Explain how the object sits between these surfaces and which side of the object each region touches. Locate the anatomically correct surface first, then turn the camera for a face-on inspection. Preserve the inner contact location even when an outer surface would be easier to see or would pass the normal check. Inspect the actual opening from several angles when needed. If the mesh lacks the inner surface or no view reveals it, record the missing geometry or evidence and use unresolved. Detect these surfaces from the geometry rather than the part name.

Contact annotation failure must KEEP the component. Try actual paired surfaces honestly. If they cannot be observed or established, submit status=unresolved (or unavailable with the true annotation limitation). The harness preserves the failed response and transfers this component to an explicit four-view agent visual-placement task; it does not discard this component or its mounted descendants. Use at most contact_max_attempts distinct annotation drafts across check_contact_regions and direct submission. Correct geometric or face-on failures in the same task while annotation_attempts_remaining permits. After the last failed draft the harness commits visual fallback. Call next_request. Identical retransmissions, process resumes and formal submission of an already checked draft do not spend an additional attempt. Explicit unresolved/unavailable may give up early. Do not invent surfaces to bypass failure. After a passed preflight inspect the directly attached overlays and submit the same draft; success is geometry validity, not semantic approval. The initial pose remains only an initialization: the agent must inspect current complete-scene/reference views and explicitly retain or adjust a visual candidate. Original slot/hang classification is unchanged, contact stays unverified, and deformable-component penetration review still follows. Stale requests, schema/classification errors and changed inputs are not annotation fallback. A genuinely missing source asset is reported honestly. Root nodes need no invented contact.

The CURRENT node has a successfully solved, observable visual pose (without per-part visual review). This task happens
inside sequential assembly, before moving to the next node's pose estimation.
Use ONLY observation_scope: this part and ONLY the already assembled neighbors in required_edges; their actual
clay mesh annotation_views, plus the four whole-object REFERENCE images.
The clay images share the exact raster camera and pixel grid with the face-ID
and barycentric maps. source_appearance describes the underlying asset, not the
annotation image: material colors and texture markings are not contact evidence.
These are not generated part images or preliminary whole-assembly renders.
Do not open non-neighbor images, global model sheets or whole-scene previews, and
do not reuse image observations from other node contexts.

Annotate exactly required_edges, which connect this node to already assembled
neighbors. Other incident edges are deferred until their other endpoint reaches
assembly. Preserve connection_type if present and the full semantic relation.
Use the planned fit / slot / hang strategy, retaining its roles:
- fit: absent from required_edges in visual_fit_soft_arap_v1. Do not invent a
  contact area for fit; the separate assembly_fit_adjust task handles visual pose.
- slot: annotate ONE COMPLETE actual interface surface on EACH endpoint. It may
  be planar, curved, recessed, or an actual annular face. Cover the full bounded
  surface with polygons, not a thin perimeter strip or an arbitrary side patch.
  Return exactly one contact pair, referenced by slot.contact. Multiple source
  polygons/views may jointly cover that one surface; do not split it into several
  local contacts or combine unrelated terminal faces into a nominal full face.
  A complete surface is a semantic mesh patch, not a single triangulation face.
  Use surface_mode=complete_surface and surface_reviews.parent/child with
  complete=true, surface_name, boundary_description and actual observations.
  These are visual evidence, not a mathematical completeness certificate. Inspect
  the back-projected full-region overlays; missing visible patches must be repaired.
  If part of the surface is hidden, use inspect_contact_regions for more clay
  views and union their actual visible polygons before asserting completeness.
  Never fill a physical hole with an invented surface. If the surface is absent
  or cannot be fully observed, record unresolved rather than claiming complete.
  parent_loop/child_loop are optional auxiliary evidence, not planar constraints.
  Select contact and receiver (matching slot_receiver). depth_ratio is an optional
  initialization offset, not an acceptance condition. Paired annotated surfaces
  may interpenetrate; there is NO planarity, contact-gap, center-distance or
  distance-based coverage gate. The ONLY numeric interface acceptance condition is
  at least one actual contact point between the two annotated surfaces (touch or
  intersection). Orientation, outside-region penetration, exposure and closure
  are not numeric gates for this slot. Appearance is checked in the separate
  assembly_fit_adjust task, which supplies its own transform limits and budget;
  each candidate still requires four-view review and actual contact rechecks.
  Preserve the visual orientation and parent. Initialize with surface-center translation.
  In visual_fit_soft_arap_v1, ordered actual boundary loops may justify child
  canonical transverse scale; never infer longitudinal shortening from one interface.
- hang: one unified contract covers mounting, support and gripping. There may be MORE THAN ONE mounting point: first
  inspect all four complete-object reference views to determine the full mounting
  pattern, including both ends, straps, loops and separated supports where visible.
  Finding one anchor is not evidence that the mounting is complete. Cross-check
  the endpoints' clay views, inspect additional angles for hidden source surfaces,
  and annotate every reference-supported mounting location as a separate paired
  contact region on both endpoints. Explain the evidence for a single support or
  multiple supports in observations; record occluded/uncertain supports honestly,
  without inventing contacts. Annotate one or more actual paired contact regions,
  including separate palm/finger contacts only where the references support them.
  Every annotated pair must pass anchor-distance and surface-normal/tangent checks.
  Contact-region area coverage, including coverage_min, is diagnostic only and
  must not gate acceptance. Do not add contacts merely to meet a numeric count.
  Automatic placement uses all annotated anchors and changes translation only,
  preserving orientation and size.
  Subsequent deformable-component ARAP is optional only for visible penetration in the new contract.
Only fit/slot/hang connection types are supported; retired edge fields and connection types are rejected.
Return polygons in regions using source_view and pixels on EACH endpoint's
individual original clay render; never use collage coordinates, world-space
seed positions/radii, guessed face IDs, or generated-image pixels. Use multiple
views to cover the visible contact surface. If a needed terminal/inner/rear surface is hidden,
call inspect_contact_regions(request_id, part_id, yaw_degrees, pitch_degrees, zoom, size)
to render additional clay views before declaring it unobservable. Orbit/tilt to look
through existing openings. Use its returned source_view ID and original image pixels
in regions, anchor and tangent, including exposure regions. The new render has exact
surface maps but no matching reference view; exposure.views still describes only
the original four reference directions. Do not infer hidden/back-facing faces.
The harness unions actual visible face IDs inside these polygons, then retains the largest connected component by actual surface area for EACH named contact endpoint independently. Adjacency uses shared triangle edges and exactly coincident positions across UV seams without changing source topology or face IDs. Outside slot boundary points are discarded; fewer than four retained points on either endpoint disables automatic proportion fitting. Anchors on discarded components require re-annotation, never automatic relocation. Separate justified hang mounts remain separate contacts. Whole triangles are selected. Define polygon boundaries from the supplied annotation_views.
The preflight tool returns back-projected region overlays as directly attached images, not just paths, while retaining immutable audit files. Inspect them before final submission. Yellow dots identify visible anchors, green segments show outward surface normals, and each endpoint has four original-size source views; hidden faces/anchors are not drawn through occluders.
Distinguish outer and inner walls and front and rear surfaces using actual geometry
across views. A matching image location or a dark patch does not establish that
two surfaces touch. If the required inner surface is absent or unobservable,
record the missing evidence rather than substituting the opposite outer surface.

Pick an anchor source_view/source_pixel inside each region. Pick a distinct
tangent source pixel on the same mesh to specify a directed surface tangent.
The harness back-projects both through the exact face-ID/barycentric maps, uses
the anchor face's actual outward normal as axis, and projects anchor-to-tangent
into that face's tangent plane. Choose axis_relation consistent with both actual
surface normals; do not invent local directions or move points to fake a pass.
Hang uses all reference-supported contact pairs without point/grip subtypes.
Optional exposure regions also use pixel polygons and remain diagnostic. exposure.views describes observed WHOLE-REFERENCE visibility,
not whether a face is visible in its isolated mesh render. Exclude intended
collar/cuff openings. Explain original-reference evidence and uncertainties.

The initial visual pose objective stays image-only. Any justified slot proportion
change occurs in original canonical space, never as a world-axis stretch. Legacy
complete_surface requests retain translation-only behavior. New deformable children of
any connection type can use later local ARAP for visible penetration, keeping the
parent and global pose fixed and protecting contact/support regions and details.
Do not expand the surface beyond its actual boundary to hide unrelated penetration.
If evidence is insufficient, return status=unresolved and no connections.

New visual_fit_soft_arap_v1 requests contain mandatory slot/hang edges only. Fit is handled by a separate agent visual pose task without mandatory contact areas. Slot automatically adjusts translation and, when justified, child canonical transverse proportions; supplying at least four ordered actual surface boundary points per endpoint enables proportion fitting, while unobserved longitudinal size stays fixed. Do not fabricate loops to force scale. Complete curved faces remain valid and their distance/planarity is not an acceptance gate. Automatic contact-region fitting uses hard per-axis scale bounds {{slot_scale_range}}, retaining unsupported longitudinal scale at 1 and preserving the initial orientation. After automatic placement, assembly_fit_adjust supplies the applicable post-contact adjustment permissions and budget; failed annotation instead enters that task's contact_fallback mode. These two modes have different permissions and must not be conflated. Candidate review and all actual contact rechecks still follow. Independent visible-penetration review and any eligible ARAP belong to assembly_deform_step.


Use the connection semantics, references, and actual geometry to identify an end-to-end joint, insertion, grip, or support. Describe the interface and both surface roles in observations. For an end-to-end joint, annotate the facing cross-sections and full boundaries. Add clay views along the joint axis or with a different pitch when the four standard views hide them. An actual cap on the planned cut boundary can serve as a mating section. For insertion, use the actual inner wall and inserted surface. For a grip, use the palm or fingers and the handle. Select actual faces around a hole and report any cap that blocks an opening that should stay open. If closer inspection shows that an end face is absent or unobservable, record that finding. Keep existing frozen runs and annotations intact.

Prioritize the planned seam. For a sleeve and arm or trouser leg and boot shaft, identify the paired end interfaces before considering an overlap along the sidewalls. Use solid cross-sections or the actual rim that surrounds an open center. Add sidewall evidence when the reference and actual geometry support overlapping insertion, and retain the original seam as the primary interface.
