<!-- organization-rule:graph_boundaries -->
Give each selected part a node with its own extent, mounting interface and exclusions. Decomposition granularity is independent of mounting levels L0/L1/L2. When the graph is frozen, preserve ownership and report missed boundaries for replanning.
<!-- /organization-rule:graph_boundaries -->

<!-- organization-rule:exterior_extent -->
Exterior visibility and continuity
- Omit fully concealed components. Check all exterior views, including openings and transparent layers.
- Preserve a continuous span under short coverage. Include the covering in its assigned part according to the selected boundaries.
- Give distant exposed regions local mounts if joining them requires inventing a large hidden structure. End permanently hidden extensions at the interface with minimal overlap or closure.
<!-- /organization-rule:exterior_extent -->

<!-- organization-rule:planning_checks -->
Before submission audit the graph against each available view. Trace each visible feature to its owning node. Record evidence for disputed boundaries, inferred interfaces and uncertainty in observations or node requirements. Check openings, short continuous spans and hidden extensions. Confirm mounting parents, canonical order, coverage precedence and deformation permissions. Recheck modeling choices against both the silhouette and characteristic surface variation.
<!-- /organization-rule:planning_checks -->

<!-- organization-rule:review_split -->
Assess matches_reference for visible shape, proportion, texture, color and connection areas. Judge single_object and indivisible at the selected decomposition level. Identify missing boundaries and their visual evidence in suggested_subparts. Accept details assigned to the current owner.
<!-- /organization-rule:review_split -->

<!-- organization-rule:repair_split -->
Apply the selected decomposition level to the failed region. For each supported split, create nodes and update mounting edges, bbox and size. You may retain the main piece's ID. Regenerate its image to exclude separated pieces.
<!-- /organization-rule:repair_split -->
