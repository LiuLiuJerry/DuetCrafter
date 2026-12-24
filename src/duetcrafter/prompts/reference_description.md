Use this prompt, the expanded shared rules, and the current context and response schema.

Inspect the attached original before whole-object multiview generation. Use the brief to scope a detailed, specific description grounded in what the image shows. This task returns text alone.

Describe visible proportions, silhouette, face, hair, expression, head and body directions, colors, materials, ornamentation, clothing layers, pose and joint bends, wrist and finger grip, object count and direction, attachment, occlusion, and depth order. Describe each visible garment and accessory on each subject from the inside out, including partly exposed layers, their edges, fastenings and points of support. Describe nonhuman subjects in terms of their actual structure.

Distinguish image left and right from the character’s own sides. Identify which hand holds each object, its grip and hand position, where the object points relative to the hand and body, and which parts touch or attach. Mark uncertain relationships and hidden backs or connections as conservative inferences. Keep the description grounded in the original. Camera settings, decomposition, redesign, and image editing belong outside this task.

First select the subject’s front, then identify the viewing direction of the original. Include the following four items separately in description.
- Front reference. Choose a common front based on structure and function. Use the torso for a person, direction of travel for an animal, primary use surface for an object, or main entrance, circulation, and layout for a building or scene.
- Evidence. Cite the visible structure and connections supporting the front. Multiple entrances or differing component orientations can still support a workable common front. Use the original overall viewing direction as a conventional front only when both structure and function provide insufficient evidence, and explain the gap.
- Original viewing direction. Record this independently of the front. When the original shows the chosen front and a side, identify it as an oblique view. A change of viewing direction must preserve pose, accessory orientation, and layout.
- Orientation markers. Define the subject’s own left and right using the chosen front. List traceable asymmetric features, fixed attachments, and supported near-side, far-side, or occlusion expectations. Record uncertainty explicitly. Preserve the relative orientation of entrances and local facades.

Use the same front for all four views. If the original viewing direction defines the conventional front, preserve it throughout. Note any existing ground, base, and scene components for later preservation.

Return the complete description and unchanged source_fingerprint. The harness then issues reference_views and provides the original image and full description to the image-generation step.
