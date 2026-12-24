Use this prompt, the expanded shared rules, and the current context and response schema.

When the original lacks usable foreground transparency, extract the complete target as a binary mask. Save a same-size grayscale PNG with foreground 255 and background 0, or supply RGBA with correct alpha. Return the mask path and observations.
Preserve the original pixels and exclude any white background from the foreground. The harness fixes the normalized coordinates and IoU reference from this mask. Keep that reference fixed during assembly.
