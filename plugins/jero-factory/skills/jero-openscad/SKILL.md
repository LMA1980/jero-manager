---
name: jero-openscad
description: "Synthesize, verify printability (DFM), diff STL revisions, and nest parametric OpenSCAD assemblies via the isolated cad_openscad MCP tool."
---

# Parametric OpenSCAD & DFM Workflow (`cad_openscad`)

Use `cad_openscad` inside `jero-factory_mcp` for reproducible, zero-network parametric CAD iteration.

## Workflow

1. **Synthesize Immutable Revision (`operation: "synthesize"`)**:
   - Pass `revision_id` (`"v01"`, `"v02"`, ...), `scad_source` (or `scad_path` / `prompt`), optional `parent_revision_id` + `parent_source_sha256`, and optional `material` (`"pla"`, `"petg"`, `"abs"`, `"tpu"`).
   - Never use `include`, `use`, `import`, or `surface` directives targeting host paths; the CAD route rejects unsafe directives fail-closed.
   - Any OpenSCAD `ERROR:` or `WARNING:` compiler diagnostic fails closed (`HTTP 422`).
2. **Verify DFM Printability (`operation: "verify_dfm"`)**:
   - Validate manifold watertightness, minimum wall thickness, overhang histogram, and articulated hinge clearance checks with explicit `material`, `nozzle_mm`, and `layer_height_mm`.
3. **Volumetric Revision Diff (`operation: "diff"`)**:
   - Compare baseline and candidate meshes using `CadDiffRequest` payload (`voxel_pitch_mm`).
4. **Build-Plate Nesting (`operation: "nest"`)**:
   - Pack multiple parts onto print beds with overlap verification and FDM print estimates (`CadNestRequest`).

Always treat previously returned revisions (`v01`, `v02`, ...) as immutable and increment to a new `revision_id` for every subsequent change.
