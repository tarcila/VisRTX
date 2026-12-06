# World

Maintains the acceleration structures that make committed scene content
traceable: bottom-level structures and one world TLAS for surfaces, volumes,
and light proxies. Also assembles the per-instance light
list renderers sample, including lights synthesized from emissive surfaces.

## Language

**BLAS**:
Bottom-level acceleration structure built over one geometry's primitives.

**TLAS**:
Top-level acceleration structure over Instances. Rays trace the same world
handle; visibility masks select which instance classes a query can visit.

**Instance**:
A transformed placement of a group's content in a TLAS.
_Avoid_: OptixInstance (its encoding, not the concept)

**Traversable**:
The handle a kernel traces rays against; the output of a TLAS or BLAS build.

**Rebuild**:
Reconstructing acceleration structures after committed scene content changes.
Triggered lazily, before the next launch that needs them.

**Interval**:
A ray segment inside a volume, bounded by its entry and exit points. Volume
queries for appearance marching and shadow attenuation use intervals. For
Quality camera and continuation rays, a volume instead reports a sampled
collision point that competes with surfaces and eligible light proxies. See
[ADR 0012](../../docs/adr/0012-single-world-traversal.md).

**Emissive Surface**:
A surface whose material's emission is not provably zero. Determined at
commit time from the material alone, never from rendering.

**Geometry Light**:
A light-registry entry synthesized from an Emissive Surface rather than
authored as an ANARI light object. Instanced and sampled exactly like lights
authored via the API. "Synthesize" names the act of generating one.
_Avoid_: area light (ambiguous with the Rect/Ring/Sphere analytic lights),
emitter, synthesized light (the origin is the verb, not the noun), mesh
light (covers sphere/cone geometries too)
