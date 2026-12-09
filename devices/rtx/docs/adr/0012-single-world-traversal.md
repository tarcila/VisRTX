# Single world traversal

**Supersedes [ADR 0004](0004-separate-surface-and-volume-tlas.md).**

Publish one OptiX world TLAS referencing the existing surface, volume and
analytic light-proxy GAS. Distinct hit semantics require distinct queries and
programs, not distinct world handles. Keeping one world avoids maintaining a
second, renderer-specific view when a query needs more than one class of hit.
This change does not itself combine traces or change a renderer's estimator.

- Legacy surface rays select geometry, adding visible proxies for eligible
  camera rays and both proxy classes for eligible continuation rays. Geometry
  occlusion rays never select proxies. Legacy volume rays select volumes only.
  The proxy GAS carries both proxy bits; the intersector still resolves the
  individual light's visibility. See [ADR 0009](0009-analytic-area-lights-intersectable-proxy.md).
- Each renderer's SBT has a row per ray type. The instance offset selects the
  triangle, curve, custom surface, volume or proxy hit program. The GAS input
  index selects a binding in the instance's typed table, not an SBT row.
  OptiX instance IDs index those tables independently of TLAS record order.
- A volume occurrence is a committed logical placement (instance and transform
  ordinal) paired with the original group binding slot. Duplicate bindings of
  one volume and transformed placements sharing a GAS are distinct; multiple
  hits from one binding are not. Public picking IDs and registry indices are
  not occurrence identities.
- Either content class can invalidate the shared top level. Changing group
  membership need not rebuild an unchanged GAS of the other class. Renderer
  switches reuse the world. A failed preparation must not launch a frame using
  partially updated records; an empty world publishes a null handle.
- Public world bounds include proxies. Light-pick power uses the illuminated
  extent (surfaces and volumes only). With proxies, measure the non-proxy
  prefix with a temporary bounds-only build; its handle is never published or
  traced. Without proxies the world bounds already give that extent.

The appearance marcher uses clipped occurrence unions from this same TLAS.
When several contribute, it merges their independent sampling boundaries
and integrates their coefficients over the shared spans. If the inline list
overflows, it replays the complete ordered occurrence queries rather than
using the partial list, dropping placements or changing the sampling rule.
This bounds per-ray storage, not the number of media. Replay can cost many
more traces than the inline path.

One TLAS does not imply one trace per ray or a guaranteed speedup: updates to
either class now rebuild the same top level. Frame time, update time and storage
are separate costs to measure.
