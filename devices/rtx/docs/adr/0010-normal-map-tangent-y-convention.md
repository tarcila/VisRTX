# Fallback normal-map tangent frames follow the sampled UV chart

ANARI specifies that `normal` and `clearcoatNormal` samplers return tangent-space
normals, but does not specify the direction of tangent-space +Y. On RTX triangle
and quad hits without authored tangents, VisRTX approximates the frame from
local surface and texture-coordinate derivatives, with T following +dP/du
and B oriented toward +dP/dv. Native PBR image2D normal samplers use their own
input attribute and linear input transform. Each MDL texture space follows its
corresponding raw attribute; these frames do not account for arbitrary texture
coordinate remapping inside MDL graphs. Missing or degenerate charts fall back
to an orthonormal basis. Authored tangents remain authoritative, with the supplied
handedness in B = w · cross(N, T).

## Considered Options

- **Generate and store smooth tangents ahead of time.** This used to give
  VisRTX a frame for attribute0, but needed mesh-wide preprocessing and storage,
  even without a normal map. It also could not follow other UV charts.
- **Use only a normal-based frame.** This avoids preprocessing but disregards
  rotated or mirrored texture coordinates even when valid UVs are present.

## Consequences

- Without authored tangents, the local approximation is not MikkTSpace and
  does not smooth frames across faces. Assets baked with a specific tangent
  convention, including glTF assets, should supply matching authored tangents.
- With v = 0 at image row 0, +dP/dv points down the image. A normal map authored
  with the opposite +Y convention needs matching authored tangents or a green
  channel flip when using the fallback.
