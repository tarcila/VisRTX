// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "evalMaterialParameters.h"
#include "samplingMath.h"

namespace visrtx {

struct TangentFrame
{
  vec3 t;
  vec3 b;
};

// The cut is just for intersection. Use the same bilinear (u,v) patch as
// attribute sampling so the derivatives do not jump across the quad diagonal.
template <typename T>
VISRTX_DEVICE void quadDerivatives(const T &v0,
    const T &v1,
    const T &v2,
    const T &v3,
    const vec2 &uv,
    T &du,
    T &dv)
{
  du = (1.f - uv.y) * (v3 - v2) + uv.y * (v0 - v1);
  dv = (1.f - uv.x) * (v1 - v2) + uv.x * (v0 - v3);
}

VISRTX_DEVICE TangentFrame resolveTangentFrame(const SurfaceHit &hit,
    const ResolvedAttribute &attribute,
    const mat4 &inTransform)
{
  if (!hit.deriveTangentFrame)
    return {hit.tU, hit.tV};

  const float n2 = dot(hit.Ns, hit.Ns);
  const vec3 n = isfinite(n2) && n2 > 0.f ? hit.Ns : hit.Ng;
  const mat3 basis = computeOrthonormalBasis(n);
  const TangentFrame fallback{basis[0], basis[1]};
  if (attribute.source != AttributeSource::FACE_VARYING
      && attribute.source != AttributeSource::VERTEX)
    return fallback;

  const auto &g = *hit.geometry;
  const auto &a = *attribute.array;
  if (!a.data || a.numChannels < 2)
    return fallback;

  const auto attributeID = static_cast<uint8_t>(attribute.attribute);
  vec3 dp0, dp1;
  vec4 da0, da1;
  if (g.type == GeometryType::TRIANGLE) {
    const uvec3 idx = decodeTriangleAttributeIndices(g, attributeID, hit);
    const uvec3 st = attribute.source == AttributeSource::FACE_VARYING
        ? 3 * hit.primID + uvec3(0, 1, 2)
        : idx;
    if (st.x >= a.size || st.y >= a.size || st.z >= a.size)
      return fallback;
    const vec4 a0 = getAttributeValue(a, st.x, *attribute.constant);
    da0 = getAttributeValue(a, st.y, *attribute.constant) - a0;
    da1 = getAttributeValue(a, st.z, *attribute.constant) - a0;
    const auto *p = g.tri.vertices;
    dp0 = p[idx.y] - p[idx.x];
    dp1 = p[idx.z] - p[idx.x];
  } else {
    const uvec4 idx = decodeQuadAttributeIndices(g, attributeID, hit.primID);
    if (idx.x >= a.size || idx.y >= a.size || idx.z >= a.size
        || idx.w >= a.size)
      return fallback;
    const vec2 uv = quadAttributeUV(hit);
    quadDerivatives(getAttributeValue(a, idx.x, *attribute.constant),
        getAttributeValue(a, idx.y, *attribute.constant),
        getAttributeValue(a, idx.w, *attribute.constant),
        getAttributeValue(a, idx.z, *attribute.constant),
        uv,
        da0,
        da1);
    const auto *p = g.quad.vertices;
    quadDerivatives(p[idx.x], p[idx.y], p[idx.w], p[idx.z], uv, dp0, dp1);
  }

  // Apply only the linear part to the differences. The fourth attribute
  // component can itself vary, so all four columns can contribute to XY.
  vec2 dq0(inTransform * da0);
  vec2 dq1(inTransform * da1);
  if (!isfinite(dq0.x) || !isfinite(dq0.y) || !isfinite(dq1.x)
      || !isfinite(dq1.y))
    return fallback;
  const float scale = fmaxf(
      fmaxf(fabsf(dq0.x), fabsf(dq0.y)), fmaxf(fabsf(dq1.x), fabsf(dq1.y)));
  if (!(scale > 0.f))
    return fallback;
  dq0 /= scale;
  dq1 /= scale;
  const float det = dq0.x * dq1.y - dq0.y * dq1.x;
  if (!(det * det > 1e-12f * dot(dq0, dq0) * dot(dq1, dq1)))
    return fallback;

  const auto &xfm = hit.instance->objectToWorld;
  dp0 = xfmVec(xfm, dp0);
  dp1 = xfmVec(xfm, dp1);
  // Only the direction matters; avoid dividing by the Jacobian determinant.
  const float sign = copysignf(1.f, det);
  const vec3 dPdu = sign * (dq1.y * dp0 - dq0.y * dp1);
  const vec3 dPdv = sign * (dq0.x * dp1 - dq1.x * dp0);
  const vec3 projectedT = dPdu - dot(dPdu, n) * n;
  const float t2 = dot(projectedT, projectedT);
  if (!isfinite(t2) || !(t2 > 1e-12f * dot(dPdu, dPdu)))
    return fallback;
  const vec3 t = projectedT * rsqrtf(t2);
  const vec3 b = cross(n, t);
  const float orientation = dot(b, dPdv);
  if (!isfinite(orientation)
      || !(orientation * orientation > 1e-12f * dot(dPdv, dPdv)))
    return fallback;
  return {t, copysignf(1.f, orientation) * b};
}

} // namespace visrtx
