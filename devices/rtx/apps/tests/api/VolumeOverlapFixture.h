// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <anari/anari_cpp/ext/std.h>
#include <initializer_list>
#include "RendererFogSupport.h"

namespace visrtx::fogtest {

inline anari::Volume slab(anari::Device d, Vec3 color, float alpha, unsigned id)
{
  constexpr int nz = 65;
  auto a = anari::newArray3D(d, ANARI_FLOAT32, 2, 2, nz);
  {
    ArrayMapping<float> m(d, a);
    for (int i = 0; i < 4 * nz; ++i)
      m.data()[i] = float(i / 4) / (nz - 1);
  }
  auto f = anari::newObject<anari::SpatialField>(d, "structuredRegular");
  anari::setAndReleaseParameter(d, f, "data", a);
  anari::setParameter(d, f, "origin", Vec3{-1, -1, 0});
  anari::setParameter(d, f, "spacing", Vec3{2, 2, 1.f / (nz - 1)});
  anari::commitParameters(d, f);
  auto v = anari::newObject<anari::Volume>(d, "transferFunction1D");
  anari::setAndReleaseParameter(d, v, "value", f);
  anari::setParameter(d, v, "color", color);
  anari::setParameter(d, v, "opacity", alpha);
  anari::setParameter(d, v, "id", id);
  anari::commitParameters(d, v);
  return v;
}

inline void transform(
    anari::Device d, anari::Instance i, float x, float z, float length)
{
  const float m[] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, length, 0, x, 0, z, 1};
  anari::setParameter(d, i, "transform", ANARI_FLOAT32_MAT4, m);
  anari::commitParameters(d, i);
}

inline anari::Instance place(anari::Device d,
    std::initializer_list<anari::Volume> slots,
    float entry,
    float length,
    unsigned id)
{
  auto g = anari::newObject<anari::Group>(d);
  anari::setParameterArray1D(d, g, "volume", slots.begin(), slots.size());
  anari::commitParameters(d, g);
  auto i = anari::newObject<anari::Instance>(d, "transform");
  anari::setAndReleaseParameter(d, i, "group", g);
  anari::setParameter(d, i, "id", id);
  transform(d, i, 0, entry, length);
  return i;
}

inline anari::Surface plane(anari::Device d, float opacity)
{
  auto g = anari::newObject<anari::Geometry>(d, "quad");
  const Vec3 positions[] = {
      {-1, -1, 1.5f}, {-1, 1, 1.5f}, {1, 1, 1.5f}, {1, -1, 1.5f}};
  anari::setParameterArray1D(d, g, "vertex.position", positions, 4);
  anari::commitParameters(d, g);
  auto m = anari::newObject<anari::Material>(d, "matte");
  anari::setParameter(d, m, "color", Vec3{});
  anari::setParameter(d, m, "opacity", opacity);
  anari::commitParameters(d, m);
  auto s = anari::newObject<anari::Surface>(d);
  anari::setAndReleaseParameter(d, s, "geometry", g);
  anari::setAndReleaseParameter(d, s, "material", m);
  anari::commitParameters(d, s);
  return s;
}

} // namespace visrtx::fogtest
