// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "Volume.h"
#include "material/MDL.h"
#include "spatial_field/SpatialField.h"

namespace visrtx {
struct MDLVolume : Volume
{
  MDLVolume(DeviceGlobalState *d);
  void commitParameters() override;
  void finalize() override;
  bool isValid() const override;
  bool emitterBounds(box3 &bounds) const override;

 private:
  VolumeGPUData gpuData() const override;
  const char *validationError() const;
  helium::ChangeObserverPtr<Material> m_material;
  helium::ChangeObserverPtr<SpatialField> m_field;
  std::string m_fieldName;
  box3 m_extent{};
  box3 m_publishedBounds{};
  bool m_publishedValid{false};
  bool m_publishedEmitter{false};
  float m_stepSize{};
  float m_majorant{0.f};
  std::string m_error;
};
} // namespace visrtx
