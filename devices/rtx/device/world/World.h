/*
 * Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#pragma once

#include <helium/utility/TimeStamp.h>
#include "Instance.h"
#include "utility/HostDeviceArray.h"
// std
#include <vector>

namespace visrtx {

ptx_blob intersection_ptx();

struct World : public Object
{
  World(DeviceGlobalState *d);
  ~World() override;

  bool getProperty(const std::string_view &name,
      ANARIDataType type,
      void *ptr,
      uint64_t size,
      uint32_t flags) override;

  void commitParameters() override;
  void finalize() override;

  WorldGPUData gpuData() const;

  // For a caller with no build step's result in hand: one publishing a frame
  // or a property. It walks every surface of every instance.
  bool preparationFailed() const;
  void rebuildWorld();

 private:
  // The build steps that can fail return false when they did; rebuildWorld()
  // stops at the first. A failed BVH build or upload also sets
  // m_bvhBuildFailed, which is what preparationFailed() reports afterwards.
  template <typename... Arrays>
  bool uploadArrays(Arrays &...arrays);
  bool populateOptixInstances();
  bool rebuildBLASs();
  void buildInstanceGPUData();
  void buildInstanceSurfaceGPUData(size_t count);
  void buildInstanceVolumeGPUData(size_t count);
  bool buildInstanceLightGPUData();
  // Power-proportional Light Pick over the light instances buildInstanceLight-
  // GPUData laid out. Split from it because the Pick Power of an infinite light
  // is scaled by the scene radius, which is an OUTPUT of the TLAS build, while
  // the light instances are an INPUT to it (the proxy BLAS is instanced into
  // that TLAS). Only this half has to wait for the bounds.
  void buildLightPickCdf();
  // World bounds of the ILLUMINATED scene: geometry and volumes, with the
  // light-proxy instance excluded. See the definition for why this is a second
  // acceleration-structure build rather than a subtraction.
  bool buildIlluminatedBounds();
  // Builds the analytic area-light proxy records, their AABBs and their BLAS
  // (ADR 0009). Must run after buildInstanceLightGPUData: proxies reference
  // light-instance slots by index.
  bool buildLightProxies();
  // False when a geometry whose emitting area it asked for failed.
  bool synthesizeGeometryLights();
  size_t countGeometryLights(Group *group) const;

  helium::ChangeObserverPtr<ObjectArray> m_zeroSurfaceData;
  helium::ChangeObserverPtr<ObjectArray> m_zeroVolumeData;
  helium::ChangeObserverPtr<ObjectArray> m_zeroLightData;

  helium::ChangeObserverPtr<ObjectArray> m_instanceData;
  std::vector<Instance *> m_instances;

  helium::IntrusivePtr<Group> m_zeroGroup;
  helium::IntrusivePtr<Instance> m_zeroInstance;

  bool m_bvhBuildFailed{false};
  box3 m_worldBounds;
  box3 m_illuminatedBounds; // excludes light proxies

  struct ObjectUpdates
  {
    helium::TimeStamp lastTLASBuild{0};
    helium::TimeStamp lastBLASCheck{0};
  } m_objectUpdates;

  OptixTraversableHandle m_worldTraversable{};
  DeviceBuffer m_bvhWorld;
  HostDeviceArray<OptixInstance> m_optixInstances;

  HostDeviceArray<InstanceSurfaceGPUData> m_instanceSurfaceGPUData;
  HostDeviceArray<InstanceVolumeGPUData> m_instanceVolumeGPUData;
  HostDeviceArray<VolumeEmitterGPUData> m_volumeEmitters;
  bool m_hasUnregisteredVolumeEmitter{false};

  // Lights //

  HostDeviceArray<InstanceLightGPUData> m_instanceLightGPUData;
  HostDeviceArray<InstanceLightGPUData> m_instanceHdriLightGPUData;
  // The Light behind each m_instanceLightGPUData slot, parallel to it. Lets the
  // deferred Pick Power pass read each light's parameters without re-walking
  // the instance tree and re-deriving the slot order a second time.
  std::vector<Light *> m_lightInstanceObjects;

  // Analytic area-light proxies (ADR 0009): traceable stand-ins for the rect
  // and ring entries of m_instanceLightGPUData, in their own BLAS instanced
  // into the world TLAS behind a visibility mask. They are NOT surface
  // instances and add NO light-pick entries.
  HostDeviceArray<LightProxyGPUData> m_lightProxyGPUData;
  HostDeviceArray<OptixAabb> m_lightProxyAabbs;
  // OptixBuildInput takes the AABB buffer by POINTER, so the device address
  // must outlive the build call.
  CUdeviceptr m_lightProxyAabbsPtr{};
  DeviceBuffer m_bvhLightProxies;
  OptixTraversableHandle m_traversableLightProxies{};

  // Power-proportional Light Pick, rebuilt with the light instances.
  HostDeviceArray<double> m_lightPickCdf;
  // Per-slot discrete pick probability (power_i/total), parallel to
  // m_lightPickCdf.
  HostDeviceArray<float> m_lightPickDelta;
  float m_totalLightPower{0.f};
  float m_hdriPower{0.f};
  float m_sceneRadius{0.f};
};

template <typename... Arrays>
inline bool World::uploadArrays(Arrays &...arrays)
{
  if ((arrays.empty() && ...))
    return true;
  auto &state = *deviceState();
  const auto error = state.preparationStream.upload(arrays...);
  if (error == cudaSuccess)
    return true;
  m_bvhBuildFailed = true;
  reportMessage(ANARI_SEVERITY_ERROR,
      "world upload failed: %s",
      cudaGetErrorString(error));
  return false;
}

} // namespace visrtx

VISRTX_ANARI_TYPEFOR_SPECIALIZATION(visrtx::World *, ANARI_WORLD);
