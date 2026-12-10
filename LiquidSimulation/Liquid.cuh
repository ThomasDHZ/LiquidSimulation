#pragma once
#include "MemorySystem.h"
#include <cmath>
#include <cuda_runtime.h>
#include "CudaError.h"
#include <Vertex.h>

__device__ mat4 MatrixTRS(const vec3& pos, const vec3& rot, const vec3& scale);
__global__ void Cuda_CreateFluidData(PointVertex* fluidCellList, uint width, uint height);
__global__ void Cuda_UpdateFluidData(const PointVertex* fluidParticleList, PointVertex* fluidParticleInstanceList, uint width, uint height);
PointVertex* CreateFluidData(uint32 instanceCount);
void UpdateFluidInstanceData(PointVertex* fluidParticaGpulListPtr, PointVertex* fluidParticleInstanceListPtr);