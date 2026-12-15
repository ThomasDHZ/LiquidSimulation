#pragma once
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "MemorySystem.h"
#include <cmath>
#include <cuda_runtime.h>
#include "CudaError.h"
#include <Vertex.h>
#include "VertexExtProperties.h"

struct FluidParticleSceneProperties
{
	float Gravity = 9.81f;
	float Radius = 64.0f;
	float CollisionDampening = 0.3f;
};

__device__ mat4 MatrixTRS(const vec3& pos, const vec3& rot, const vec3& scale);
__global__ void Cuda_CreateFluidData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, uint width, uint height);
__global__ void Cuda_UpdateFluidData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime);
PointVertex* CreateFluidData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, uint32 instanceCount);
void UpdateFluidInstanceData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, float deltaTime);