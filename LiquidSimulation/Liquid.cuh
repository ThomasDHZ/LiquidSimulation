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
	float  Gravity = 9.81f;
	float  Radius = 64.0f;
	float  SmoothingRadius = 10.0f;
	float  CollisionDampening = 0.3f;
	float  TargetDensity = 0.0f;
	float  PressureMultiplier = 0.0f;
};

__device__ mat4  MatrixTRS(const vec3& pos, const vec3& rot, const vec3& scale);
__device__ float Cuda_DensityToPressure(FluidParticleSceneProperties* sceneProperties, float density);
__device__ float Cuda_FluidSmoothing(float radius, float dst);
__device__ float Cuda_FluidSmoothingDerivative(float radius, float distance);

__global__ void  Cuda_CreateFluidData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, uint width, uint height);
__global__ void  Cuda_CalculateVelocity(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime);
__global__ void  Cuda_CalculatePosition(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime);
__global__ void  Cuda_CalculatePressureForce(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime);
__global__ void  Cuda_CalculateDensity2d(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, uint width, uint height);
__global__ void  Cuda_CalculateCollision(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime);

PointVertex*	 CreateFluidData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, uint32 instanceCount);
void			 UpdateFluidInstanceData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, float deltaTime);