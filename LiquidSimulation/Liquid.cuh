#pragma once
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "MemorySystem.h"
#include <cmath>
#include <cuda_runtime.h>
#include "CudaError.h"
#include <Vertex.h>
#include "RegisterVertexLayout.h"
#include <curand_kernel.h>

struct FluidParticleSceneProperties
{
	float  Gravity = 0.0f;
	float  Radius = 64.0f;
	float  SmoothingRadius = 150.0f;
	float  CollisionDampening = 0.3f;
	float  TargetDensity = 2.75f;
	float  PressureMultiplier = 40.0f;
};

__device__ mat4  MatrixTRS(const vec3& pos, const vec3& rot, const vec3& scale);
__device__ bool  Cuda_IsPrimeNumber(int number);
__device__ int   Cuda_NextPrimeNumber(int number);

__device__ uint  Cuda_CoordsToHash(float cellSize, vec3 vertexPosition, uint width, uint height);
__device__ vec2  Cuda_RandomDirection(curandState* state);
__device__ ivec3 Cuda_CellLookup(vec3 position, float cellSize);
__device__ float Cuda_DensityToPressure(FluidParticleSceneProperties* sceneProperties, float density);
__device__ float Cuda_FluidSmoothing(float radius, float dst);
__device__ float Cuda_FluidSmoothingDerivative(float radius, float distance);
__device__ float Cuda_CalculateSharedPressure(FluidParticleSceneProperties* sceneProperties, float density1, float density2);

__global__ void  Cuda_Random(curandState* states, uint64 seed);
__global__ void  Cuda_CreateFluidData(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, curandState* states, uint width, uint height);
__global__ void  Cuda_CellCount(LiquidVertex* liquidVertexList, uint32* cellCountList, uint32 cellSize, uint width, uint height);
__global__ void  Cuda_UpdateSpacialLookUp();
__global__ void  Cuda_CalculateVelocity(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime);
__global__ void  Cuda_CalculatePosition(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime);
__global__ void  Cuda_CalculatePressureForce(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, curandState* state, uint width, uint height, float deltaTime);
__global__ void  Cuda_CalculateDensity2d(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, uint width, uint height);
__global__ void  Cuda_CalculateCollision(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime);

void			 CudaStartUp(curandState* states, FluidParticleSceneProperties* sceneProperties, float systemTime);
LiquidVertex*	 CreateFluidData(LiquidVertex* fluidParticleInstanceListPtr, FluidParticleSceneProperties* sceneProperties, curandState* states, uint32 instanceCount);
void			 UpdateFluidInstanceData(LiquidVertex* fluidParticleInstanceListPtr, FluidParticleSceneProperties* sceneProperties, curandState* cuda_states, float deltaTime, float systemTime);