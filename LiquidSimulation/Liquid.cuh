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

namespace LiquidSimulator
{
	struct FluidParticleSceneProperties
	{
		float  Gravity = 0.0f;
		float  Radius = 64.0f;
		float  SmoothingRadius = 150.0f;
		float  CollisionDampening = 0.3f;
		float  TargetDensity = 2.75f;
		float  PressureMultiplier = 40.0f;
	};


	struct alignas(16) FluidCudaState
	{
		uint32						  InstanceCount = 0;
		uint32						  Width = 0;
		uint32						  Height = 0;
		uint32						  CellCount = 0;
		float						  CellSize = 0;
		float						  DeltaTime = 0.0f;
		LiquidVertex*				  CudaParticleList = nullptr;
		FluidParticleSceneProperties* CudaSceneProperties = nullptr;
		curandState*				  CudaStates = nullptr;
		uint32*						  CudaCellCounts = nullptr;
		uint32*						  CudaCellStartIndex = nullptr;
		uint32*						  CudaCellOffsets = nullptr;
		uint32*						  CudaParticleOrder = nullptr;
	};

	__device__ mat4  MatrixTRS(const vec3& pos, const vec3& rot, const vec3& scale);
	__device__ bool  Cuda_IsPrimeNumber(int number);
	__device__ int   Cuda_NextPrimeNumber(int number);
	__device__ uint  Cuda_CalcGridHash(ivec2 cell, uint cellCount);
	__device__ vec2  Cuda_RandomDirection(curandState* state);
	__device__ ivec2 Cuda_CellLookup(vec3 position, float cellSize);
	__device__ float Cuda_FluidSmoothing(float radius, float dst);
	__device__ float Cuda_FluidSmoothingDerivative(float radius, float distance);
	__device__ float Cuda_DensityToPressure(FluidParticleSceneProperties* sceneProperties, float density);
	__device__ float Cuda_CalculateSharedPressure(FluidParticleSceneProperties* sceneProperties, float density1, float density2);

	__global__ void  Cuda_Random(FluidCudaState* state, uint64 seed);
	__global__ void  Cuda_CreateFluidData(FluidCudaState* state);
	__global__ void  Cuda_CellCount(FluidCudaState* state);
	__global__ void  Cuda_SortParticles(FluidCudaState* state);
	__global__ void  Cuda_CalculateVelocity(FluidCudaState* state);
	__global__ void  Cuda_CalculatePosition(FluidCudaState* state);
	__global__ void  Cuda_CalculatePressureForce(FluidCudaState* state);
	__global__ void  Cuda_CalculateDensity2d(FluidCudaState* state);
	__global__ void  Cuda_CalculateCollision(FluidCudaState* state);

	void			 CudaStartUp(FluidCudaState* state, uint32 width, uint32 height);
	void			 CreateFluidData(FluidCudaState* state, uint32 width, uint32 height);
	void			 UpdateFluidInstanceData(FluidCudaState& state, FluidCudaState* gpuState, uint32 width, uint32 height);
}