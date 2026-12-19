#include "CudaSystem.h"
#include "FluidSimulation.h"
#include <glm/common.hpp>
#include <numbers>
#include <corecrt_math_defines.h>
#include "Liquid.cuh"
#include <random>
#include <cmath>

namespace LiquidSimulator
{
	__constant__ float Pi = 3.14159265f;

	mat4 MatrixTRS(const vec3& pos, const vec3& rot, const vec3& scale)
	{
		float cx = cosf(rot.x), sx = sinf(rot.x);
		float cy = cosf(rot.y), sy = sinf(rot.y);
		float cz = cosf(rot.z), sz = sinf(rot.z);

		mat4 m(1.0f);

		m[0][0] = cy * cz * scale.x;
		m[0][1] = cy * sz * scale.x;
		m[0][2] = -sy * scale.x;

		m[1][0] = (sx * sy * cz - cx * sz) * scale.y;
		m[1][1] = (sx * sy * sz + cx * cz) * scale.y;
		m[1][2] = sx * cy * scale.y;

		m[2][0] = (cx * sy * cz + sx * sz) * scale.z;
		m[2][1] = (cx * sy * sz - sx * cz) * scale.z;
		m[2][2] = cx * cy * scale.z;

		m[3] = vec4(pos, 1.0f);

		return m;
	}

	__device__ bool Cuda_IsPrimeNumber(int number)
	{
		if (number <= 1) return false;
		if (number <= 3) return true;
		if (number % 2 == 0 || number % 3 == 0) return false;

		int x = 5;
		while (x * x <= number)
		{
			if (number % x == 0 || number % (x + 2) == 0) return false;
			x += 6;
		}
		return true;
	}

	__device__ int Cuda_NextPrimeNumber(int number)
	{
		if (number < 2) return 2;

		int candidate = number + 1;
		if (candidate % 2 == 0) candidate += 1;
		while (!Cuda_IsPrimeNumber(candidate))
		{
			candidate += 2;
		}
		return candidate;
	}

	__device__ ivec3 Cuda_CellLookup(vec3 position, float cellSize)
	{
		return ivec3(static_cast<int>(floorf(position.x / cellSize)), static_cast<int>(floorf(position.y / cellSize)), static_cast<int>(floorf(position.z / cellSize)));
	}

	__global__ void Cuda_Random(FluidCudaState* gpuCudaState, uint64 seed)
	{
		int idx = blockIdx.x * blockDim.x + threadIdx.x;
		curand_init(seed, idx, 0, &gpuCudaState->CudaStates[idx]);
	}

	__device__ uint Cuda_CalcGridHash(ivec2 cell, uint cellCount)
	{
		uint x = static_cast<uint>(cell.x) % static_cast<uint>(sqrtf(static_cast<float>(cellCount)));
		uint y = static_cast<uint>(cell.y) % static_cast<uint>(sqrtf(static_cast<float>(cellCount)));
		uint dim = static_cast<uint>(sqrtf(static_cast<float>(cellCount)));
		return y * dim + x;
	}

	__device__ vec2 Cuda_RandomDirection(curandState* state)
	{
		float phi = curand_uniform(state) * 2.0f * 3.14159265f;
		return vec2(sinf(phi), cosf(phi));
	}

	__device__ float Cuda_DensityToPressure(FluidParticleSceneProperties* sceneProperties, float density)
	{
		float densityError = density - sceneProperties->TargetDensity;
		return densityError * sceneProperties->PressureMultiplier;
	}

	__device__ float Cuda_CalculateSharedPressure(FluidParticleSceneProperties* sceneProperties, float density1, float density2)
	{
		float pressure1 = Cuda_DensityToPressure(sceneProperties, density1);
		float pressure2 = Cuda_DensityToPressure(sceneProperties, density2);
		return (pressure1 + pressure2) / 2;
	}

	__device__ float Cuda_FluidSmoothing(float radius, float distance)
	{
		if (distance >= radius) return 0;

		float volume = (Pi * pow(radius, 4)) / 6;
		return(radius - distance) * (radius - distance) / volume;
	}

	float Cuda_FluidSmoothingDerivative(float radius, float distance)
	{
		if (distance >= radius) return 0.0f;

		float scale = 12.0f / (pow(radius, 4) * Pi);
		return(distance - radius) * scale;
	}

	__global__ void Cuda_CalculateVelocity(FluidCudaState* state)
	{
		const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
		const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
		if (tx >= state->Width || ty >= state->Height) return;

		const float metersToPixels = 100.0f;
		const float gravity = state->CudaSceneProperties->Gravity * metersToPixels;

		uint idx = ty * state->Width + tx;
		LiquidVertex fluidParticleProperties = state->CudaParticleList[idx];
		//fluidParticleProperties.Velocity.y -= gravity * deltaTime;
		state->CudaParticleList[idx] = fluidParticleProperties;
	}

	__global__ void  Cuda_CalculatePosition(FluidCudaState* state)
	{
		const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
		const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
		if (tx >= state->Width || ty >= state->Height) return;

		uint idx = ty * state->Width + tx;
		LiquidVertex fluidParticle = state->CudaParticleList[idx];
		fluidParticle.Position.x += fluidParticle.Velocity.x * state->DeltaTime;
		fluidParticle.Position.y += fluidParticle.Velocity.y * state->DeltaTime;
		fluidParticle.Position.z += fluidParticle.Velocity.z * state->DeltaTime;
		state->CudaParticleList[idx] = fluidParticle;
	}

	__global__ void Cuda_CalculatePressureForce(FluidCudaState* state)
	{
		const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
		const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
		if (tx >= state->Width || ty >= state->Height) return;

		uint index = ty * state->Width + tx;
		LiquidVertex self = state->CudaParticleList[index];
		const float mass = 1.0f;
		const uint count = state->Width * state->Height;

		vec2 pressureForce = vec2(0.0f);
		vec2 samplePoint = vec2(self.Position);
		for (uint x = 0; x < count; ++x)
		{
			if (x == index) continue;

			vec2 otherPos = vec2(state->CudaParticleList[x].Position);
			vec2 offset = otherPos - samplePoint;
			float dist = glm::length(offset);
			if (dist < 0.0001f) continue;

			vec2 dir = dist == 0 ? Cuda_RandomDirection(state->CudaStates) : offset / dist;
			float slope = Cuda_FluidSmoothingDerivative(state->CudaSceneProperties->SmoothingRadius, dist);
			float density = state->CudaParticleList[x].Density;
			if (density <= 0.0f) continue;

			float pressure = Cuda_CalculateSharedPressure(state->CudaSceneProperties, density, self.Density);
			pressureForce += pressure * dir * slope * mass / density;
		}

		vec2 pressureAccelertation = pressureForce / self.Density;
		self.Velocity.x += pressureAccelertation.x * state->DeltaTime;
		self.Velocity.y += pressureAccelertation.y * state->DeltaTime;
		state->CudaParticleList[index] = self;
	}

	__global__ void Cuda_CalculateDensity2d(FluidCudaState* state)
	{
		const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
		const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
		if (tx >= state->Width || ty >= state->Height) return;

		const float mass = 1.0f;
		uint index = ty * state->Width + tx;
		LiquidVertex fluidParticle = state->CudaParticleList[index];

		const uint count = state->Width * state->Height;
		fluidParticle.Density = 0.0f;
		vec2 samplePoint = vec2(fluidParticle.Position.x, fluidParticle.Position.y);
		for (uint x = 0; x < count; ++x)
		{
			float distance = glm::length(vec2(state->CudaParticleList[x].Position.x, state->CudaParticleList[x].Position.y) - samplePoint);
			float influence = Cuda_FluidSmoothing(state->CudaSceneProperties->SmoothingRadius, distance);
			fluidParticle.Density += mass * influence;
		}
		state->CudaParticleList[index] = fluidParticle;
	}

	__global__ void Cuda_CreateFluidData(FluidCudaState* state)
	{
		const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
		const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
		if (tx >= state->Width || ty >= state->Height) return;

		uint idx = ty * state->Width + tx;
		curandState localState = state->CudaStates[idx];

		float jitter = 400.0f;
		float rx = (curand_uniform(&localState) - 0.5f) * 2.0f * jitter;
		float ry = (curand_uniform(&localState) - 0.5f) * 2.0f * jitter;

		state->CudaParticleList[idx] = LiquidVertex
		{
			.Position = vec3(tx * 80.0f + rx + 200.0f,
							 ty * 80.0f + ry + 200.0f,
							 0.0f),
			.Radius = 32.0f,
			.Color = vec4(0.0f, 0.0f, 0.0f, 0.5f),
			.Velocity = vec3(0.0f),
			.Density = 0.0f,
			.Force = vec3(0.0f),
			.Pressure = 0.0f
		};
	}

	__global__ void Cuda_CellCount(FluidCudaState* state)
	{
		const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
		const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
		if (tx >= state->Width || ty >= state->Height) return;

		uint idx = ty * state->Width + tx;
		ivec2 cell = Cuda_CellLookup(state->CudaParticleList[idx].Position, state->CellSize);
		uint hash = Cuda_CalcGridHash(cell, state->CellCount);
		atomicAdd(&state->CudaCellCounts[hash], 1);
	}

	__global__ void Cuda_SortParticles(FluidCudaState* state)
	{
		const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
		const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
		if (tx >= state->Width || ty >= state->Height) return;

		uint idx = ty * state->Width + tx;
		ivec2 cell = Cuda_CellLookup(state->CudaParticleList[idx].Position, state->CellSize);
		uint hash = Cuda_CalcGridHash(cell, state->CellCount);
		uint slot = atomicAdd(&state->CudaCellCounts[hash], 1);
		state->CudaParticleOrder[state->CudaCellStartIndex[hash] + slot] = idx;
	}

	__global__ void Cuda_BuildCellStart(FluidCudaState* state)
	{
		if (threadIdx.x != 0 || blockIdx.x != 0) return;

		uint sum = 0;
		for (uint i = 0; i < state->CellCount; ++i)
		{
			state->CudaCellStartIndex[i] = sum;
			sum += state->CudaCellCounts[i];
		}
	}

	__global__ void Cuda_UpdateSpacialLookUp()
	{

	}

	__global__ void Cuda_CalculateCollision(FluidCudaState* state)
	{
		const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
		const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
		if (tx >= state->Width || ty >= state->Height) return;

		uint idx = ty * state->Width + tx;
		LiquidVertex fluidParticle = state->CudaParticleList[idx];
		const float halfBounds = state->CudaSceneProperties->Radius * 0.5f;
		if (fluidParticle.Position.x < halfBounds)
		{
			fluidParticle.Position.x = halfBounds;
			fluidParticle.Velocity.x *= -state->CudaSceneProperties->CollisionDampening;
		}
		if (fluidParticle.Position.x > 3840.0f - halfBounds)
		{
			fluidParticle.Position.x = 3840.0f - halfBounds;
			fluidParticle.Velocity.x *= -state->CudaSceneProperties->CollisionDampening;
		}
		if (fluidParticle.Position.y < halfBounds)
		{
			fluidParticle.Position.y = halfBounds;
			fluidParticle.Velocity.y *= -state->CudaSceneProperties->CollisionDampening;
		}
		if (fluidParticle.Position.y > 2160.0f - halfBounds)
		{
			fluidParticle.Position.y = 2160.0f - halfBounds;
			fluidParticle.Velocity.y *= -state->CudaSceneProperties->CollisionDampening;
		}
		state->CudaParticleList[idx] = fluidParticle;
	}

	void CudaStartUp(FluidCudaState* state, uint32 width, uint32 height)
	{
		dim3 blockSize(16, 16, 1);
		dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y, 1);

		std::mt19937_64 seed(std::random_device{}());
		Cuda_Random << <gridSize, blockSize >> > (state, seed.default_seed);
		CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
		CUDA_THROW_IF_FAIL(cudaGetLastError());
	}

	void CreateFluidData(FluidCudaState* state, uint32 width, uint32 height)
	{
		dim3 blockSize(16, 16, 1);
		dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y, 1);
		Cuda_CreateFluidData << <gridSize, blockSize >> > (state);
		CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
		CUDA_THROW_IF_FAIL(cudaGetLastError());
	}

	void UpdateFluidInstanceData(FluidCudaState* state, uint32 width, uint32 height)
	{
		dim3 blockSize(16, 16, 1);
		dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y, 1);
		Cuda_UpdateSpacialLookUp<<<gridSize, blockSize>>>();
		Cuda_CellCount<<<gridSize, blockSize>>>(state);
		Cuda_BuildCellStart<<<1, 1 >>>(state);
		Cuda_SortParticles <<<gridSize, blockSize>>>(state);

		Cuda_CalculateDensity2d<<<gridSize, blockSize>>>(state);
		Cuda_CalculatePressureForce<<<gridSize, blockSize>>>(state);
		Cuda_CalculateVelocity<<<gridSize, blockSize>>>(state);
		Cuda_CalculatePosition<<<gridSize, blockSize>>>(state);
		Cuda_CalculateCollision<<<gridSize, blockSize>>>(state);
		CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
		CUDA_THROW_IF_FAIL(cudaGetLastError());
	}
}