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

	__device__ ivec2 Cuda_CellLookup(vec3 position, float cellSize)
	{
		return ivec2(static_cast<int>(floorf(position.x / cellSize)), static_cast<int>(floorf(position.y / cellSize)));
	}

	__global__ void Cuda_Random(FluidCudaState* gpuCudaState, uint64 seed)
	{
		int idx = blockIdx.x * blockDim.x + threadIdx.x;
		curand_init(seed, idx, 0, &gpuCudaState->CudaStates[idx]);
	}

	__device__ uint Cuda_CalcGridHash(ivec2 cell, uint cellCount)
	{
		const uint p1 = 73856093u;
		const uint p2 = 19349663u;
		uint hx = static_cast<uint>(cell.x) * p1;
		uint hy = static_cast<uint>(cell.y) * p2;
		return (hx ^ hy) % cellCount;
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

	__device__ float Cuda_FluidSmoothingDerivative(float radius, float distance)
	{
		if (distance >= radius) return 0.0f;
		float scale = 12.0f / (powf(radius, 4) * Pi);
		return (distance - radius) * scale;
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

	__global__ void Cuda_BuildCellStart(FluidCudaState* state)
	{
		if (threadIdx.x != 0 || blockIdx.x != 0) return;

		uint sum = 0;
		for (uint x = 0; x < state->CellCount; ++x)
		{
			state->CudaCellStartIndex[x] = sum;
			sum += state->CudaCellCounts[x];
		}
	}
	
	__global__ void Cuda_SortParticles(FluidCudaState* state)
	{
		const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
		const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
		if (tx >= state->Width || ty >= state->Height) return;

		uint idx = ty * state->Width + tx;
		ivec2 cell = Cuda_CellLookup(state->CudaParticleList[idx].Position, state->CellSize);
		uint hash = Cuda_CalcGridHash(cell, state->CellCount);

		// Use the dedicated offsets array – do NOT touch CudaCellCounts
		uint slot = atomicAdd(&state->CudaCellOffsets[hash], 1);
		uint dest = state->CudaCellStartIndex[hash] + slot;

		// Safety (remove later once stable)
		if (dest < state->InstanceCount)
			state->CudaParticleOrder[dest] = idx;
	}

	__global__ void Cuda_CalculateDensity2d(FluidCudaState* state)
	{
		const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
		const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
		if (tx >= state->Width || ty >= state->Height) return;

		const uint index = ty * state->Width + tx;
		const uint particleCount = state->InstanceCount;
		const vec3 pos = state->CudaParticleList[index].Position;
		const ivec2 cell = Cuda_CellLookup(pos, state->CellSize);

		float density = 0.0f;
		const float mass = 1.0f;

		for (int y = -1; y <= 1; ++y)
			for (int x = -1; x <= 1; ++x)
			{
				ivec2 ncell = cell + ivec2(x, y);
				uint nhash = Cuda_CalcGridHash(ncell, state->CellCount);
				if (nhash >= state->CellCount) continue;

				uint start = state->CudaCellStartIndex[nhash];
				uint count = state->CudaCellCounts[nhash];
				if (start >= particleCount) continue;

				uint end = start + count;
				if (end > particleCount) end = particleCount;

				for (uint z = start; z < end; ++z)
				{
					uint pid = state->CudaParticleOrder[z];
					if (pid >= particleCount) continue;

					const vec3 otherPos = state->CudaParticleList[pid].Position;
					vec3 d = vec3(otherPos.x - pos.x, otherPos.y - pos.y, otherPos.z - pos.z);
					float dist = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
					density += mass * Cuda_FluidSmoothing(state->CudaSceneProperties->SmoothingRadius, dist);
				}
			}
		state->CudaParticleList[index].Density = density;
	}

	__global__ void Cuda_CalculatePressureForce(FluidCudaState* state)
	{
		const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
		const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
		if (tx >= state->Width || ty >= state->Height) return;

		const uint index = ty * state->Width + tx;
		const uint particleCount = state->InstanceCount;
		LiquidVertex self = state->CudaParticleList[index];
		const float mass = 1.0f;
		vec2 samplePoint = vec2(self.Position.x, self.Position.y);
		ivec2 cell = Cuda_CellLookup(self.Position, state->CellSize);

		vec2 pressureForce = vec2(0.0f);

		for (int cy = -1; cy <= 1; ++cy)
			for (int cx = -1; cx <= 1; ++cx)
			{
				ivec2 ncell = cell + ivec2(cx, cy);
				uint cellIndex = Cuda_CalcGridHash(ncell, state->CellCount);
				if (cellIndex >= state->CellCount) continue;

				uint start = state->CudaCellStartIndex[cellIndex];
				uint count = state->CudaCellCounts[cellIndex];
				if (start >= particleCount) continue;

				uint end = start + count;
				if (end > particleCount) end = particleCount;

				for (uint z = start; z < end; ++z)
				{
					uint pid = state->CudaParticleOrder[z];
					if (pid >= particleCount || pid == index) continue;

					vec3 other = state->CudaParticleList[pid].Position;
					vec2 offset = vec2(other.x, other.y) - samplePoint;
					float dist = sqrtf(offset.x * offset.x + offset.y * offset.y);
					if (dist < 0.0001f || dist > state->CudaSceneProperties->SmoothingRadius) continue;

					vec2 dir = offset / dist;
					float slope = Cuda_FluidSmoothingDerivative(
						state->CudaSceneProperties->SmoothingRadius, dist);
					float dens = state->CudaParticleList[pid].Density;
					if (dens <= 0.0f) continue;

					float pressure = Cuda_CalculateSharedPressure(
						state->CudaSceneProperties, dens, self.Density);
					pressureForce += pressure * dir * slope * mass / dens;
				}
			}

		if (self.Density > 0.0f)
		{
			vec2 accel = pressureForce / self.Density;
			self.Velocity.x += accel.x * state->DeltaTime;
			self.Velocity.y += accel.y * state->DeltaTime;
		}
		state->CudaParticleList[index] = self;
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
		fluidParticleProperties.Velocity.y -= gravity * state->DeltaTime;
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

	void UpdateFluidInstanceData(FluidCudaState& state, FluidCudaState* gpuState, uint32 width, uint32 height)
	{
		cudaSystem.UpdateCudaData(&state, gpuState, 1);

		const size_t cellBytes = state.CellCount * sizeof(uint32);
		CUDA_THROW_IF_FAIL(cudaMemset(state.CudaCellCounts, 0, cellBytes));
		CUDA_THROW_IF_FAIL(cudaMemset(state.CudaCellOffsets, 0, cellBytes));
		CUDA_THROW_IF_FAIL(cudaMemset(state.CudaParticleOrder, 0xFF, state.InstanceCount * sizeof(uint32)));

		dim3 block(16, 16);
		dim3 grid((width + 15) / 16, (height + 15) / 16);

		Cuda_CellCount << <grid, block >> > (gpuState);
		Cuda_BuildCellStart << <1, 1 >> > (gpuState);
		Cuda_SortParticles << <grid, block >> > (gpuState);
		Cuda_CalculateDensity2d << <grid, block >> > (gpuState);
		Cuda_CalculatePressureForce << <grid, block >> > (gpuState);
		Cuda_CalculateVelocity << <grid, block >> > (gpuState);
		Cuda_CalculatePosition << <grid, block >> > (gpuState);
		Cuda_CalculateCollision << <grid, block >> > (gpuState);
		CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
		CUDA_THROW_IF_FAIL(cudaGetLastError());
	}
}