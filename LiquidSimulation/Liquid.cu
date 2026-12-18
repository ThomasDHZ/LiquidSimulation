#include "CudaSystem.h"
#include "FluidSimulation.h"
#include <glm/common.hpp>
#include <numbers>
#include <corecrt_math_defines.h>
#include "Liquid.cuh"
#include <random>
#include <cmath>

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

__global__ void Cuda_Random(curandState* states, uint64 seed) 
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	curand_init(seed, idx, 0, &states[idx]);
}

__device__ uint Cuda_CalcGridHash(vec2 vertexPosition, uint instanceCount)
{
	const uint p1 = 73856093u;
	const uint p2 = 19349663u;
	const uint p3 = 83492791u;

	uint hash = (static_cast<uint>(vertexPosition.x) * p1) ^ (static_cast<uint>(vertexPosition.y) * p2);
	return hash % instanceCount;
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

__global__ void Cuda_CalculateVelocity(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	const float metersToPixels = 100.0f;
	const float gravity = sceneProperties->Gravity * metersToPixels;

	uint idx = ty * width + tx;
	LiquidVertex fluidParticleProperties = liquidVertexList[idx];
	//fluidParticleProperties.Velocity.y -= gravity * deltaTime;
	liquidVertexList[idx] = fluidParticleProperties;
}

__global__ void  Cuda_CalculatePosition(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	uint idx = ty * width + tx;
	LiquidVertex fluidParticle = liquidVertexList[idx];
	fluidParticle.Position.x += fluidParticle.Velocity.x * deltaTime;
	fluidParticle.Position.y += fluidParticle.Velocity.y * deltaTime;
	fluidParticle.Position.z += fluidParticle.Velocity.z * deltaTime;
	liquidVertexList[idx] = fluidParticle;
}

__global__ void Cuda_CalculatePressureForce(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* scene, curandState* state, uint width, uint height, float deltaTime)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	uint index = ty * width + tx;
	LiquidVertex self = liquidVertexList[index];
	const float mass = 1.0f;
	const uint count = width * height;

	vec2 pressureForce = vec2(0.0f);
	vec2 samplePoint = vec2(self.Position);
	for (uint x = 0; x < count; ++x)
	{
		if (x == index) continue;

		vec2 otherPos = vec2(liquidVertexList[x].Position);
		vec2 offset = otherPos - samplePoint;
		float dist = glm::length(offset);
		if (dist < 0.0001f) continue;

		vec2 dir = dist == 0 ? Cuda_RandomDirection(state) : offset / dist;
		float slope = Cuda_FluidSmoothingDerivative(scene->SmoothingRadius, dist);
		float density = liquidVertexList[x].Density;
		if (density <= 0.0f) continue;

		float pressure = Cuda_CalculateSharedPressure(scene, density, self.Density);
		pressureForce += pressure * dir * slope * mass / density;
	}

	vec2 pressureAccelertation = pressureForce / self.Density;
	self.Velocity.x += pressureAccelertation.x * deltaTime;
	self.Velocity.y += pressureAccelertation.y * deltaTime;
	liquidVertexList[index] = self;
}

__global__ void Cuda_CalculateDensity2d(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, uint width, uint height)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	const float mass = 1.0f;
	uint index = ty * width + tx;
	LiquidVertex fluidParticle = liquidVertexList[index];

	const uint count = width * height;
	fluidParticle.Density = 0.0f;
	vec2 samplePoint = vec2(fluidParticle.Position.x, fluidParticle.Position.y);
	for (uint x = 0; x < count; ++x)
	{
		float distance = glm::length(vec2(liquidVertexList[x].Position.x, liquidVertexList[x].Position.y) - samplePoint);
		float influence = Cuda_FluidSmoothing(sceneProperties->SmoothingRadius, distance);
		fluidParticle.Density += mass * influence;
	}
	liquidVertexList[index] = fluidParticle;
}

__global__ void Cuda_CreateFluidData(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, curandState* states, uint width, uint height)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	uint idx = ty * width + tx;
	curandState localState = states[idx];

	float jitter = 400.0f;
	float rx = (curand_uniform(&localState) - 0.5f) * 2.0f * jitter;
	float ry = (curand_uniform(&localState) - 0.5f) * 2.0f * jitter;

	liquidVertexList[idx] = LiquidVertex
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

__global__ void  Cuda_CellCount(LiquidVertex* liquidVertexList, uint32* cellCountList, uint32 cellSize, uint32 numberOfBuckets, uint width, uint height)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	uint idx = ty * width + tx;
	ivec2 cell = Cuda_CellLookup(liquidVertexList[idx].Position, cellSize);
	uint hash = Cuda_CalcGridHash(cell, numberOfBuckets);
	atomicAdd(&cellCountList[hash], 1);
}

__global__ void Cuda_SortParticles(LiquidVertex* liquidVertexList, uint32* cellCountList, uint32* cellStartIndex, uint32 cellSize, uint32 numberOfBuckets, uint width, uint height)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	uint idx = ty * width + tx;
	ivec2 cell = Cuda_CellLookup(liquidVertexList[idx].Position, cellSize);
	uint hash = Cuda_CalcGridHash(cell, numberOfBuckets);
	//uint slot = atomicAdd(&cellStart[hash], 1);
	//sortedIdx[slot] = i;
}

__global__ void Cuda_UpdateSpacialLookUp()
{

}

__global__ void Cuda_CalculateCollision(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	uint idx = ty * width + tx;
	LiquidVertex fluidParticle = liquidVertexList[idx];
	const float halfBounds = sceneProperties->Radius * 0.5f;
	if (fluidParticle.Position.x < halfBounds)
	{
		fluidParticle.Position.x = halfBounds;
		fluidParticle.Velocity.x *= -sceneProperties->CollisionDampening;
	}
	if (fluidParticle.Position.x > 3840.0f - halfBounds)
	{
		fluidParticle.Position.x = 3840.0f - halfBounds;
		fluidParticle.Velocity.x *= -sceneProperties->CollisionDampening;
	}
	if (fluidParticle.Position.y < halfBounds)
	{
		fluidParticle.Position.y = halfBounds;
		fluidParticle.Velocity.y *= -sceneProperties->CollisionDampening;
	}
	if (fluidParticle.Position.y > 2160.0f - halfBounds)
	{
		fluidParticle.Position.y = 2160.0f - halfBounds;
		fluidParticle.Velocity.y *= -sceneProperties->CollisionDampening;
	}
	liquidVertexList[idx] = fluidParticle;
}

void CudaStartUp(curandState* states, FluidParticleSceneProperties* sceneProperties, float systemTime)
{
	uint32 size = 32 * 32;
	dim3 blockSize(16, 16, 1);
	dim3 gridSize((32 + blockSize.x - 1) / blockSize.x, (32 + blockSize.y - 1) / blockSize.y, 1);

	std::mt19937_64 seed(std::random_device{}());
	Cuda_Random << <gridSize, blockSize >> > (states, seed.default_seed);
	CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
	CUDA_THROW_IF_FAIL(cudaGetLastError());
}

LiquidVertex* CreateFluidData(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, curandState* states, uint32 instanceCount)
{
	dim3 blockSize(16, 16, 1);
	dim3 gridSize((32 + blockSize.x - 1) / blockSize.x, (32 + blockSize.y - 1) / blockSize.y, 1);
	Cuda_CreateFluidData << <gridSize, blockSize >> > (liquidVertexList, sceneProperties, states, 32, 32);
	CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
	CUDA_THROW_IF_FAIL(cudaGetLastError());
	return liquidVertexList;
}

void UpdateFluidInstanceData(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, curandState* states, float deltaTime, float systemTime)
{
	uint32 size = 32 * 32;
	dim3 blockSize(16, 16, 1);
	dim3 gridSize((32 + blockSize.x - 1) / blockSize.x, (32 + blockSize.y - 1) / blockSize.y, 1);
	Cuda_UpdateSpacialLookUp<<<gridSize, blockSize>>>();
	Cuda_CalculateDensity2d<<<gridSize, blockSize>>>(liquidVertexList, sceneProperties, 32, 32);
	Cuda_CalculatePressureForce<<<gridSize, blockSize>>> (liquidVertexList, sceneProperties, states, 32, 32, deltaTime);
	Cuda_CalculateVelocity<<<gridSize, blockSize>>>(liquidVertexList, sceneProperties, 32, 32, deltaTime);
	Cuda_CalculatePosition<<<gridSize, blockSize>>>(liquidVertexList, sceneProperties, 32, 32, deltaTime);
	Cuda_CalculateCollision<<<gridSize, blockSize>>>(liquidVertexList, sceneProperties, 32, 32, deltaTime);
	CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
	CUDA_THROW_IF_FAIL(cudaGetLastError());
}