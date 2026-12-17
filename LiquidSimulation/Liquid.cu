#include "CudaSystem.h"
#include "FluidSimulation.h"
#include <glm/common.hpp>
#include <numbers>
#include <corecrt_math_defines.h>
#include "Liquid.cuh"
#include <random>
#include <cmath>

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

__global__ void Cuda_Random(curandState* states, uint64 seed) 
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	curand_init(seed, idx, 0, &states[idx]);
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

__device__ float Cuda_FluidSmoothing(float radius, float distance)
{
	const float PI = 3.14159265f;
	//float r2 = radius * radius;
	//float d2 = distance * distance;
	//float h8 = r2 * r2 * r2 * r2;

	//float volume = PI * h8 / 4.0f;
	//float value = fmaxf(0.0f, r2 - d2);

	//return value * value * value / volume;
	if (distance >= radius) return 0;
	float volume = (PI * pow(radius, 4)) / 6;
	return(radius - distance) * (radius - distance) / volume;
}

float Cuda_FluidSmoothingDerivative(float radius, float distance)
{
	const float PI = 3.14159265f;
	//const float eps = 0.0001f;
	//float a = Cuda_FluidSmoothing(radius, distance + eps);
	//float b = Cuda_FluidSmoothing(radius, distance - eps);
	//return (a - b) / (2.0f * eps);
	if (distance >= radius) return 0.0f;

	float scale = 12.0f / (pow(radius, 4) * PI);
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

		float pressure = Cuda_DensityToPressure(scene, density);
		pressureForce += -dir * pressure * slope * mass / density;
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

__global__ void Cuda_CreateFluidData(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, uint width, uint height)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	uint idx = ty * width + tx;
	liquidVertexList[idx] = LiquidVertex
	{
		.Position = vec3(sceneProperties->Radius + (tx * sceneProperties->Radius), ty * sceneProperties->Radius, 0.0f),
		.Radius = 32.0f,
		.Color = vec4(0.0f, 0.0f, 0.0f, 0.5f),
		.Velocity = vec3(0.0f),
		.Density = 0.0f,
		.Force = vec3(0.0f),
		.Pressure = 0.0f
	};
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
	Cuda_Random << <gridSize, blockSize >> > (states, systemTime);
	CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
	CUDA_THROW_IF_FAIL(cudaGetLastError());
}

LiquidVertex* CreateFluidData(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, uint32 instanceCount)
{
	dim3 blockSize(16, 16, 1);
	dim3 gridSize((32 + blockSize.x - 1) / blockSize.x, (32 + blockSize.y - 1) / blockSize.y, 1);
	Cuda_CreateFluidData << <gridSize, blockSize >> > (liquidVertexList, sceneProperties, 32, 32);
	CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
	CUDA_THROW_IF_FAIL(cudaGetLastError());
	return liquidVertexList;
}

void UpdateFluidInstanceData(LiquidVertex* liquidVertexList, FluidParticleSceneProperties* sceneProperties, curandState* states, float deltaTime, float systemTime)
{
	uint32 size = 32 * 32;
	dim3 blockSize(16, 16, 1);
	dim3 gridSize((32 + blockSize.x - 1) / blockSize.x, (32 + blockSize.y - 1) / blockSize.y, 1);
	Cuda_CalculateDensity2d<<<gridSize, blockSize>>>(liquidVertexList, sceneProperties, 32, 32);
	Cuda_CalculatePressureForce<<<gridSize, blockSize>>> (liquidVertexList, sceneProperties, states, 32, 32, deltaTime);
	Cuda_CalculateVelocity<<<gridSize, blockSize>>>(liquidVertexList, sceneProperties, 32, 32, deltaTime);
	Cuda_CalculatePosition<<<gridSize, blockSize>>>(liquidVertexList, sceneProperties, 32, 32, deltaTime);
	Cuda_CalculateCollision<<<gridSize, blockSize>>>(liquidVertexList, sceneProperties, 32, 32, deltaTime);
	CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
	CUDA_THROW_IF_FAIL(cudaGetLastError());
}