#include "CudaSystem.h"
#include "FluidSimulation.h"
#include <glm/common.hpp>
#include <numbers>
#include "Liquid.cuh"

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

float Cuda_DensityToPressure(FluidParticleSceneProperties* sceneProperties, float density)
{
	float densityError = density - sceneProperties->TargetDensity;
	return densityError * sceneProperties->PressureMultiplier;
}

float Cuda_FluidSmoothing(float radius, float distance)
{
	const float PI = 3.14159265f;
	float r2 = radius * radius;
	float d2 = distance * distance;
	float h8 = r2 * r2 * r2 * r2;

	float volume = PI * h8 / 4.0f;
	float value = fmaxf(0.0f, r2 - d2);

	return value * value * value / volume;
}

float Cuda_FluidSmoothingDerivative(float radius, float distance)
{
	const float eps = 0.0001f;
	float a = Cuda_FluidSmoothing(radius, distance + eps);
	float b = Cuda_FluidSmoothing(radius, distance - eps);
	return (a - b) / (2.0f * eps);
}

__global__ void Cuda_CalculateVelocity(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	const float metersToPixels = 100.0f;
	const float gravity = sceneProperties->Gravity * metersToPixels;

	uint idx = ty * width + tx;
	FluidVertexProperties fluidParticleProperties = fluidVertexPropertiesInstanceListPtr[idx];
	fluidParticleProperties.Velocity.y -= gravity * deltaTime;
	fluidVertexPropertiesInstanceListPtr[idx] = fluidParticleProperties;
}

__global__ void  Cuda_CalculatePosition(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	uint idx = ty * width + tx;
	PointVertex fluidParticle = fluidParticleInstanceListPtr[idx];
	FluidVertexProperties fluidParticleProperties = fluidVertexPropertiesInstanceListPtr[idx];
	fluidParticle.Position.x += fluidParticleProperties.Velocity.x * deltaTime;
	fluidParticle.Position.y += fluidParticleProperties.Velocity.y * deltaTime;
	fluidParticle.Position.z += fluidParticleProperties.Velocity.z * deltaTime;

	fluidParticleInstanceListPtr[idx] = fluidParticle;
	fluidVertexPropertiesInstanceListPtr[idx] = fluidParticleProperties;
}

__global__ void Cuda_CalculatePressureForce(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	const float mass = 1.0f;
	uint index = ty * width + tx;
	const uint count = width * height;
	PointVertex fluidParticle = fluidParticleInstanceListPtr[index];
	FluidVertexProperties fluidParticleProperties = fluidVertexPropertiesInstanceListPtr[index];

	float pressureForce = 0.0f;
	vec2 samplePoint = vec2(fluidParticle.Position.x, fluidParticle.Position.y);
	for (uint x = 0; x < count; ++x)
	{
		vec2 otherPos = vec2(fluidParticleInstanceListPtr[x].Position);
		float distance = glm::length(otherPos - samplePoint);
		vec2 direction = (otherPos - samplePoint) / distance;

		float slope = Cuda_FluidSmoothingDerivative(sceneProperties->SmoothingRadius, distance);
		float density = fluidParticleProperties.Density;
		pressureForce += -Cuda_DensityToPressure(sceneProperties, density) * slope * mass / density;
	}

	FluidVertexProperties fluidParticlePropertiesGroup = FluidVertexProperties();
	for (uint x = 0; x < count; ++x)
	{
		fluidParticlePropertiesGroup = fluidVertexPropertiesInstanceListPtr[x];
		float pressureAcceleration = pressureForce / fluidParticlePropertiesGroup.Density;

		float velocity = pressureAcceleration * deltaTime;
		fluidParticlePropertiesGroup.Velocity.x = velocity;
		fluidParticlePropertiesGroup.Velocity.y = velocity;
		fluidParticlePropertiesGroup.Velocity.z = velocity;
	}
	fluidVertexPropertiesInstanceListPtr[index] = fluidParticlePropertiesGroup;
}

__global__ void Cuda_CalculateDensity2d(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, uint width, uint height)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	const float mass = 1.0f;
	uint index = ty * width + tx;
	PointVertex fluidParticle = fluidParticleInstanceListPtr[index];
	FluidVertexProperties fluidParticleProperties = fluidVertexPropertiesInstanceListPtr[index];

	const uint count = width * height;
	fluidParticleProperties.Density = 0.0f;
	vec2 samplePoint = vec2(fluidParticle.Position.x, fluidParticle.Position.y);
	for (uint x = 0; x < count; ++x)
	{
		float distance = glm::length(vec2(fluidParticleInstanceListPtr[x].Position.x, fluidParticleInstanceListPtr[x].Position.y) - samplePoint);
		float influence = Cuda_FluidSmoothing(sceneProperties->SmoothingRadius, distance);
		fluidParticleProperties.Density += mass * influence;
	}
	fluidParticleInstanceListPtr[index] = fluidParticle;
	fluidVertexPropertiesInstanceListPtr[index] = fluidParticleProperties;
}

__global__ void Cuda_CreateFluidData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, uint width, uint height)
{
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	uint idx = ty * width + tx;
	fluidParticleInstanceListPtr[idx] = PointVertex
	{
		.Position = vec3(tx * 100, ty * 100, 0.0f),
		.Radius = 64.0f,
		.Color = vec4(0.0f, 0.0f, 0.0f, 0.5f)
	};

	fluidVertexPropertiesInstanceListPtr[idx] = FluidVertexProperties
	{
		.Velocity = vec3(0.0f),
		.Density = 0.0f,
		.Force = vec3(0.0f),
		.Pressure = 0.0f
	};
}

__global__ void Cuda_CalculateCollision(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, uint width, uint height, float deltaTime)
{
	const float metersToPixels = 100.0f;
	const float collisionDampening = sceneProperties->CollisionDampening;
	const float gravity = sceneProperties->Gravity * metersToPixels;
	const uint tx = blockIdx.x * blockDim.x + threadIdx.x;
	const uint ty = blockIdx.y * blockDim.y + threadIdx.y;
	if (tx >= width || ty >= height) return;

	uint idx = ty * width + tx;
	PointVertex fluidParticle = fluidParticleInstanceListPtr[idx];
	FluidVertexProperties fluidParticleProperties = fluidVertexPropertiesInstanceListPtr[idx];

	fluidParticle.Radius = sceneProperties->Radius;

	const float halfBounds = fluidParticle.Radius * 0.5f;
	fluidParticleProperties.Velocity.y -= gravity * deltaTime;
	fluidParticle.Position.x += fluidParticleProperties.Velocity.x * deltaTime;
	fluidParticle.Position.y += fluidParticleProperties.Velocity.y * deltaTime;
	fluidParticle.Position.z += fluidParticleProperties.Velocity.z * deltaTime;

	if (fluidParticle.Position.x < halfBounds)
	{
		fluidParticle.Position.x = halfBounds;
		fluidParticleProperties.Velocity.x *= -collisionDampening;
	}
	if (fluidParticle.Position.x > 3840.0f - halfBounds)
	{
		fluidParticle.Position.x = 3840.0f - halfBounds;
		fluidParticleProperties.Velocity.x *= -collisionDampening;
	}
	if (fluidParticle.Position.y < halfBounds)
	{
		fluidParticle.Position.y = halfBounds;
		fluidParticleProperties.Velocity.y *= -collisionDampening;
	}
	if (fluidParticle.Position.y > 2160.0f - halfBounds)
	{
		fluidParticle.Position.y = 2160.0f - halfBounds;
		fluidParticleProperties.Velocity.y *= -collisionDampening;
	}
	fluidParticleInstanceListPtr[idx] = fluidParticle;
	fluidVertexPropertiesInstanceListPtr[idx] = fluidParticleProperties;
}

PointVertex* CreateFluidData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, uint32 instanceCount)
{
	dim3 blockSize(16, 16, 1);
	dim3 gridSize((64 + blockSize.x - 1) / blockSize.x, (64 + blockSize.y - 1) / blockSize.y, 1);
	Cuda_CreateFluidData << <gridSize, blockSize >> > (fluidParticleInstanceListPtr, fluidVertexPropertiesInstanceListPtr, 64, 64);
	CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
	CUDA_THROW_IF_FAIL(cudaGetLastError());

	return fluidParticleInstanceListPtr;
}

void UpdateFluidInstanceData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, FluidParticleSceneProperties* sceneProperties, float deltaTime)
{
	uint32 size = 64 * 64;
	dim3 blockSize(16, 16, 1);
	dim3 gridSize((64 + blockSize.x - 1) / blockSize.x, (64 + blockSize.y - 1) / blockSize.y, 1);
	//Cuda_CalculateVelocity<<<gridSize, blockSize>>>(fluidParticleInstanceListPtr, fluidVertexPropertiesInstanceListPtr, sceneProperties, 64, 64, deltaTime);
	//CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());

	//Vector<PointVertex> vertex = cudaSystem.GetCudaData<PointVertex>(fluidParticleInstanceListPtr, 64 * 64);
	//Vector<FluidVertexProperties> prop = cudaSystem.GetCudaData<FluidVertexProperties>(fluidVertexPropertiesInstanceListPtr, 64 * 64);
	//
	Cuda_CalculateDensity2d<<<gridSize, blockSize>>>(fluidParticleInstanceListPtr, fluidVertexPropertiesInstanceListPtr, sceneProperties, 64, 64);
	Cuda_CalculatePressureForce<<<gridSize, blockSize>>> (fluidParticleInstanceListPtr, fluidVertexPropertiesInstanceListPtr, sceneProperties, 64, 64, deltaTime);
	//Cuda_CalculatePosition<<<gridSize, blockSize>>>(fluidParticleInstanceListPtr, fluidVertexPropertiesInstanceListPtr, sceneProperties, 64, 64, deltaTime);
	Cuda_CalculateCollision<<<gridSize, blockSize>>>(fluidParticleInstanceListPtr, fluidVertexPropertiesInstanceListPtr, sceneProperties, 64, 64, deltaTime);
	CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
	CUDA_THROW_IF_FAIL(cudaGetLastError());
}