#include "CudaSystem.h"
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

__global__ void Cuda_CreateFluidData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, uint width, uint height)
{
	const uint x = blockIdx.x * blockDim.x + threadIdx.x;
	const uint y = blockIdx.y * blockDim.y + threadIdx.y;

	if (x < width && 
		y < height)
	{
		uint idx = y * width + x;
		fluidParticleInstanceListPtr[idx] = PointVertex
		{
			.Position = vec3(x * 100, y * 100, 0.0f),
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
}

__global__ void Cuda_UpdateFluidData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, uint width, uint height, float deltaTime)
{
	const float metersToPixels = 100.0f;
	const float gravity = 9.81f * metersToPixels;
	const uint x = blockIdx.x * blockDim.x + threadIdx.x;
	const uint y = blockIdx.y * blockDim.y + threadIdx.y; if (x < width &&
		y < height)
	{
		uint idx = y * width + x;

		PointVertex fluidParticle = fluidParticleInstanceListPtr[idx];
		FluidVertexProperties fluidParticleProperties = fluidVertexPropertiesInstanceListPtr[idx];

		fluidParticleProperties.Velocity.y -= gravity * deltaTime;
		fluidParticle.Position.x += fluidParticleProperties.Velocity.x * deltaTime;
		fluidParticle.Position.y += fluidParticleProperties.Velocity.y * deltaTime;
		fluidParticle.Position.z += fluidParticleProperties.Velocity.z * deltaTime;

		float ground = fluidParticle.Radius * 0.5f;
		if (fluidParticle.Position.y < ground)
		{
			fluidParticle.Position.y = ground;
			fluidParticleProperties.Velocity.y = 0.0f;
		}

		fluidParticleInstanceListPtr[idx] = fluidParticle;
		fluidVertexPropertiesInstanceListPtr[idx] = fluidParticleProperties;
	}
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

void UpdateFluidInstanceData(PointVertex* fluidParticleInstanceListPtr, FluidVertexProperties* fluidVertexPropertiesInstanceListPtr, float deltaTime)
{
	uint32 size = 64 * 64;
	dim3 blockSize(16, 16, 1);
	dim3 gridSize((64 + blockSize.x - 1) / blockSize.x, (64 + blockSize.y - 1) / blockSize.y, 1);
	Cuda_UpdateFluidData << <gridSize, blockSize >> > (fluidParticleInstanceListPtr, fluidVertexPropertiesInstanceListPtr, 64, 64, deltaTime);
	CUDA_THROW_IF_FAIL(cudaDeviceSynchronize());
	CUDA_THROW_IF_FAIL(cudaGetLastError());
}