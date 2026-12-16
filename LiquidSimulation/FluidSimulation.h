#pragma once
#include "CudaSystem.h"
#include "Liquid.cuh"
#include <MemoryPool.h>
#include "VertexExtProperties.h"

class FluidSimulation
{
private:
	uint32						  m_liquidMeshId = UINT32_MAX;
	uint32						  m_instanceCount = UINT32_MAX;
	FluidParticleSceneProperties  m_sceneProperties;

	PointVertex*				  cuda_particleList = nullptr;
	FluidVertexProperties*		  cuda_particlePropertiesList = nullptr;
	FluidParticleSceneProperties* cuda_sceneProperties = nullptr;
	VkDeviceAddress*			  cuda_densityCacheBuffer;
	VkDeviceAddress*			  cuda_positionCacheBuffer;

public:
	FluidSimulation();
	~FluidSimulation();

	void StartUp(uint instanceCount);
	void Update(float deltaTime);
	void RestartSimulation();
	void Destroy();

	Vector<PointVertex>			  GetFluidParticleData();
	Vector<FluidVertexProperties> GetFluidParticlePropertiesData();
	FluidParticleSceneProperties&  SceneProperties() { return m_sceneProperties; }
};

