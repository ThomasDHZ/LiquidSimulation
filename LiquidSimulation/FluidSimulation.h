#pragma once
#include "CudaSystem.h"
#include <curand_kernel.h>
#include "Liquid.cuh"
#include <MemoryPool.h>

class FluidSimulation
{
private:
	uint32						  m_liquidMeshId = UINT32_MAX;
	uint32						  m_instanceCount = UINT32_MAX;
	FluidParticleSceneProperties  m_sceneProperties;

	LiquidVertex*				  cuda_particleList = nullptr;
	FluidParticleSceneProperties* cuda_sceneProperties = nullptr;
	curandState*				  cuda_states = nullptr;

public:
	FluidSimulation();
	~FluidSimulation();

	void StartUp(uint instanceCount, float systemTime);
	void Update(float deltaTime, float systemTime);
	void RestartSimulation();
	void Destroy();

	Vector<LiquidVertex>		   GetFluidParticleData();
	FluidParticleSceneProperties&  SceneProperties() { return m_sceneProperties; }
};

