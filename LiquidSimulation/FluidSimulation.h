#pragma once
#include "CudaSystem.h"
#include "Liquid.cuh"
#include <MemoryPool.h>

class FluidSimulation
{
private:
	uint32				   m_liquidMeshId = UINT32_MAX;
	uint32				   m_instanceCount = UINT32_MAX;
	PointVertex*		   cuda_particleList = nullptr;
	PointVertex* cuda_particleInstanceList = nullptr;
	MemoryPool			   cpu_particaleInstanceMemoryPool;

public:
	FluidSimulation();
	~FluidSimulation();

	void StartUp(uint instanceCount);
	void Update(float deltaTime);
	void Destroy();

	Vector<PointVertex> GetFluidParticleData();
};

