#pragma once
#include "CudaSystem.h"
#include <curand_kernel.h>
#include "Liquid.cuh"
#include <MemoryPool.h>

class FluidSimulation
{
private:
	uint32										   m_liquidMeshId = UINT32_MAX;
	LiquidSimulator::FluidParticleSceneProperties  m_sceneProperties;
	LiquidSimulator::FluidCudaState				   m_cudaState;
	LiquidSimulator::FluidCudaState*			   gpu_cudaState;

public:
	FluidSimulation();
	~FluidSimulation();

	void StartUp(uint instanceCount, float systemTime);
	void Update(float deltaTime, float systemTime);
	void RestartSimulation();
	void Destroy();

	Vector<LiquidVertex>		   GetFluidParticleData();
	LiquidSimulator::FluidParticleSceneProperties& SceneProperties() { return m_sceneProperties; }
};
