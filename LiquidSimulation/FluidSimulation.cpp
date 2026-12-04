#include "FluidSimulation.h"
#include <MemoryPoolSystem.h>

FluidSimulation::FluidSimulation()
{
}

FluidSimulation::~FluidSimulation()
{
}

void FluidSimulation::StartUp(uint instanceCount)
{
	m_instanceCount = instanceCount;
	cuda_particleInstanceList = cudaSystem.AddCudaPtrBuffer<FluidParticleInstance>(m_instanceCount, __FILE__, __LINE__, __func__);
	cuda_particleList = CreateFluidData(m_instanceCount);

	auto fluidParticle = GetFluidParticleData();
	cpu_particaleInstanceMemoryPool = MemoryPool(static_cast<void*>(fluidParticle.data()), sizeof(FluidParticleInstance), fluidParticle.size(), 64 * 64, true);
}

void FluidSimulation::Update(float deltaTime)
{
	UpdateFluidInstanceData(cuda_particleList, cuda_particleInstanceList);
	cpu_particaleInstanceMemoryPool.UpdateMemoryPool(GetFluidParticleData().data(), GetFluidParticleData().size(), memoryPoolSystem.descripterPool);
}

void FluidSimulation::Destroy()
{
	cudaSystem.DeletePtr(cuda_particleList);
	cudaSystem.DeletePtr(cuda_particleInstanceList);
}

Vector<FluidParticleInstance> FluidSimulation::GetFluidParticleData()
{
	return cudaSystem.GetCudaData<FluidParticleInstance>(cuda_particleInstanceList, m_instanceCount);
}
