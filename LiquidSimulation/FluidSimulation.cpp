#include "FluidSimulation.h"
#include <MemoryPoolSystem.h>
#include <MeshSystem.h>

FluidSimulation::FluidSimulation()
{
}

FluidSimulation::~FluidSimulation()
{
}

void FluidSimulation::StartUp(uint instanceCount)
{
	m_instanceCount = instanceCount;
	cuda_particleInstanceList = cudaSystem.AddCudaPtrBuffer<PointVertex>(m_instanceCount, __FILE__, __LINE__, __func__);
	cuda_particleList = CreateFluidData(m_instanceCount);

	auto fluidParticle = GetFluidParticleData();
	VertexLayout vertexLayout = VertexLayout
	{
		.VertexLayoutType = VertexLayoutEnum::kVertexLayout_PointVertex,
		.VertexCount = fluidParticle.size(),
		.SizeOfVertex = sizeof(PointVertex),
		.VertexData = fluidParticle.data(),
	};
	m_liquidMeshId = meshSystem.CreateMesh("__liquidParticals__", MeshTypeEnum::kMesh_StaticMesh, vertexLayout, 0, DrawFlagBits::kDrawFlag_DrawMesh);
}

void FluidSimulation::Update(float deltaTime)
{
	size_t count = SIZE_MAX;
	UpdateFluidInstanceData(cuda_particleList, cuda_particleInstanceList);
	void* vertexData = meshSystem.GetVertexData(m_liquidMeshId, count);

	Vector<PointVertex> vertexices = GetFluidParticleData();
	std::memcpy(vertexData, vertexices.data(), vertexices.size() * sizeof(PointVertex));
}

void FluidSimulation::Destroy()
{
	cudaSystem.DeletePtr(cuda_particleList);
	cudaSystem.DeletePtr(cuda_particleInstanceList);
}

Vector<PointVertex> FluidSimulation::GetFluidParticleData()
{
	return cudaSystem.GetCudaData<PointVertex>(cuda_particleInstanceList, m_instanceCount);
}
