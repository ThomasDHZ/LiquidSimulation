#include "FluidSimulation.h"
#include <MemoryPoolSystem.h>
#include <MeshSystem.h>
#include "RegisterVertexLayout.h"

FluidSimulation::FluidSimulation()
{
}

FluidSimulation::~FluidSimulation()
{
}

void FluidSimulation::StartUp(uint instanceCount)
{
	m_instanceCount = instanceCount;
	cuda_particleList = cudaSystem.AddCudaPtrBuffer<PointVertex>(m_instanceCount, __FILE__, __LINE__, __func__);
	cuda_particlePropertiesList = cudaSystem.AddCudaPtrBuffer<FluidVertexProperties>(m_instanceCount, __FILE__, __LINE__, __func__);
	cuda_particleList = CreateFluidData(cuda_particleList, cuda_particlePropertiesList, m_instanceCount);

	auto fluidParticle = GetFluidParticleData();
	VertexLayout vertexLayout = VertexLayout
	{
		.VertexLayoutType = VertexLayoutEnum::kVertexLayout_PointVertex,
		.VertexExtPropertiesType = VertexExtPropertiesEnum::kVertexExtProperties_Liquid,
		.VertexCount = fluidParticle.size(),
		.SizeOfVertex = sizeof(PointVertex),
		.SizeOfVertexProperties = sizeof(FluidVertexProperties),
		.VertexData = fluidParticle.data(),
	};
	m_liquidMeshId = meshSystem.CreateMesh("__liquidParticals__", MeshTypeEnum::kMesh_StaticMesh, vertexLayout, 0, DrawFlagBits::kDrawFlag_DrawMesh);
}

void FluidSimulation::Update(float deltaTime)
{
	size_t count = SIZE_MAX;
	UpdateFluidInstanceData(cuda_particleList, cuda_particlePropertiesList, deltaTime);

	Vector<PointVertex> vertexices = GetFluidParticleData();
	void* vertexData = meshSystem.GetVertexData(m_liquidMeshId, count);
	std::memcpy(vertexData, vertexices.data(), vertexices.size() * sizeof(PointVertex));

	Vector<FluidVertexProperties> vertexProperties = GetFluidParticlePropertiesData();
	auto vertexPropertiesData = meshSystem.GetVertexPropertiesData(m_liquidMeshId, count);
	std::memcpy(vertexPropertiesData, vertexProperties.data(), vertexProperties.size() * sizeof(FluidVertexProperties));
}

void FluidSimulation::Destroy()
{
	cudaSystem.DeletePtr(cuda_particleList);
}

Vector<PointVertex> FluidSimulation::GetFluidParticleData()
{
	return cudaSystem.GetCudaData<PointVertex>(cuda_particleList, m_instanceCount);
}

Vector<FluidVertexProperties> FluidSimulation::GetFluidParticlePropertiesData()
{
	return cudaSystem.GetCudaData<FluidVertexProperties>(cuda_particlePropertiesList, m_instanceCount);
}
