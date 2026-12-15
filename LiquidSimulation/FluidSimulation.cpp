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
	m_instanceCount	  = instanceCount;
	m_sceneProperties = FluidParticleSceneProperties
	{
		.Gravity = 9.81f,
		.Radius = 64.0f,
		.CollisionDampening = 0.3f
	};

	cuda_particleList			= cudaSystem.AddCudaPtrBuffer<PointVertex>(m_instanceCount, __FILE__, __LINE__, __func__);
	cuda_particlePropertiesList = cudaSystem.AddCudaPtrBuffer<FluidVertexProperties>(m_instanceCount, __FILE__, __LINE__, __func__);
	cuda_sceneProperties = cudaSystem.AddCudaPtrBuffer<FluidParticleSceneProperties>(&m_sceneProperties, 1, __FILE__, __LINE__, __func__);
	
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

	RestartSimulation();
}

void FluidSimulation::Update(float deltaTime)
{
	cudaSystem.UpdateCudaData(&m_sceneProperties, cuda_sceneProperties, 1);
	auto a = cudaSystem.GetCudaData<FluidParticleSceneProperties>(cuda_sceneProperties, 1);

	size_t count = SIZE_MAX;
	UpdateFluidInstanceData(cuda_particleList, cuda_particlePropertiesList, cuda_sceneProperties, deltaTime);

	Vector<PointVertex> vertexices = GetFluidParticleData();
	void* vertexData = meshSystem.GetVertexData(m_liquidMeshId, count);
	std::memcpy(vertexData, vertexices.data(), vertexices.size() * sizeof(PointVertex));

	Vector<FluidVertexProperties> vertexProperties = GetFluidParticlePropertiesData();
	auto vertexPropertiesData = meshSystem.GetVertexPropertiesData(m_liquidMeshId, count);
	std::memcpy(vertexPropertiesData, vertexProperties.data(), vertexProperties.size() * sizeof(FluidVertexProperties));
}

void FluidSimulation::RestartSimulation()
{
	cuda_particleList = CreateFluidData(cuda_particleList, cuda_particlePropertiesList, m_instanceCount);
}

void FluidSimulation::Destroy()
{
	cudaSystem.DeletePtr(cuda_particleList);
	cudaSystem.DeletePtr(cuda_particlePropertiesList);
}

Vector<PointVertex> FluidSimulation::GetFluidParticleData()
{
	return cudaSystem.GetCudaData<PointVertex>(cuda_particleList, m_instanceCount);
}

Vector<FluidVertexProperties> FluidSimulation::GetFluidParticlePropertiesData()
{
	return cudaSystem.GetCudaData<FluidVertexProperties>(cuda_particlePropertiesList, m_instanceCount);
}
