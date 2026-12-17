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

void FluidSimulation::StartUp(uint instanceCount, float systemTime)
{
	m_instanceCount	  = instanceCount;
	m_sceneProperties = FluidParticleSceneProperties
	{
		.Gravity = 9.81f,
		.Radius = 64.0f,
		.CollisionDampening = 0.3f
	};

	cuda_particleList	 = cudaSystem.AddCudaPtrBuffer<LiquidVertex>(m_instanceCount, __FILE__, __LINE__, __func__);
	cuda_sceneProperties = cudaSystem.AddCudaPtrBuffer<FluidParticleSceneProperties>(&m_sceneProperties, 1, __FILE__, __LINE__, __func__);
	cuda_states			 = cudaSystem.AddCudaPtrBuffer<curandState>(m_instanceCount, __FILE__, __LINE__, __func__);

	auto fluidParticle = GetFluidParticleData();
	VertexLayout vertexLayout = VertexLayout
	{
		.VertexLayoutType = VertexLayoutEnum::kVertexLayout_LiquidVertex,
		.VertexExtPropertiesType = VertexExtPropertiesEnum::kVertexExtProperties_Liquid,
		.VertexCount = fluidParticle.size(),
		.SizeOfVertex = sizeof(LiquidVertex),
		.VertexData = fluidParticle.data(),
	};
	m_liquidMeshId = meshSystem.CreateMesh("__liquidParticals__", MeshTypeEnum::kMesh_StaticMesh, vertexLayout, 0, DrawFlagBits::kDrawFlag_DrawMesh);

	CudaStartUp(cuda_states, cuda_sceneProperties, systemTime);
	RestartSimulation();
}

void FluidSimulation::Update(float deltaTime, float systemTime)
{
	cudaSystem.UpdateCudaData(&m_sceneProperties, cuda_sceneProperties, 1);
	auto a = cudaSystem.GetCudaData<FluidParticleSceneProperties>(cuda_sceneProperties, 1);

	size_t count = SIZE_MAX;
	UpdateFluidInstanceData(cuda_particleList, cuda_sceneProperties, cuda_states, deltaTime, systemTime);

	Vector<LiquidVertex> vertexices = GetFluidParticleData();
	void* vertexData = meshSystem.GetVertexData(m_liquidMeshId, count);
	std::memcpy(vertexData, vertexices.data(), vertexices.size() * sizeof(LiquidVertex));
}

void FluidSimulation::RestartSimulation()
{
	cuda_particleList = CreateFluidData(cuda_particleList, cuda_sceneProperties, cuda_states, m_instanceCount);
}

void FluidSimulation::Destroy()
{
	cudaSystem.DeletePtr(cuda_particleList);
	cudaSystem.DeletePtr(cuda_sceneProperties);
	cudaSystem.DeletePtr(cuda_states);
}

Vector<LiquidVertex> FluidSimulation::GetFluidParticleData()
{
	return cudaSystem.GetCudaData<LiquidVertex>(cuda_particleList, m_instanceCount);
}
