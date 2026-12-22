#include "FluidSimulation.h"
#include <MemoryPoolSystem.h>
#include <MeshSystem.h>
#include "RegisterVertexLayout.h"

using namespace LiquidSimulator;

FluidSimulation::FluidSimulation()
{
}

FluidSimulation::~FluidSimulation()
{
}

void FluidSimulation::StartUp(uint instanceCount, float systemTime)
{
	m_sceneProperties = FluidParticleSceneProperties
	{
		.Gravity = 9.81f,
		.Radius = 64.0f,
		.SmoothingRadius = 150.0f,
		.CollisionDampening = 0.3f,
		.TargetDensity = 2.75f,
		.PressureMultiplier = 40.0f
	};

	m_cudaState = FluidCudaState
	{
		.InstanceCount = instanceCount,
		.Width = 32,
		.Height = 32,
		.CellCount = vulkan.RenderPassResolution().x / static_cast<uint32>(m_sceneProperties.SmoothingRadius) + vulkan.RenderPassResolution().y / static_cast<uint32>(m_sceneProperties.SmoothingRadius),
		.CellSize = m_sceneProperties.SmoothingRadius,
		.DeltaTime = 0.0f
	};
	m_cudaState.CudaParticleList = cudaSystem.AddCudaPtrBuffer<LiquidVertex>(m_cudaState.InstanceCount, __FILE__, __LINE__, __func__);
	m_cudaState.CudaSceneProperties = cudaSystem.AddCudaPtrBuffer<FluidParticleSceneProperties>(&m_sceneProperties, 1, __FILE__, __LINE__, __func__);
	m_cudaState.CudaStates = cudaSystem.AddCudaPtrBuffer<curandState>(m_cudaState.InstanceCount, __FILE__, __LINE__, __func__);
	m_cudaState.CudaCellCounts = cudaSystem.AddCudaPtrBuffer<uint32>(m_cudaState.CellCount, __FILE__, __LINE__, __func__);
	m_cudaState.CudaCellStartIndex = cudaSystem.AddCudaPtrBuffer<uint32>(m_cudaState.CellCount, __FILE__, __LINE__, __func__);
	m_cudaState.CudaCellOffsets = cudaSystem.AddCudaPtrBuffer<uint32>(m_cudaState.CellCount, __FILE__, __LINE__, __func__);
	m_cudaState.CudaParticleOrder = cudaSystem.AddCudaPtrBuffer<uint32>(m_cudaState.InstanceCount, __FILE__, __LINE__, __func__);
	gpu_cudaState = cudaSystem.AddCudaPtrBuffer<FluidCudaState>(&m_cudaState, 1, __FILE__, __LINE__, __func__);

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

	cudaMemset(m_cudaState.CudaCellCounts, 0, m_cudaState.CellCount * sizeof(uint32));
	CudaStartUp(gpu_cudaState, m_cudaState.Width, m_cudaState.Height);
	RestartSimulation();
}

void FluidSimulation::Update(float deltaTime, float systemTime)
{
	m_cudaState.DeltaTime = deltaTime;
	cudaSystem.UpdateCudaData(&m_sceneProperties, m_cudaState.CudaSceneProperties, 1);
	cudaSystem.UpdateCudaData(&m_cudaState, gpu_cudaState, 1);

	size_t count = SIZE_MAX;
	UpdateFluidInstanceData(m_cudaState, gpu_cudaState, m_cudaState.Width, m_cudaState.Height);

	Vector<LiquidVertex> vertexices = GetFluidParticleData();
	void* vertexData = meshSystem.GetVertexData(m_liquidMeshId, count);
	std::memcpy(vertexData, vertexices.data(), vertexices.size() * sizeof(LiquidVertex));
}

void FluidSimulation::RestartSimulation()
{
	CreateFluidData(gpu_cudaState, m_cudaState.Width, m_cudaState.Height);
}

void FluidSimulation::Destroy()
{
	cudaSystem.DeletePtr(m_cudaState.CudaParticleList);
	cudaSystem.DeletePtr(m_cudaState.CudaSceneProperties);
	cudaSystem.DeletePtr(m_cudaState.CudaStates);
}

Vector<LiquidVertex> FluidSimulation::GetFluidParticleData()
{
	return cudaSystem.GetCudaData<LiquidVertex>(m_cudaState.CudaParticleList, m_cudaState.InstanceCount);
}
