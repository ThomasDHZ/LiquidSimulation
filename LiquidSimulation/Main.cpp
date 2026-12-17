#include <platform.h>
#include "SystemClock.h"
#include "FrameTimer.h"
#include <ImGuiSystem.h>
#include <VulkanSystem.h>
#include "VulkanWindow.h"
#include <DebugSystem.h>
#include <ShaderSystem.h>
#include <EngineConfigSystem.h>
#include <LevelSystem.h>
#include <from_json.h>
#include "FluidSimulation.h"
#include "CudaSystem.h"
#include <Camera.h>
#include "RegisterVertexLayout.h"
#include "Liquid.cuh"
#include "RegisterPushConstantCommands.h"

FluidSimulation fluidSimulation = FluidSimulation();

void UpdateImGui();
void LoadScene(SharedPtr<Camera>& perspectiveCamera, SystemClock& systemClock);
void Update(SharedPtr<Camera>& perspectiveCamera, float deltaTime, SystemClock& systemClock);
void Draw(float deltaTime);
void Destroy();
void RegisterCommandsAndSettings();

int main()
{
    renderSystem.UsingImGui = true;
    SystemClock systemClock = SystemClock();
    FrameTimer deltaTime = FrameTimer();
    Vector<VkGuid>                             RenderPassDrawList;
    SharedPtr<Camera>                          PerspectiveCamera;

    std::cout << "Base Directory: " << std::filesystem::current_path() << std::endl;
    debugSystem.SetRootDirectory("../Assets");
    try
    {
        vulkan.VulkanSetUp(configSystem.WindowResolution, configSystem.RenderResolution);
        bufferSystem.SetUpVmaAllocation();
        if (renderSystem.UsingImGui)  imGuiSystem.StartUp();
        memoryPoolSystem.StartUp();
        meshSystem.StartUp();
        RegisterCommandsAndSettings();
        shaderSystem.CompileShaders(configSystem.ShaderSourceDirectory.c_str(), configSystem.CompiledShaderOutputDirectory.c_str());
        levelSystem.PresentingAttachmentTextureId = VkGuid("6d2051be-cc66-40e2-885d-b77bb4d87bf0");
        LoadScene(PerspectiveCamera, systemClock);
        while (!vulkanWindow.ShouldClose())
        {
            const float frameTime = deltaTime.GetFrameTime();
            vulkanWindow.PollEvents();
            Update(PerspectiveCamera, frameTime, systemClock);
            UpdateImGui();
            Draw(frameTime);
            deltaTime.EndFrameTime();
        }
        Destroy();
    }
    catch (const VulkanError& e)
    {
        fprintf(stderr, "%s\n", e.what());
        return -1;
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "STD EXCEPTION: %s\n", e.what());
        return -1;
    }
    return 0;
}

void RegisterCommandsAndSettings()
{
    RegisterVertexLayouts();
    //RegisterMeshProperties();
    //RegisterCustomDrawCommands();
    //RegisterGameObjectComponents();
    RegisterPushConstantCommands();
}

void UpdateImGui()
{
    imGuiSystem.StartFrame();
    imGuiSystem.FpsDisplay();
    imGuiSystem.SliderFloat("CollisionDampening ", &fluidSimulation.SceneProperties().CollisionDampening, 0.0f, 1.0f);
    imGuiSystem.SliderFloat("ParticleRadius ", &fluidSimulation.SceneProperties().Radius, 0.0f, 100.0f);
    imGuiSystem.SliderFloat("Gravity ", &fluidSimulation.SceneProperties().Gravity, 0.0f, 100.0f);
    imGuiSystem.SliderFloat("TargetDensity ", &fluidSimulation.SceneProperties().TargetDensity, 0.0f, 1.0f);
    imGuiSystem.SliderFloat("PressureMultiplier ", &fluidSimulation.SceneProperties().PressureMultiplier, 0.0f, 2000.0f);

    if (imGuiSystem.Button("RestartScene"))
    {
        fluidSimulation.RestartSimulation();
    }
    imGuiSystem.EndFrame();
}

void LoadScene(SharedPtr<Camera>& perspectiveCamera, SystemClock& systemClock)
{
    cameraSystem.CreateCamera(CameraTypeEnum::kPixelPerfectOrthographicCam, vec2((float)vulkan.RenderPassResolution().x, (float)vulkan.RenderPassResolution().y), vec2(0.0f, 0.0f));
    perspectiveCamera = std::make_shared<Camera>(Camera_PerspectiveCamera(vec2((float)vulkan.RenderPassResolution().x, (float)vulkan.RenderPassResolution().y), vec3(0.0f, 0.0f, 0.0f)));

    float systemTime = systemClock.SystemUpTime();
    fluidSimulation.StartUp(32 * 32, systemTime);
    std::optional<MemoryPoolLoader> memoryPool = memoryPoolSystem.GetMemoryPoolInfo();
    levelSystem.RenderPassDrawList.emplace_back(renderSystem.LoadRenderPass("RenderPass/LiquidRenderPass.json", memoryPool));
    levelSystem.RenderPassDrawList.emplace_back(renderSystem.LoadRenderPass("RenderPass/HdrRenderPass.json", memoryPool));
}

void Update(SharedPtr<Camera>& perspectiveCamera, float deltaTime, SystemClock& systemClock)
{
    float systemTime = systemClock.SystemUpTime();
    Camera_UpdateOrthographicPixelPerfect(cameraSystem.CameraList[cameraSystem.ActiveCameraIndex]);
    Camera_PerspectiveUpdate(*perspectiveCamera);

    const Camera& ortho = cameraSystem.CameraList[cameraSystem.ActiveCameraIndex];
    Camera& persp = *perspectiveCamera;

    vec3 lookAt = ortho.Position + vec3(ortho.Width * 0.5f, ortho.Height * 0.5f, 0.0f);
    float eyeDist = ortho.Height;

    vec3 eye = lookAt + vec3(0.0f, 0.0f, eyeDist);
    float fovY = 2.0f * atan((ortho.Height * 0.5f) / eyeDist);

    persp.Position = eye;
    persp.Front = normalize(lookAt - eye);
    persp.ViewMatrix = glm::lookAt(eye, lookAt, vec3(0.0f, 1.0f, 0.0f));
    persp.ProjectionMatrix = glm::perspective(fovY, ortho.Width / ortho.Height, 0.1f, 10000.0f);
    persp.ProjectionMatrix[1][1] *= -1.0f;

    SceneDataBuffer& sceneDataBuffer = memoryPoolSystem.UpdateSceneDataBuffer();
    sceneDataBuffer.OrthoProjection = ortho.ProjectionMatrix;
    sceneDataBuffer.OrthoView = ortho.ViewMatrix;
    sceneDataBuffer.PerspectiveCameraPosition = eye;
    sceneDataBuffer.PerspectiveViewDirection = persp.Front;
    sceneDataBuffer.InversePerspectiveView = glm::inverse(persp.ViewMatrix);
    sceneDataBuffer.InversePerspectiveProjection = glm::inverse(persp.ProjectionMatrix);
    sceneDataBuffer.InverseOrthoProjection = glm::inverse(ortho.ProjectionMatrix);
    sceneDataBuffer.InverseOrthoView = glm::inverse(ortho.ViewMatrix);
    sceneDataBuffer.PerspectiveViewDirection = vec3(0.0f, 0.0f, -1.0f);
    sceneDataBuffer.InvertResolution = vec2(1.0f / (float)vulkan.RenderPassResolution().x, 1.0f / (float)vulkan.RenderPassResolution().y);
    sceneDataBuffer.PointLightViewIndex = 0;
    sceneDataBuffer.PointLightShadowMapCellSize = 64.0f;

    fluidSimulation.Update(deltaTime, systemTime);
    meshSystem.Update(deltaTime);
}

void Draw(float deltaTime)
{
    VkCommandBuffer commandBuffer = vulkan.Swapchain().StartFrame();
    if (commandBuffer == VK_NULL_HANDLE)
    {
        renderSystem.RecreateSwapchain(vulkanWindow.GetWindowHandle(), deltaTime);
        return;
    }
    Vector<RenderPassNode> renderNodes = levelSystem.CreateDrawCommands(commandBuffer, 0, deltaTime);
    renderSystem.Draw(commandBuffer, renderNodes);
    renderSystem.PresentToSwapChain(commandBuffer, levelSystem.PresentingAttachmentTextureId);
    if (renderSystem.UsingImGui) imGuiSystem.Draw(commandBuffer);
    vulkan.Swapchain().EndFrame(commandBuffer);
}

void Destroy()
{
    vkDeviceWaitIdle(vulkan.LogicalDevice());

    if (renderSystem.UsingImGui) imGuiSystem.Destroy();
    renderSystem.Destroy();
    textureSystem.Destroy();
    meshSystem.Destroy();
    materialSystem.Destroy();
    // bufferSystem.DestroyAllBuffers();
    memorySystem.ReportLeaks();
    cudaSystem.ReportLeaks();

    vulkan.Destroy();
    vulkanWindow.Close();
}
