#include "RegisterPushConstantCommands.h"
#include <MemoryPoolSystem.h>

void RegisterPushConstantCommands()
{
    pushConstantRegistry.RegisterPushConstantValue("sceneDataPushConstant", [](ShaderPushConstant& pushConstant, const PushConstantContext& context)
        {
            VulkanRenderPass renderPass = renderSystem.FindRenderPass(context.RenderPassGuid);
            SceneDataBuffer& sceneDataBuffer = memoryPoolSystem.UpdateSceneDataBuffer();
            sceneDataBuffer.InvertResolution = vec2(1.0f / static_cast<float>(renderPass.RenderPassResolution().x), 1.0f / static_cast<float>(renderPass.RenderPassResolution().y));

            shaderSystem.UpdatePushConstantValue<uint>(pushConstant, "MeshBufferIndex", context.MeshId);
            shaderSystem.UpdatePushConstantValue<float>(pushConstant, "LevelHeightScale", context.LevelHeightScale);
            shaderSystem.UpdatePushConstantValue<VkDeviceAddress>(pushConstant, "SceneDataBufferPtr", context.SceneDataBufferPtr);
            shaderSystem.UpdatePushConstantValue<VkDeviceAddress>(pushConstant, "VertexExtPropertiesBufferPtr", context.VertexExtPropertiesBufferPtr);
            shaderSystem.UpdatePushConstantValue<VkDeviceAddress>(pushConstant, "MeshPropertiesBufferPtr", context.MeshPropertiesBufferPtr);
            shaderSystem.UpdatePushConstantValue<VkDeviceAddress>(pushConstant, "MaterialPropertiesBufferPtr", context.MaterialPropertiesBufferPtr);
            shaderSystem.UpdatePushConstantValue<VkDeviceAddress>(pushConstant, "DirectionalLightPropertiesBufferPtr", context.DirectionalLightPropertiesBufferPtr);
            shaderSystem.UpdatePushConstantValue<VkDeviceAddress>(pushConstant, "PointLightPropertiesBufferPtr", context.PointLightPropertiesBufferPtr);
            shaderSystem.UpdatePushConstantBuffer(pushConstant);
        });
}
