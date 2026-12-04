#version 460
#extension GL_ARB_separate_shader_objects : enable
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_ARB_gpu_shader_int64 : require

#include "Lights.glsl"
#include "Constants.glsl"
#include "MeshPropertiesBuffer.glsl"
#include "MaterialPropertiesBuffer.glsl"
#include "SceneDataBuffer.glsl"
#include "MemoryPoolBindings.glsl"

layout(push_constant) uniform SceneDataPushConstant
{
    int      MeshBufferIndex;
    float    LevelHeightScale;
    uint64_t SceneDataBufferPtr; 
    uint64_t MeshPropertiesBufferPtr; 
    uint64_t MaterialPropertiesBufferPtr; 
    uint64_t DirectionalLightPropertiesBufferPtr; 
    uint64_t PointLightPropertiesBufferPtr; 
} sceneDataPushConstant;

SceneDataBuffer sceneData = GetSceneDataBuffer(sceneDataPushConstant.SceneDataBufferPtr);

layout (location = 0) in vec3  WorldPos;
layout (location = 1) in float PS_SpriteRadius;
layout (location = 2) in float PS_SpriteDensity;
layout (location = 3) in vec2  PS_SpriteVelocity;
layout (location = 4) in vec4  PS_SpriteColor;
layout (location = 5) in mat4  PS_SpriteTransform;

layout(location = 0) out vec4 outColor;

void main()
{
    vec2 center = gl_PointCoord - 0.5;
    if (dot(center, center) > 0.25) discard;
    outColor = vec4(PS_SpriteColor);
}