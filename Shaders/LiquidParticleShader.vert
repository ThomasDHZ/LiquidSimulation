#version 460
#extension GL_ARB_separate_shader_objects : enable
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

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
    uint64_t VertexExtPropertiesBufferPtr;
    uint64_t MeshPropertiesBufferPtr; 
    uint64_t MaterialPropertiesBufferPtr; 
    uint64_t DirectionalLightPropertiesBufferPtr; 
    uint64_t PointLightPropertiesBufferPtr; 
} sceneDataPushConstant;
SceneDataBuffer sceneData = GetSceneDataBuffer(sceneDataPushConstant.SceneDataBufferPtr);

layout (location = 0)  in vec3   VS_Position;
layout (location = 1)  in float  VS_Radius;
layout (location = 2)  in vec4   VS_Color;
layout (location = 3)  in vec3  Velocity;
layout (location = 4)  in float Density;
layout (location = 5)  in vec3  Force;
layout (location = 6)  in float Pressure;

layout (location = 0)  out vec3  WorldPos;
layout (location = 1)  out float PS_Radius;
layout (location = 2)  out vec4  PS_Color;

layout(constant_id = 0)  const uint VertexExtBindingStart0 = 3;

void main() 
{
    MeshProperitiesBuffer mesh = GetMeshProperitiesBuffer(sceneDataPushConstant.MeshPropertiesBufferPtr, sceneDataPushConstant.MeshBufferIndex);

    vec4 world = mesh.MeshTransform * vec4(VS_Position, 1.0);
    vec3 T = normalize((mesh.MeshTransform * vec4(1.0, 0.0, 0.0, 0.0)).xyz);
    vec3 B = normalize((mesh.MeshTransform * vec4(0.0, 1.0, 0.0, 0.0)).xyz);
    vec3 N = normalize(cross(T, B));

    WorldPos    = world.xyz;
    PS_Radius   = VS_Radius;
    PS_Color    = VS_Color;

    gl_PointSize = VS_Radius;
    gl_Position = sceneData.OrthoProjection *
                  sceneData.OrthoView *
                  world;
}