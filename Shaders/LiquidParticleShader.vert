#version 460
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_ARB_separate_shader_objects : enable
#extension GL_EXT_nonuniform_qualifier : enable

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

layout (location = 0)  in vec3   VS_SpritePosition;
layout (location = 1)  in float  VS_SpriteRadius;
layout (location = 2)  in float  VS_SpriteDensity;
layout (location = 3)  in vec2   VS_SpriteVelocity;
layout (location = 4)  in vec4   VS_SpriteColor;
layout (location = 5)  in mat4   VS_SpriteTransform;

layout (location = 0)  out vec3  WorldPos;
layout (location = 1)  out float PS_SpriteRadius;
layout (location = 2)  out float PS_SpriteDensity;
layout (location = 3)  out vec2  PS_SpriteVelocity;
layout (location = 4)  out vec4  PS_SpriteColor;
layout (location = 5)  out mat4  PS_SpriteTransform;

struct Vertex2D
{
	vec2 Position;
};

void main() 
{
    Vertex2D vertex = Vertex2D(vec2(0.0f));
    switch(gl_VertexIndex) 
	{
        case 0: vertex = Vertex2D(vec2(0.0f               , VS_SpritePosition.y)); break; 
        case 1: vertex = Vertex2D(vec2(VS_SpritePosition.x, VS_SpritePosition.y)); break;
        case 2: vertex = Vertex2D(vec2(VS_SpritePosition.x, 0.0f           )); break;
        case 3: vertex = Vertex2D(vec2(0.0f               , 0.0f           )); break;
    }

    vec4 worldPos = VS_SpriteTransform * vec4(vertex.Position.xy, 0.0f, 1.0);
    WorldPos = worldPos.xyz;
    PS_SpriteRadius = VS_SpriteRadius;
    PS_SpriteDensity = VS_SpriteDensity;
    PS_SpriteVelocity = VS_SpriteVelocity;
    PS_SpriteColor = VS_SpriteColor;
    PS_SpriteTransform = VS_SpriteTransform;

    gl_Position = worldPos;
    gl_PointSize = 16.0f;
}