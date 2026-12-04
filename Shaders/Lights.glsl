#ifndef LightPropertiesBufferInclude
#define LightPropertiesBufferInclude

#extension GL_ARB_separate_shader_objects : enable
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#include "Constants.glsl"
#include "MemoryPool.glsl"
#include "MemoryPoolBindings.glsl"
#include "SceneDataBuffer.glsl"
#include "MaterialPropertiesBuffer.glsl"

struct DirectionalLightBuffer
{
    vec3  LightColor;
    float _pad0;
    vec3  LightDirection;
    float _pad1;
    float LightIntensity;
    float ShadowStrength;
    float ShadowBias;
    float ShadowSoftness;
    uint  LightActive;
    uint  _pad2;
    uint  _pad3;
    uint  _pad4;
    mat4  LightSpaceMatrix;
};

struct PointLightBuffer
{
    vec3  LightPosition;
    float _pad0;
    vec3  LightColor;
    float LightRadius;
    float LightIntensity;
    float ShadowStrength;
    float ShadowBias;
    float ShadowSoftness;
    int   LightLayer;
    uint  LightActive;
    uint  _pad1;
    uint  _pad2;
    mat4  LightSpaceMatrix[6];
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer DirectionalLightProperitiesBufferRef
{
    MemoryPoolHeader Header;
    DirectionalLightBuffer data[];
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer PointLightProperitiesBufferRef
{
    MemoryPoolHeader Header;
    PointLightBuffer data[];
};

DirectionalLightBuffer GetDirectionalLightProperitiesBuffer(uint64_t bufferPtr, uint index)
{
    DirectionalLightProperitiesBufferRef ref = DirectionalLightProperitiesBufferRef(bufferPtr);
    return ref.data[index];
}

PointLightBuffer GetPointLightProperitiesBuffer(uint64_t bufferPtr, uint index)
{
    PointLightProperitiesBufferRef ref = PointLightProperitiesBufferRef(bufferPtr);
    return ref.data[index];
}

vec2 PointLightAtlasUV(vec2 localUV, uint lightIndex, float cellSize)
{
    uint cellsPerRow = uint(1.0 / cellSize + 0.5);
    uint col = lightIndex % cellsPerRow;
    uint row = lightIndex / cellsPerRow;

    return localUV * cellSize + vec2(col, row) * cellSize;
}

float DirectionalShadow(SceneDataBuffer sceneData, DirectionalLightBuffer light, vec3 worldPos, out vec3 tint)
{
    tint = vec3(1.0);
    vec4 ls = light.LightSpaceMatrix * vec4(worldPos, 1.0);
    vec3 p = ls.xyz / ls.w;
    vec2 uv = p.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
        return 1.0;

    vec4 tintSample = texture(TextureMap[sceneData.DirectionalLightShadowTintMapId], uv);
    float texel = light.ShadowSoftness / textureSize(TextureMap[sceneData.DirectionalLightShadowMapId], 0).x;
    float bias = light.ShadowBias * 0.001;
    float sum = 0.0;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            float d = texture(TextureMap[sceneData.DirectionalLightShadowMapId], uv + vec2(x, y) * texel).r;
            sum += (p.z - bias > d) ? 0.0 : 1.0;
        }
    }
    if (tintSample.a < 0.1 || dot(tintSample.rgb, vec3(0.333)) > 0.98) tint = vec3(1.0);
    else tint = tintSample.rgb;
    return  mix(1.0, sum / 9.0, light.ShadowStrength);
}

vec3 DirectionalLightFunc(uint64_t directionalLightBufferPtr, SceneDataBuffer sceneData, vec3 F0, vec3 V, Material material)
{
    vec3 Lo = vec3(0.0);
    DirectionalLightProperitiesBufferRef ref = DirectionalLightProperitiesBufferRef(directionalLightBufferPtr);
    for (uint x = 0; x < ref.Header.ObjectCount; ++x)
    {
        const DirectionalLightBuffer light = GetDirectionalLightProperitiesBuffer(directionalLightBufferPtr, x);
        if (light.LightActive != 1u) continue;

        vec3 L = normalize(-light.LightDirection);
        vec3 N = material.Normal;
        vec3 H = normalize(V + L);

        float NdotL = dot(N, L);

        float NdotV = max(dot(N, V), 0.0);
        float sss = clamp(material.SSSWeight, 0.0, 1.0);

        vec3 tint;
        float shadow = DirectionalShadow(sceneData, light, material.Position, tint);
        tint = mix(vec3(1.0), pow(max(tint, vec3(1e-4)), vec3(1.6)), 1.0 - step(0.98, dot(tint, vec3(0.333))));
        vec3 transmittance = (tint * 2.0f) * shadow;
        vec3 radiance = light.LightColor * light.LightIntensity * transmittance;
        if (NdotL <= 0.0)
        {
            float viewRim = pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);
            float facing = smoothstep(0.2, 0.6, dot(normalize(N.xy), normalize(L.xy)));
            float rim = viewRim * facing;
            Lo += material.Albedo * rim * radiance * 0.25;
            Lo += material.SSSColor * rim * sss * radiance * 0.5;
            continue;
        }

        radiance *= material.SelfShadow;
        Lo += SubSurfaceScatteringData(material, N, L) * radiance;

        vec3 T, B;
        AnisoFrame(N, material.AnisotropyRotation, T, B);
        float NDF = DistributionGGX_Aniso(N, T, B, H, material.Roughness, material.Anisotropy);
        float G = GeometrySmith(N, V, L, material.Roughness);
        vec3  F = fresnelSchlickRoughness(max(dot(H, V), 0.0), F0, material.Roughness);
        vec3  kD = (vec3(1.0) - F) * (1.0 - material.Metallic);
        vec3  spec = (NDF * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
        spec = ThinFilm(spec, material, max(dot(H, V), 0.0));

        vec3 base = (kD * material.Albedo / PI + spec) * radiance * NdotL;
        if (material.CoatWeight > 0.0)
        {
            float coatF = CoatFresnel(N, V, material.CoatWeight);
            base *= mix(1.0, material.CoatDarkening, material.CoatWeight);
            base *= (1.0 - coatF);
        }
        base += SheenData(material, N, V) * radiance * NdotL;
        Lo += base;
        Lo += ClearCoat(material, N, V, L, H, radiance, NdotL);
    }
    return Lo;
}

vec3 PointLightFunc(uint64_t pointLightBufferPtr, SceneDataBuffer sceneData, vec3 F0, vec3 V, Material material, uint pointLightViewIndex)
{
    vec3 Lo = vec3(0.0);

    PointLightProperitiesBufferRef ref = PointLightProperitiesBufferRef(pointLightBufferPtr);
    for (uint x = 0; x < ref.Header.ObjectCount; ++x)
    {
        const PointLightBuffer light = GetPointLightProperitiesBuffer(pointLightBufferPtr, x);
        if (light.LightActive != 1u) continue;

        float spriteLayer = material.Position.z / SpriteLayerSpacing;
        vec2 toLightXY = light.LightPosition.xy - material.Position.xy;
        float distance = length(toLightXY);
        if (distance > light.LightRadius) continue;

        float d = max(distance, 1.0);
        float window = clamp(1.0 - pow(d / light.LightRadius, 4.0), 0.0, 1.0);
        float atten = (window * window) / (d * d);

        vec3 lightPos = vec3(light.LightPosition.xy, light.LightLayer * SpriteLayerSpacing);
        float currentDist = length(material.Position - lightPos);

        vec4 lightClip = light.LightSpaceMatrix[pointLightViewIndex] * vec4(material.Position, 1.0);
        vec3 lightNDC = lightClip.xyz / lightClip.w;

        vec2 localUV = lightNDC.xy * 0.5 + 0.5;
        vec2 atlasUV = PointLightAtlasUV(localUV, x, 0.125f);

        float closest = 1.0;
        if (all(greaterThanEqual(atlasUV, vec2(0.0))) && all(lessThanEqual(atlasUV, vec2(1.0)))) closest = texture(TextureMap[sceneData.PointLightShadowMapId], atlasUV).r;

        float bias = light.ShadowBias;
        float shadow = (currentDist / light.LightRadius - bias > closest) ? 0.0 : 1.0;
        shadow = mix(1.0, shadow, light.ShadowStrength);

        float z = (light.LightLayer - spriteLayer) * SpriteLayerSpacing;

        vec3 L = normalize(vec3(toLightXY, z));
        vec3 H = normalize(V + L);
        vec3 N = material.Normal;
        float NdotV = max(dot(N, V), 0.0);
        float NdotL = dot(N, L);

        vec3 tint = vec3(1.0);
        if (all(greaterThanEqual(atlasUV, vec2(0.0))) && all(lessThanEqual(atlasUV, vec2(1.0))))
        {
            vec4 tintSample = texture(TextureMap[sceneData.PointLightShadowTintMapId], atlasUV);
            if (tintSample.a >= 0.1 && dot(tintSample.rgb, vec3(0.333)) <= 0.98)
                tint = tintSample.rgb;
        }
        tint = mix(vec3(1.0), pow(max(tint, vec3(1e-4)), vec3(1.6)), 1.0 - step(0.98, dot(tint, vec3(0.333))));

        float ref = 150.0; // distance where this light should match the old look
        vec3 transmittance = tint * 4.0f;
        vec3 radiance = light.LightColor * light.LightIntensity
            * (ref * ref) * atten
            * shadow
            * transmittance
            * material.SelfShadow;

        float sss = clamp(material.SSSWeight, 0.0, 1.0);
        vec3 scatter = mix(vec3(1.0), material.SSSColor, sss);
        if (z < 0.0)
        {
            float behindFade = smoothstep(-3.0 * SpriteLayerSpacing, -0.5 * SpriteLayerSpacing, z);
            if (behindFade <= 0.0) continue;

            float viewRim = pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);
            float facing = smoothstep(0.2, 0.6, dot(normalize(N.xy), normalize(-toLightXY)));
            float rim = viewRim * facing;

            Lo += material.Albedo * rim * radiance * 0.4;
            Lo += material.SSSColor * rim * sss * radiance * 2.0;
            Lo *= behindFade;
            continue;
        }

        vec3 T, B;
        AnisoFrame(N, material.AnisotropyRotation, T, B);
        float NDF = DistributionGGX_Aniso(N, T, B, H, material.Roughness, material.Anisotropy);
        float G = GeometrySmith(N, V, L, material.Roughness);
        vec3  F = fresnelSchlickRoughness(max(dot(H, V), 0.0), F0, material.Roughness);
        vec3  kD = (vec3(1.0) - F) * (1.0 - material.Metallic);

        float NdL = max(NdotL, 0.3);
        vec3 spec = (NDF * G * F) / max(4.0 * NdotV * max(NdL, 1e-3), 1e-4);
        spec = ThinFilm(spec, material, max(dot(H, V), 0.0));

        vec3 base = (kD * material.Albedo / PI + spec) * radiance * NdL;
        if (material.CoatWeight > 0.0)
        {
            float coatF = CoatFresnel(N, V, material.CoatWeight);
            base *= mix(1.0, material.CoatDarkening, material.CoatWeight);
            base *= (1.0 - coatF);
        }
        base += SheenData(material, N, V) * radiance * NdotL;
        Lo += base;
        Lo += ClearCoat(material, N, V, L, H, radiance, NdotL);
    }
    return Lo;
}
#endif

