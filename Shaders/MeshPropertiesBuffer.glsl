#ifndef MeshProperitiesBufferInclude
#define MeshProperitiesBufferInclude

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#include "MemoryPool.glsl"

struct MeshProperitiesBuffer
{
    uint MaterialIndex;
    uint MeshLayerIndex;
    mat4 MeshTransform;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer MeshProperitiesBufferRef
{
    MemoryPoolHeader Header;
    MeshProperitiesBuffer data[];
};

MeshProperitiesBuffer GetMeshProperitiesBuffer(uint64_t bufferPtr, uint index)
{
    MeshProperitiesBufferRef ref = MeshProperitiesBufferRef(bufferPtr);

    return ref.data[index];
}
#endif

