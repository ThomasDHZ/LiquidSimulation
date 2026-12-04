#ifndef MemoryPoolBindingsInclude
#define MemoryPoolBindingsInclude
layout(binding = 0) uniform sampler2D TextureMap[];
layout(binding = 1) uniform sampler3D Texture3DMap[];
layout(binding = 2) uniform samplerCube CubeMap[];
#endif