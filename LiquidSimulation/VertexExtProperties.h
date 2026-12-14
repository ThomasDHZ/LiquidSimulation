#pragma once
#include <Vertex.h>

struct alignas(16) FluidVertexProperties
{
    vec3  Velocity;
    float Density;
    vec3  Force;
    float Pressure;
};