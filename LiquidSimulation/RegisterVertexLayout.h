#pragma once
#include <VertexLayoutRegistry.h>
#include <Vertex.h>
#include "VertexExtProperties.h"

enum VertexLayoutEnum : uint32
{
    kVertexLayout_NullVertex = 0,
    kVertexLayout_Vertex2D,
    kVertexLayout_SkyBoxVertex,
    kVertexLayout_Line2DVertex,
    kVertexLayout_Line3DVertex,
    kVertexLayout_PointVertex,
    kVertexLayout_TextVertex,
    kVertexLayout_LiquidVertex,
    kVertexLayout_Undefined
};

enum VertexExtPropertiesEnum : uint32
{
    kVertexExtProperties_None = 0,
    kVertexExtProperties_Liquid = 0,
};

struct alignas(16) LiquidVertex
{
    vec3  Position;
    float Radius;
    vec4  Color;
    vec3  Velocity;
    float Density;
    vec3  Force;
    float Pressure;
};

void RegisterVertexLayouts();
void RegisterVertexUpdateCommand();

