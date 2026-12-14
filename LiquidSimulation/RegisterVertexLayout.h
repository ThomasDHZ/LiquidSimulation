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
    kVertexLayout_Undefined
};

enum VertexExtPropertiesEnum : uint32
{
    kVertexExtProperties_None = 0,
    kVertexExtProperties_Liquid = 0,
};

void RegisterVertexLayouts();
void RegisterVertexUpdateCommand();

