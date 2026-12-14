#include "RegisterVertexLayout.h"
#include <MeshSystem.h>

void RegisterVertexLayouts()
{

	meshSystem.CreateVertexLayoutMemoryPool(kVertexLayout_NullVertex, sizeof(NullVertex), 1u, true);
	meshSystem.CreateVertexLayoutMemoryPool(kVertexLayout_Vertex2D, sizeof(Vertex2d), 16384u, true);
	meshSystem.CreateVertexLayoutMemoryPool(kVertexLayout_SkyBoxVertex, sizeof(SkyboxVertex), 32u, true);
	meshSystem.CreateVertexLayoutMemoryPool(kVertexLayout_Line2DVertex, sizeof(LineVertex2d), 16u, true);
	meshSystem.CreateVertexLayoutMemoryPool(kVertexLayout_Line3DVertex, sizeof(LineVertex3d), 16u, true);
	meshSystem.CreateVertexLayoutMemoryPool(kVertexLayout_PointVertex, sizeof(PointVertex), 4096u, true);
	meshSystem.CreateVertexLayoutMemoryPool(kVertexLayout_TextVertex, sizeof(TextVertex2d), 1024u, true);

	meshSystem.CreateVertexExtPropertiesMemoryPool(kVertexExtProperties_Liquid, sizeof(FluidVertexProperties), 4096u, true);
}

void RegisterVertexUpdateCommand()
{
}
