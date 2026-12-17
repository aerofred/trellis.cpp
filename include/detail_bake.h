// Ambient occlusion baked from the dense surface onto the simplified, unwrapped one (paired
// with uv_bake's tangent-space normal map, --normal-map). The QEM output keeps the silhouette
// but loses the decoded surface's small relief; the normal map and this occlusion put it back
// for a game engine. Also: hidden-face culling before the unwrap (--cull-hidden).
#pragma once
#include <cstdint>
#include <vector>

namespace trellis {

struct BakedMesh;
class TriBvh;

struct DetailBakeParams {
    int   ao_rays   = 32;      // cosine-weighted rays per texel; 0 = no occlusion
    float ao_radius = 0.05f;   // occlusion search distance, in the [-0.5,0.5] object cube
    float max_dist  = 0.02f;   // texels farther than this from the dense surface cast from the low one
    float ray_eps   = 1e-3f;   // occlusion ray start offset off the dense surface
    int   threads   = 0;       // 0 = all hardware threads
};

struct DetailBakeStats {
    size_t texels = 0;         // covered texels
    size_t missed = 0;         // covered texels with no dense surface within max_dist
    double mean_ao = 1.0;      // mean occlusion term over covered texels (1 = open)
    double seconds = 0;
};

// lo: the unwrapped low mesh (TRELLIS space, uv in [0,1], v down the image like uv_bake).
// hi_verts / hi_faces + hi_bvh: the dense surface (any winding; normals are turned toward the
// low surface). Each covered texel is moved to the closest dense-surface point and casts
// `ao_rays` cosine-weighted rays around the dense normal there; the open fraction goes into
// the R channel of lo.mr (glTF: occlusionTexture sharing the metallic-roughness image).
// Gutters take the nearest covered value. No-op (stats only) when ao_rays <= 0.
DetailBakeStats bake_ambient_occlusion(BakedMesh& lo, const std::vector<float>& hi_verts,
                                       const std::vector<int32_t>& hi_faces, const TriBvh& hi_bvh,
                                       const DetailBakeParams& params);

// Drop the faces nobody can see: from each face centre, `rays` directions per side (both
// sides, so the winding does not matter) are cast against the mesh itself; a face is kept as
// soon as one ray escapes past `reach` (the [-0.5,0.5] object fits well within 2). What goes
// are the closed inner shells and enclosed sheets the narrow-band remesh leaves inside thick
// parts -- invisible, yet they take their share of the UV atlas. Unused vertices are
// compacted away. In place; returns the number of faces dropped (`area_dropped` = their
// share of the total area when given).
int drop_enclosed_faces(std::vector<float>& verts, std::vector<int32_t>& faces, int rays = 64,
                        float reach = 2.0f, double* area_dropped = nullptr, int threads = 0);

} // namespace trellis
