// Flow-DiT runner (dense grid or sparse voxel) + FlowEuler guidance-interval sampler.
#pragma once
#include <memory>
#include <vector>
#include <array>
#include <functional>
#include <map>
#include <string>
#include "dit.h"
#include "multiview.h"

struct ggml_context;
struct ggml_cgraph;
struct ggml_tensor;
typedef struct ggml_gallocr* ggml_gallocr_t;

namespace trellis {
struct Model;
class GraphExec;

struct SamplerParams {
    int   steps             = 12;
    float guidance_strength = 7.5f;
    float guidance_rescale  = 0.0f;
    float gi0               = 0.6f;
    float gi1               = 1.0f;
    float rescale_t         = 1.0f;
    float sigma_min         = 1e-5f;
};

// One branch of the classifier-free guidance pair. `cond` is the cross-attention context that
// every TRELLIS.2 stage uses; `proj` carries the extra per-token view-aligned features and is
// only read in Pixal3D's proj mode, where a null `proj` means the all-zero (negative) branch —
// the runner zeroes the device tensor rather than making the caller materialize the buffer.
// The implicit constructor keeps every cross-mode call site (and the reference tests) writing
// plain `cond.data()`.
struct FlowCond {
    const float* cond = nullptr;   // [d_cond * n_cond]
    const float* proj = nullptr;   // [proj_ch * N]
    FlowCond() = default;
    FlowCond(const float* c) : cond(c) {}
    FlowCond(const float* c, const float* p) : cond(c), proj(p) {}
};

// One DiT graph (built once for a fixed token count N), re-run per sampler step.
// Token axis N = R^3 (dense) or number of active voxels (sparse); RoPE tables are
// supplied by the factory (grid index math vs real voxel coords).
class DitRunner {
public:
    DitRunner(const Model& m, const DiTParams& p, int N, int n_cond,
              const std::vector<float>& rope_cos, const std::vector<float>& rope_sin);
    ~DitRunner();
    // xt: [in_ch*N] channel-major. Returns velocity [out_ch*N].
    std::vector<float> forward(const std::vector<float>& xt, float t_scaled, const FlowCond& c);
    int N() const { return N_; }
private:
    const Model& m_; DiTParams p_; int N_, Lc_;
    ggml_context* ctx_ = nullptr; ggml_cgraph* g_ = nullptr;
    // Owns graph allocation and execution for both direct and scheduled backends.
    std::unique_ptr<GraphExec> exec_;
    ggml_tensor *gh0_, *gtf_, *gcond_, *gproj_ = nullptr, *gcos_, *gsin_, *gout_;
    std::vector<float> rcos_, rsin_;   // re-uploaded each forward (gallocr may reuse input buffers)
    std::map<std::string, ggml_tensor*> inter_;   // [dbg] named intermediates for NaN localization
    bool dbg_nan_ = false, dbg_done_ = false;
    int  n_fwd_ = 0;
};

// Dense factory: RoPE from R^3 grid (ij meshgrid, z fastest). N = R^3.
DitRunner* make_dense_runner(const Model& m, const DiTParams& p, int R, int n_cond);
// Sparse factory: RoPE from real voxel coords [N][3]. N = coords.size().
DitRunner* make_sparse_runner(const Model& m, const DiTParams& p,
                              const std::vector<std::array<int,3>>& coords, int n_cond);

// FlowEuler guidance-interval sampler over an arbitrary forward functor.
using FlowFwd = std::function<std::vector<float>(const std::vector<float>&, float, const FlowCond&)>;
std::vector<float> sample_flow(const FlowFwd& fwd, std::vector<float> sample,
                               const FlowCond& cond, const FlowCond& neg_cond,
                               const SamplerParams& sp,
                               std::vector<std::vector<float>>* trace = nullptr);

// Multi-view conditioning (docs/spec/30-multiview.md). All views share one negative (the zero
// tensor), evaluated once per guided step. `mode` picks how the views are combined:
//   Blend           every step runs the guided velocity (guidance interval, CFG, CFG-rescale)
//                   once per view and blends the per-view velocities token by token with
//                   `weights` -- the reference FlowEulerMultiViewGuidanceIntervalSampler.
//                   V+1 forwards per guided step instead of 2V.
//   Stochastic      each step is conditioned on ONE view (both CFG branches), chosen by
//                   weighted round-robin, so a run costs what a single image costs (TRELLIS v1).
//   MultiDiffusion  each step takes the weighted mean of every view's conditional velocity
//                   before guidance (TRELLIS v1); V (+1 when guided) forwards per step.
// `view_weights` (one per view, missing = 1, 0 = unused) scale each view: its share of the
// stochastic steps, of the multidiffusion mean, or of the per-token blend (renormalised per
// token). The extra views only act while the flow time t (1 = noise -> 0 = clean) lies in
// [t_lo, t_hi]; outside it view 0 conditions alone. Early steps settle the overall shape,
// late ones the detail.
struct MultiViewCond {
    std::vector<FlowCond> cond;            // one per view
    FlowCond              neg;             // shared negative (all views use the same zeros)
    const float*          weights = nullptr;  // [V * n_tok] view-major, from view_weights_*
                                              //   (Blend only; the other modes ignore it)
    int                   n_tok   = 0;        // sample.size() / n_tok = channels per token
    MultiViewMode         mode    = MultiViewMode::Blend;
    std::vector<float>    view_weights;       // per-view scale, missing = 1
    float                 t_lo = 0.0f, t_hi = 1.0f;
};
// V == 1 delegates to sample_flow (bit-identical, weights ignored).
std::vector<float> sample_flow_mv(const FlowFwd& fwd, std::vector<float> sample,
                                  const MultiViewCond& mv, const SamplerParams& sp,
                                  std::vector<std::vector<float>>* trace = nullptr);

} // namespace trellis
