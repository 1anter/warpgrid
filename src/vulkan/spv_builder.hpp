// WarpGrid portable Vulkan backend: self-contained SPIR-V 1.0 builder (pure C++20, header-only).
//
// Builds every compute shader of the backend at runtime, in well under a millisecond, with no
// glslc/glslang/shaderc/spirv-tools and no build-time code generation. The output is plain
// SPIR-V 1.0 Core (Shader capability, Uniform+BufferBlock storage buffers, PushConstant blocks,
// Workgroup shared memory, GLSL.std.450), so the same words run on every Vulkan 1.1+ driver:
// Intel ANV (UHD/Iris Xe/Arc), AMD RADV, NVIDIA, Apple MoltenVK and Mesa Lavapipe. No extension
// and no optional feature is required (fp16 GGUF scales are decoded exactly, subnormals included,
// with integer ops from 32-bit words; no Float16/Int8/8-bit-storage capability).
//
// Kernels (all workgroups are kLocalSize x 1 x 1 invocations, 128 = the Vulkan guaranteed minimum
// of maxComputeWorkGroupInvocations):
//   rmsnorm_f32      y[r,i] = x[r,i] * rsqrt(mean(x[r,:]^2) + eps) * w[i]   (1 workgroup / row)
//   silu_mul_f32     out[i] = gate[i] / (1 + exp(-gate[i])) * up[i]
//   rope_f32         NeoX rotary embedding in place over (num_heads, head_dim); host-supplied double
//                    inv_freq as fp32 hi/lo, double-float angle, Cody-Waite reduction
//   gemv_f32         y[m] (+)= dot(W[m,:], x)  (vec4 loads, 1 workgroup / row, shared reduction)
//   gemv_q4_0        Q4_0 repacked with an f32 scale: 20-byte block = f32 d + 16 nibble bytes
//   softmax_f32      row-wise numerically stable softmax
//   attn_decode_f32  single-token GQA decode attention with online (flash-decoding) softmax
//   gemv_q4_0_gguf   native GGUF/ggml Q4_0: 18-byte block = fp16 d + 16 nibble bytes (mmap'd tensor)
//   gemv_q4_1_gguf   native GGUF/ggml Q4_1: 20-byte block = fp16 d + fp16 m + 16 nibble bytes
//   gemv_q8_0_gguf   native GGUF/ggml Q8_0: 34-byte block = fp16 d + 32 int8 qs
//   gemv_q4_k_gguf   native GGUF/ggml Q4_K: 144-byte super-block of 256 = fp16 d, fp16 dmin, scales[12], qs[128]
//   gemv_q6_k_gguf   native GGUF/ggml Q6_K: 210-byte super-block of 256 = ql[128], qh[64], int8 scales[16], fp16 d
// The quantized GEMVs share the row-tiled layout: kQ4_0RowsPerGroup rows per workgroup, a few lanes per
// block, x loaded once per block and reused from registers for every row, 2-stage shared reduction.
// Every GEMV except the repacked gemv_q4_0 is also a batched GEMM: WorkgroupId.z is the token t, x row t
// is read at x[t*K] and y row t written at y[t*M] (dispatch z = T; z = 1 is the plain GEMV).
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace warpgrid::vulkan::spirv {

inline constexpr uint32_t kLocalSize = 128;
inline constexpr uint32_t kAttnMaxHeadDim = 4 * kLocalSize;
inline constexpr uint32_t kRopeMaxPos = 1u << 21;     // k = pos / 2pi < 2^19 keeps the reduction exact
inline constexpr uint32_t kQ4_0BlockElems = 32;
inline constexpr uint32_t kQ4_0BlockWords = 5;        // repacked Q4_0: f32 scale + 4 words of 8 nibbles
inline constexpr uint32_t kQ4_0RowsPerGroup = 8;      // Q4 GEMV output rows per workgroup (power of two)
inline constexpr uint32_t kQ4KRowsPerGroup = 2;
inline constexpr uint32_t kQ6KRowsPerGroup = 4;
inline constexpr uint32_t kQ4LanesPerBlock = 2;       // Q4 GEMV lanes per block (1, 2 or 4)
inline constexpr uint32_t kPrefillRowsPerGroup = 64;  // 2D tiled prefill GEMM: output rows per workgroup (BM)
inline constexpr uint32_t kPrefillTileT = 64;         // 2D tiled prefill GEMM: tokens per workgroup (BN)
inline constexpr uint32_t kPrefillTileK = 16;         // 2D tiled prefill GEMM: K-slice per step (BK, divides 32 and 256)
inline constexpr uint32_t kPrefillMinT = 16;          // Dispatch 2D tiled GEMM when T >= 16 (measured crossover on Intel ANV & RTX 4050)
inline constexpr uint32_t kKvQuantBlockElems = 32;    // Compressed Vulkan resident KV cache block size (must divide head_dim)
inline constexpr uint32_t kKvQ8BlockWords = 9;        // KV Q8 block (36 B / 32 elems = 3.56x vs FP32): f32 d + 8 u32 biased u8
inline constexpr uint32_t kKvQ4BlockWords = 6;        // KV Q4 block (24 B / 32 elems = 5.33x vs FP32): f32 mn + f32 d + 4 u32 nibbles
inline constexpr uint32_t kGgufQ4_0BlockBytes = 18;   // ggml block_q4_0: fp16 d, qs[16]
inline constexpr uint32_t kGgufQ4_1BlockBytes = 20;   // ggml block_q4_1: fp16 d, fp16 m, qs[16]
inline constexpr uint32_t kGgufQ8_0BlockBytes = 34;   // ggml block_q8_0: fp16 d, int8 qs[32]
inline constexpr uint32_t kGgufQK_K = 256;            // K-quant super-block elements
inline constexpr uint32_t kGgufQ4_KBlockBytes = 144;  // ggml block_q4_K: fp16 d, fp16 dmin, scales[12], qs[128]
inline constexpr uint32_t kGgufQ5_KBlockBytes = 176;  // ggml block_q5_K: fp16 d, fp16 dmin, scales[12], qh[32], qs[128]
inline constexpr uint32_t kGgufQ6_KBlockBytes = 210;  // ggml block_q6_K: ql[128], qh[64], int8 scales[16], fp16 d

// ---------------------------------------------------------------------------
// SPIR-V enums (only what we use). Values from the SPIR-V 1.0 unified spec.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kMagic = 0x07230203u;
inline constexpr uint32_t kVersion1_0 = 0x00010000u;
inline constexpr uint32_t kVersion1_3 = 0x00010300u;

namespace cap {
enum : uint32_t { Shader = 1, GroupNonUniform = 61, GroupNonUniformArithmetic = 63 };
}

inline bool& tls_use_subgroups() {
    thread_local bool v = false;
    return v;
}

namespace op {
enum : uint32_t {
    Name = 5, MemberName = 6, ExtInstImport = 11, ExtInst = 12, MemoryModel = 14, EntryPoint = 15,
    ExecutionMode = 16, Capability = 17, TypeVoid = 19, TypeBool = 20, TypeInt = 21, TypeFloat = 22,
    TypeVector = 23, TypeArray = 28, TypeRuntimeArray = 29, TypeStruct = 30, TypePointer = 32,
    TypeFunction = 33, ConstantTrue = 41, ConstantFalse = 42, Constant = 43, ConstantComposite = 44,
    Function = 54, FunctionEnd = 56, Variable = 59, Load = 61, Store = 62, AccessChain = 65, Decorate = 71,
    MemberDecorate = 72, CompositeConstruct = 80, CompositeExtract = 81, ConvertFToU = 109, ConvertUToF = 112,
    Bitcast = 124,
    FNegate = 127, IAdd = 128, FAdd = 129, ISub = 130, FSub = 131, IMul = 132, FMul = 133, UDiv = 134,
    FDiv = 136, UMod = 137, VectorTimesScalar = 142, Dot = 148, LogicalOr = 166, LogicalAnd = 167,
    LogicalNot = 168, Select = 169, IEqual = 170, INotEqual = 171, UGreaterThan = 172,
    UGreaterThanEqual = 174, ULessThan = 176, ULessThanEqual = 178, FOrdLessThan = 184,
    FOrdGreaterThan = 186, ShiftRightLogical = 194, ShiftLeftLogical = 196, BitwiseOr = 197,
    BitwiseAnd = 199, ControlBarrier = 224, LoopMerge = 246, SelectionMerge = 247, Label = 248,
    Branch = 249, BranchConditional = 250, Return = 253,
    GroupNonUniformFAdd = 350, GroupNonUniformFMax = 358,
};
}  // namespace op

namespace sc {  // storage classes
enum : uint32_t { Input = 1, Uniform = 2, Workgroup = 4, Function = 7, PushConstant = 9 };
}
namespace dec {  // decorations
enum : uint32_t {
    Block = 2, BufferBlock = 3, ArrayStride = 6, BuiltIn = 11, NonWritable = 24, Binding = 33,
    DescriptorSet = 34, Offset = 35, NoContraction = 42,
};
}
namespace builtin {
enum : uint32_t {
    NumWorkgroups = 24, WorkgroupId = 26, LocalInvocationId = 27, GlobalInvocationId = 28,
    SubgroupSize = 36, NumSubgroups = 38, SubgroupId = 40, SubgroupLocalInvocationId = 41,
};
}
namespace glsl {  // GLSL.std.450 extended instruction numbers
enum : uint32_t {
    FAbs = 4, Floor = 8, Sin = 13, Cos = 14, Tanh = 21, Exp = 27, InverseSqrt = 32, FMin = 37, UMin = 38, FMax = 40, UMax = 41,
    Fma = 50, PackHalf2x16 = 58, UnpackHalf2x16 = 62,
};
}
inline constexpr uint32_t kExecModelGLCompute = 5;
inline constexpr uint32_t kExecModeLocalSize = 17;
inline constexpr uint32_t kScopeWorkgroup = 2;
inline constexpr uint32_t kScopeSubgroup = 3;
inline constexpr uint32_t kGroupOpReduce = 0;
inline constexpr uint32_t kSemAcqRelWorkgroup = 0x8 | 0x100;  // AcquireRelease | WorkgroupMemory
inline constexpr uint32_t kMaxSubgroupsPerWg = kLocalSize / 8;  // 16 (supports SIMD8, 16, 32, 64)

// ---------------------------------------------------------------------------
// Typed SSA value DSL
// ---------------------------------------------------------------------------
enum class Ty : uint8_t { Void, Bool, U32, F32, V2F, V3U, V4U, V4F, Count };

inline constexpr Ty base_of(Ty t) {
    return t == Ty::V3U || t == Ty::V4U ? Ty::U32 : t == Ty::V2F || t == Ty::V4F ? Ty::F32 : t;
}
inline constexpr uint32_t lanes_of(Ty t) {
    return t == Ty::V2F ? 2 : t == Ty::V3U ? 3 : t == Ty::V4U || t == Ty::V4F ? 4 : 1;
}

class Module;

struct Val {
    Module* m = nullptr;
    uint32_t id = 0;
    Ty t = Ty::Void;
    Val operator[](uint32_t i) const;  // OpCompositeExtract
};

struct Ptr {
    uint32_t id;
    Ty t;
};

// A u32 operand that is either an SSA value or a literal (materialised as a constant when used).
struct U {
    U(Val v) : v(v), is_val(true) {}  // NOLINT(google-explicit-constructor)
    U(uint32_t l) : lit(l) {}          // NOLINT(google-explicit-constructor)
    Val v{};
    uint32_t lit = 0;
    bool is_val = false;
};

class Var {
public:
    Var(Module* m, Ptr p) : m_(m), p_(p) {}
    Val get() const;
    void set(Val v) const;
    void set(double lit) const;

private:
    Module* m_;
    Ptr p_;
};

class Buffer {
public:
    Buffer(Module* m, uint32_t var, Ty t) : m_(m), var_(var), t_(t) {}
    Ptr operator[](Val idx) const;
    Ptr operator[](uint32_t idx) const;

private:
    Module* m_;
    uint32_t var_;
    Ty t_;
};

class Shared {
public:
    Shared(Module* m, uint32_t var, Ty t) : m_(m), var_(var), t_(t) {}
    Ptr operator[](Val idx) const;
    Ptr operator[](uint32_t idx) const;

private:
    Module* m_;
    uint32_t var_;
    Ty t_;
};

struct PushField {
    const char* name;
    Ty t;
};

// ---------------------------------------------------------------------------
// Module builder (one GLCompute entry point "main" per module)
// ---------------------------------------------------------------------------
class Module {
public:
    explicit Module(const char* name, uint32_t local_x = kLocalSize)
        : name_(name), local_x_(local_x), use_subgroups_(tls_use_subgroups()) {
        for (auto& s : {&debug_, &annot_, &globals_, &fvars_, &body_}) s->reserve(512);
        body_.reserve(4096);
        glsl_ = new_id();
        void_ = type_id(Ty::Void);
        fn_type_ = new_id();
        inst(globals_, op::TypeFunction, {fn_type_, void_});
        main_ = new_id();
        inst_str(debug_, op::Name, {main_}, "main");
        entry_label_ = new_id();
    }
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;

    const char* name() const { return name_; }
    uint32_t num_bindings() const { return num_bindings_; }
    uint32_t push_bytes() const { return push_bytes_; }
    bool use_subgroups() const { return use_subgroups_; }

    // ---- ids / types ----------------------------------------------------------
    uint32_t new_id() { return bound_++; }

    uint32_t type_id(Ty t) {
        uint32_t& slot = types_[static_cast<int>(t)];
        if (slot) return slot;
        switch (t) {
            case Ty::Void: slot = new_id(); inst(globals_, op::TypeVoid, {slot}); break;
            case Ty::Bool: slot = new_id(); inst(globals_, op::TypeBool, {slot}); break;
            case Ty::U32: slot = new_id(); inst(globals_, op::TypeInt, {slot, 32, 0}); break;
            case Ty::F32: slot = new_id(); inst(globals_, op::TypeFloat, {slot, 32}); break;
            default: {
                const uint32_t comp = type_id(base_of(t));
                slot = new_id();
                inst(globals_, op::TypeVector, {slot, comp, lanes_of(t)});
            }
        }
        return slot;
    }

    uint32_t ptr_type(uint32_t storage, uint32_t type) {
        const uint64_t key = (static_cast<uint64_t>(storage) << 32) | type;
        auto it = ptr_types_.find(key);
        if (it != ptr_types_.end()) return it->second;
        const uint32_t id = new_id();
        inst(globals_, op::TypePointer, {id, storage, type});
        ptr_types_.emplace(key, id);
        return id;
    }

    Val cu(uint32_t v) {  // u32 constant
        return constant(Ty::U32, {static_cast<double>(v), 0, 0, 0});
    }
    Val cf(double v) {  // f32 constant (keyed on the double literal, rounded to fp32 when emitted)
        return constant(Ty::F32, {v, 0, 0, 0});
    }
    Val cvec(Ty t, std::array<double, 4> v) { return constant(t, v); }
    Val lit(Ty t, double v) {
        if (t == Ty::U32) return cu(static_cast<uint32_t>(v));
        if (t == Ty::F32) return cf(v);
        throw std::logic_error(std::string(name_) + ": no scalar literal for vector type");
    }
    Val as_u32(const U& u) { return u.is_val ? u.v : cu(u.lit); }

    // ---- emission -------------------------------------------------------------
    void emit(std::initializer_list<uint32_t> w, uint32_t opc) {
        if (terminated_) throw std::logic_error(std::string(name_) + ": emitting into a terminated block");
        inst(body_, opc, w);
    }

    Val op(uint32_t opc, Ty t, std::initializer_list<Val> args) {
        const uint32_t rid = new_id();
        const uint32_t tid = type_id(t);
        if (terminated_) throw std::logic_error(std::string(name_) + ": emitting into a terminated block");
        body_.push_back(((3u + static_cast<uint32_t>(args.size())) << 16) | opc);
        body_.push_back(tid);
        body_.push_back(rid);
        for (const Val& a : args) body_.push_back(a.id);
        if (exact_ && (opc == op::FAdd || opc == op::FSub || opc == op::FMul || opc == op::FNegate))
            inst(annot_, op::Decorate, {rid, dec::NoContraction});
        return {this, rid, t};
    }

    Val extract(Val v, uint32_t i) {
        if (i >= lanes_of(v.t) || lanes_of(v.t) < 2) throw std::logic_error(std::string(name_) + ": bad extract");
        const uint32_t rid = new_id();
        emit({type_id(base_of(v.t)), rid, v.id, i}, op::CompositeExtract);
        return {this, rid, base_of(v.t)};
    }

    Val ext(uint32_t inst_no, Ty t, std::initializer_list<Val> args) {
        const uint32_t rid = new_id();
        const uint32_t tid = type_id(t);
        if (terminated_) throw std::logic_error(std::string(name_) + ": emitting into a terminated block");
        body_.push_back(((5u + static_cast<uint32_t>(args.size())) << 16) | op::ExtInst);
        body_.push_back(tid);
        body_.push_back(rid);
        body_.push_back(glsl_);
        body_.push_back(inst_no);
        for (const Val& a : args) body_.push_back(a.id);
        return {this, rid, t};
    }

    // GLSL `precise`: forbid the driver from fusing mul+add into fma or reassociating
    // (needed for error-free transformations: Dekker TwoProduct, Cody-Waite).
    template <class F>
    void no_contraction(F&& body) {
        const bool prev = exact_;
        exact_ = true;
        body();
        exact_ = prev;
    }

    void label(uint32_t lid) {
        inst(body_, op::Label, {lid});
        terminated_ = false;
    }
    void branch(uint32_t target) {
        emit({target}, op::Branch);
        terminated_ = true;
    }
    void branch_cond(Val cond, uint32_t t, uint32_t f) {
        if (cond.t != Ty::Bool) throw std::logic_error(std::string(name_) + ": branch on non-bool");
        emit({cond.id, t, f}, op::BranchConditional);
        terminated_ = true;
    }

    // ---- memory ---------------------------------------------------------------
    Ptr access_chain(uint32_t base, uint32_t storage, Ty t, std::initializer_list<Val> idxs) {
        const uint32_t rid = new_id();
        const uint32_t pt = ptr_type(storage, type_id(t));
        if (terminated_) throw std::logic_error(std::string(name_) + ": emitting into a terminated block");
        body_.push_back(((4u + static_cast<uint32_t>(idxs.size())) << 16) | op::AccessChain);
        body_.push_back(pt);
        body_.push_back(rid);
        body_.push_back(base);
        for (const Val& i : idxs) body_.push_back(i.id);
        return {rid, t};
    }
    Val load(Ptr p) {
        const uint32_t rid = new_id();
        emit({type_id(p.t), rid, p.id}, op::Load);
        return {this, rid, p.t};
    }
    void store(Ptr p, Val v) {
        if (v.t != p.t) throw std::logic_error(std::string(name_) + ": store type mismatch");
        emit({p.id, v.id}, op::Store);
    }
    void store(Ptr p, double lit_v) { store(p, lit(p.t, lit_v)); }

    Var var(Ty t) {
        const uint32_t rid = new_id();
        inst(fvars_, op::Variable, {ptr_type(sc::Function, type_id(t)), rid, sc::Function});
        return Var(this, {rid, t});
    }
    Var var(Ty t, double init) {
        Var v = var(t);
        v.set(init);
        return v;
    }

    // `layout(std430, set=0, binding=N) buffer { T data[]; }` (SPIR-V 1.0 BufferBlock).
    Buffer buffer(uint32_t binding, Ty t, const char* nm, bool readonly = false) {
        const uint32_t elem = type_id(t);
        const uint32_t stride = t == Ty::V4F || t == Ty::V4U ? 16 : 4;
        const int ti = static_cast<int>(t);
        if (!rta_[ti]) {
            rta_[ti] = new_id();
            inst(globals_, op::TypeRuntimeArray, {rta_[ti], elem});
            inst(annot_, op::Decorate, {rta_[ti], dec::ArrayStride, stride});
        }
        // One struct per (type, readonly) so NonWritable member decorations never conflict.
        uint32_t& st = ssbo_[ti][readonly ? 1 : 0];
        if (!st) {
            st = new_id();
            inst(globals_, op::TypeStruct, {st, rta_[ti]});
            inst(annot_, op::Decorate, {st, dec::BufferBlock});
            inst(annot_, op::MemberDecorate, {st, 0, dec::Offset, 0});
            if (readonly) inst(annot_, op::MemberDecorate, {st, 0, dec::NonWritable});
        }
        const uint32_t var_id = new_id();
        inst(globals_, op::Variable, {ptr_type(sc::Uniform, st), var_id, sc::Uniform});
        inst(annot_, op::Decorate, {var_id, dec::DescriptorSet, 0});
        inst(annot_, op::Decorate, {var_id, dec::Binding, binding});
        inst_str(debug_, op::Name, {var_id}, nm);
        ++num_bindings_;
        return Buffer(this, var_id, t);
    }

    // `layout(push_constant) uniform PC { ... }` with 4-byte scalar members at 4*i.
    std::vector<Val> push_constants(std::initializer_list<PushField> fields) {
        if (push_var_) throw std::logic_error(std::string(name_) + ": push constants declared twice");
        std::vector<uint32_t> member_types;
        for (const auto& f : fields) member_types.push_back(type_id(f.t));
        const uint32_t st = new_id();
        globals_.push_back(((2u + static_cast<uint32_t>(member_types.size())) << 16) | op::TypeStruct);
        globals_.push_back(st);
        globals_.insert(globals_.end(), member_types.begin(), member_types.end());
        inst(annot_, op::Decorate, {st, dec::Block});
        uint32_t i = 0;
        for (const auto& f : fields) {
            inst(annot_, op::MemberDecorate, {st, i, dec::Offset, 4 * i});
            inst_str(debug_, op::MemberName, {st, i}, f.name);
            ++i;
        }
        push_var_ = new_id();
        inst(globals_, op::Variable, {ptr_type(sc::PushConstant, st), push_var_, sc::PushConstant});
        inst_str(debug_, op::Name, {push_var_}, "pc");
        push_bytes_ = 4 * static_cast<uint32_t>(fields.size());
        std::vector<Val> out;
        i = 0;
        for (const auto& f : fields) {
            const Val idx = cu(i++);
            out.push_back(load(access_chain(push_var_, sc::PushConstant, f.t, {idx})));
        }
        return out;
    }

    Shared shared(Ty t, uint32_t n, const char* nm) {
        const uint32_t elem = type_id(t);
        const uint32_t len = cu(n).id;
        const uint64_t key = (static_cast<uint64_t>(t) << 32) | n;
        auto it = arr_types_.find(key);
        uint32_t arr;
        if (it != arr_types_.end()) {
            arr = it->second;
        } else {
            arr = new_id();
            inst(globals_, op::TypeArray, {arr, elem, len});
            arr_types_.emplace(key, arr);
        }
        const uint32_t var_id = new_id();
        inst(globals_, op::Variable, {ptr_type(sc::Workgroup, arr), var_id, sc::Workgroup});
        inst_str(debug_, op::Name, {var_id}, nm);
        return Shared(this, var_id, t);
    }

    Val builtin(uint32_t which) {
        for (const auto& [w, v] : builtins_)
            if (w == which) return v;
        const uint32_t var_id = new_id();
        inst(globals_, op::Variable, {ptr_type(sc::Input, type_id(Ty::V3U)), var_id, sc::Input});
        inst(annot_, op::Decorate, {var_id, dec::BuiltIn, which});
        interface_.push_back(var_id);
        const Val v = load({var_id, Ty::V3U});
        builtins_.emplace_back(which, v);
        return v;
    }

    Val builtin_u32(uint32_t which) {
        for (const auto& [w, v] : builtins_)
            if (w == which) return v;
        if (which == builtin::SubgroupSize || which == builtin::NumSubgroups ||
            which == builtin::SubgroupId || which == builtin::SubgroupLocalInvocationId) {
            needs_subgroups_ = true;
        }
        const uint32_t var_id = new_id();
        inst(globals_, op::Variable, {ptr_type(sc::Input, type_id(Ty::U32)), var_id, sc::Input});
        inst(annot_, op::Decorate, {var_id, dec::BuiltIn, which});
        interface_.push_back(var_id);
        const Val v = load({var_id, Ty::U32});
        builtins_.emplace_back(which, v);
        return v;
    }

    Val subgroup_reduce(Val v, bool sum) {
        if (v.t != Ty::F32) throw std::logic_error(std::string(name_) + ": subgroup_reduce requires F32");
        needs_subgroups_ = true;
        const Val scope = cu(kScopeSubgroup);
        const uint32_t rid = new_id();
        const uint32_t opc = sum ? op::GroupNonUniformFAdd : op::GroupNonUniformFMax;
        emit({type_id(Ty::F32), rid, scope.id, kGroupOpReduce, v.id}, opc);
        return {this, rid, Ty::F32};
    }

    // ---- helpers --------------------------------------------------------------
    Val select(Val cond, Val a, Val b) { return op(op::Select, a.t, {cond, a, b}); }
    Val select(Val cond, Val a, double b) {
        const Val bv = lit(a.t, b);
        return select(cond, a, bv);
    }
    Val to_f32(Val u) { return op(op::ConvertUToF, u.t == Ty::U32 ? Ty::F32 : Ty::V4F, {u}); }
    Val to_u32(Val f) { return op(op::ConvertFToU, f.t == Ty::F32 ? Ty::U32 : Ty::V4U, {f}); }
    Val bitcast_f32(Val u) { return op(op::Bitcast, Ty::F32, {u}); }
    Val bitcast_u32(Val f) { return op(op::Bitcast, Ty::U32, {f}); }
    Val dot(Val a, Val b) { return op(op::Dot, Ty::F32, {a, b}); }
    Val vec(Ty t, std::initializer_list<Val> comps) { return op(op::CompositeConstruct, t, comps); }
    Val udiv(Val a, Val b) { return op(op::UDiv, a.t, {a, b}); }
    Val eq(Val a, Val b) { return op(op::IEqual, Ty::Bool, {a, b}); }
    Val eq(Val a, double b) {
        const Val bv = lit(a.t, b);
        return op(op::IEqual, Ty::Bool, {a, bv});
    }
    Val ne(Val a, double b) {
        const Val bv = lit(a.t, b);
        return op(op::INotEqual, Ty::Bool, {a, bv});
    }

    void barrier() {
        const Val s = cu(kScopeWorkgroup);
        const Val sem = cu(kSemAcqRelWorkgroup);
        emit({s.id, s.id, sem.id}, op::ControlBarrier);
    }

    template <class F>
    void if_(Val cond, F&& body) {
        const uint32_t then_l = new_id(), merge_l = new_id();
        emit({merge_l, 0}, op::SelectionMerge);
        branch_cond(cond, then_l, merge_l);
        label(then_l);
        body();
        branch(merge_l);
        label(merge_l);
    }

    // for (i = start; i < end; i += step) body(i)   (unsigned)
    template <class F>
    void for_range(U start, U end, U step, F&& body) {
        const Val s = as_u32(start);
        Var i = var(Ty::U32);
        i.set(s);
        const Val e = as_u32(end);
        const Val st = as_u32(step);
        const uint32_t header = new_id(), body_l = new_id(), cont = new_id(), merge = new_id();
        branch(header);
        label(header);
        const Val iv = i.get();
        const Val c = op(op::ULessThan, Ty::Bool, {iv, e});
        emit({merge, cont, 0}, op::LoopMerge);
        branch_cond(c, body_l, merge);
        label(body_l);
        body(iv);
        branch(cont);
        label(cont);
        const Val cur = i.get();
        i.set(op(op::IAdd, Ty::U32, {cur, st}));
        branch(header);
        label(merge);
    }

    // Workgroup tree reduction of `value` across kLocalSize invocations; every invocation gets the
    // result. Ends with a barrier so `sh` may be reused immediately.
    Val reduce(const Shared& sh, Val lid, Val value, bool sum);

    // ---- finalisation -----------------------------------------------------------
    std::vector<uint32_t> finish() {
        if (!terminated_) {
            emit({}, op::Return);
            terminated_ = true;
        }
        std::vector<uint32_t> w;
        w.reserve(64 + debug_.size() + annot_.size() + globals_.size() + fvars_.size() + body_.size());
        w.insert(w.end(), {kMagic, needs_subgroups_ ? kVersion1_3 : kVersion1_0, 0u, bound_, 0u});
        inst(w, op::Capability, {cap::Shader});
        if (needs_subgroups_) {
            inst(w, op::Capability, {cap::GroupNonUniform});
            inst(w, op::Capability, {cap::GroupNonUniformArithmetic});
        }
        inst_str(w, op::ExtInstImport, {glsl_}, "GLSL.std.450");
        inst(w, op::MemoryModel, {0, 1});  // Logical GLSL450
        {
            std::vector<uint32_t> ep{kExecModelGLCompute, main_};
            append_str(ep, "main");
            ep.insert(ep.end(), interface_.begin(), interface_.end());
            w.push_back(((1u + static_cast<uint32_t>(ep.size())) << 16) | op::EntryPoint);
            w.insert(w.end(), ep.begin(), ep.end());
        }
        inst(w, op::ExecutionMode, {main_, kExecModeLocalSize, local_x_, 1, 1});
        for (auto* s : {&debug_, &annot_, &globals_}) w.insert(w.end(), s->begin(), s->end());
        inst(w, op::Function, {void_, main_, 0, fn_type_});
        inst(w, op::Label, {entry_label_});
        w.insert(w.end(), fvars_.begin(), fvars_.end());
        w.insert(w.end(), body_.begin(), body_.end());
        inst(w, op::FunctionEnd, {});
        return w;
    }

private:
    static void inst(std::vector<uint32_t>& s, uint32_t opc, std::initializer_list<uint32_t> ops) {
        s.push_back(((1u + static_cast<uint32_t>(ops.size())) << 16) | opc);
        s.insert(s.end(), ops.begin(), ops.end());
    }
    // SPIR-V literal string: UTF-8, nul-terminated, zero-padded to a word boundary.
    static void append_str(std::vector<uint32_t>& s, const char* str) {
        const size_t n = std::strlen(str) + 1, words = (n + 3) / 4;
        const size_t at = s.size();
        s.resize(at + words, 0u);
        std::memcpy(s.data() + at, str, n);  // little-endian hosts (all Vulkan targets we build for)
    }
    static void inst_str(std::vector<uint32_t>& s, uint32_t opc, std::initializer_list<uint32_t> ops, const char* str) {
        const size_t at = s.size();
        s.push_back(0);
        s.insert(s.end(), ops.begin(), ops.end());
        append_str(s, str);
        s[at] = (static_cast<uint32_t>(s.size() - at) << 16) | opc;
    }

    Val constant(Ty t, std::array<double, 4> v) {
        std::array<uint64_t, 5> key{static_cast<uint64_t>(t), 0, 0, 0, 0};
        for (int i = 0; i < 4; ++i) std::memcpy(&key[1 + i], &v[i], 8);
        auto it = consts_.find(key);
        if (it != consts_.end()) return {this, it->second, t};
        const uint32_t tid = type_id(t);
        const uint32_t rid = new_id();
        if (t == Ty::U32) {
            if (!(v[0] >= 0.0 && v[0] < 4294967296.0)) throw std::logic_error("u32 constant out of range");
            inst(globals_, op::Constant, {tid, rid, static_cast<uint32_t>(v[0])});
        } else if (t == Ty::F32) {
            const float f = static_cast<float>(v[0]);
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            inst(globals_, op::Constant, {tid, rid, bits});
        } else if (t == Ty::V2F || t == Ty::V3U || t == Ty::V4U || t == Ty::V4F) {
            const uint32_t n = lanes_of(t);
            uint32_t comps[4];
            for (uint32_t i = 0; i < n; ++i) comps[i] = constant(base_of(t), {v[i], 0, 0, 0}).id;
            globals_.push_back(((3u + n) << 16) | op::ConstantComposite);
            globals_.push_back(tid);
            globals_.push_back(rid);
            globals_.insert(globals_.end(), comps, comps + n);
        } else {
            throw std::logic_error("unsupported constant type");
        }
        consts_.emplace(key, rid);
        return {this, rid, t};
    }

    const char* name_;
    uint32_t local_x_;
    uint32_t bound_ = 1;
    std::vector<uint32_t> debug_, annot_, globals_, fvars_, body_;
    std::vector<uint32_t> interface_;
    uint32_t types_[static_cast<int>(Ty::Count)] = {};
    uint32_t rta_[static_cast<int>(Ty::Count)] = {};
    uint32_t ssbo_[static_cast<int>(Ty::Count)][2] = {};
    std::map<uint64_t, uint32_t> ptr_types_, arr_types_;
    std::map<std::array<uint64_t, 5>, uint32_t> consts_;
    std::vector<std::pair<uint32_t, Val>> builtins_;
    uint32_t glsl_ = 0, void_ = 0, fn_type_ = 0, main_ = 0, entry_label_ = 0, push_var_ = 0;
    uint32_t num_bindings_ = 0, push_bytes_ = 0;
    bool terminated_ = false;
    bool exact_ = false;
    bool use_subgroups_ = false;
    bool needs_subgroups_ = false;
};

// ---- out-of-class DSL definitions -------------------------------------------------
inline Val Val::operator[](uint32_t i) const { return m->extract(*this, i); }
inline Val Var::get() const { return m_->load(p_); }
inline void Var::set(Val v) const { m_->store(p_, v); }
inline void Var::set(double lit_v) const { m_->store(p_, lit_v); }
inline Ptr Buffer::operator[](Val idx) const {
    const Val zero = m_->cu(0);
    return m_->access_chain(var_, sc::Uniform, t_, {zero, idx});
}
inline Ptr Buffer::operator[](uint32_t idx) const { return (*this)[m_->cu(idx)]; }
inline Ptr Shared::operator[](Val idx) const { return m_->access_chain(var_, sc::Workgroup, t_, {idx}); }
inline Ptr Shared::operator[](uint32_t idx) const { return (*this)[m_->cu(idx)]; }

namespace detail {
inline uint32_t pick(Ty t, uint32_t u_op, uint32_t f_op, uint32_t b_op = 0) {
    const Ty b = base_of(t);
    const uint32_t r = b == Ty::U32 ? u_op : b == Ty::F32 ? f_op : b_op;
    if (!r) throw std::logic_error("SPIR-V DSL: operator not defined for this type");
    return r;
}
inline Val bin(Val a, Val b, uint32_t u_op, uint32_t f_op, uint32_t b_op = 0) {
    if (a.t != b.t) throw std::logic_error("SPIR-V DSL: operand type mismatch");
    return a.m->op(pick(a.t, u_op, f_op, b_op), a.t, {a, b});
}
inline Val cmp(Val a, Val b, uint32_t u_op, uint32_t f_op) {
    if (a.t != b.t) throw std::logic_error("SPIR-V DSL: operand type mismatch");
    return a.m->op(pick(a.t, u_op, f_op), Ty::Bool, {a, b});
}
}  // namespace detail

// Literal operands are materialised as constants of the other operand's type *after* that operand
// was emitted (same id order as the reference Python emitter this builder replaced).
#define WG_SPV_BIN(OPER, U_OP, F_OP, B_OP)                                                       \
    inline Val operator OPER(Val a, Val b) { return detail::bin(a, b, U_OP, F_OP, B_OP); }     \
    inline Val operator OPER(Val a, double b) { return detail::bin(a, a.m->lit(a.t, b), U_OP, F_OP, B_OP); } \
    inline Val operator OPER(double a, Val b) { return detail::bin(b.m->lit(b.t, a), b, U_OP, F_OP, B_OP); }
WG_SPV_BIN(+, op::IAdd, op::FAdd, 0)
WG_SPV_BIN(-, op::ISub, op::FSub, 0)
WG_SPV_BIN(/, 0, op::FDiv, 0)
WG_SPV_BIN(%, op::UMod, 0, 0)
WG_SPV_BIN(&, op::BitwiseAnd, 0, op::LogicalAnd)
WG_SPV_BIN(|, op::BitwiseOr, 0, op::LogicalOr)
WG_SPV_BIN(>>, op::ShiftRightLogical, 0, 0)
WG_SPV_BIN(<<, op::ShiftLeftLogical, 0, 0)
#undef WG_SPV_BIN
inline Val operator*(Val a, Val b) {
    if (a.t == Ty::V4F && b.t == Ty::F32) return a.m->op(op::VectorTimesScalar, Ty::V4F, {a, b});
    return detail::bin(a, b, op::IMul, op::FMul);
}
inline Val operator*(Val a, double b) {
    if (a.t == Ty::V4F) return a * a.m->cf(b);
    return detail::bin(a, a.m->lit(a.t, b), op::IMul, op::FMul);
}
inline Val operator*(double a, Val b) { return detail::bin(b.m->lit(b.t, a), b, op::IMul, op::FMul); }
inline Val operator-(Val a) { return a.m->op(op::FNegate, a.t, {a}); }
inline Val operator<(Val a, Val b) { return detail::cmp(a, b, op::ULessThan, op::FOrdLessThan); }
inline Val operator<(Val a, double b) { return a < a.m->lit(a.t, b); }
inline Val operator>(Val a, Val b) { return detail::cmp(a, b, op::UGreaterThan, op::FOrdGreaterThan); }
inline Val operator>(Val a, double b) { return a > a.m->lit(a.t, b); }

inline Val Module::reduce(const Shared& sh, Val lid, Val value, bool sum) {
    if (use_subgroups_) {
        const Val sg_id = builtin_u32(builtin::SubgroupId);
        const Val sg_lane = builtin_u32(builtin::SubgroupLocalInvocationId);
        const Val num_sg = builtin_u32(builtin::NumSubgroups);
        const Val sg_sz = builtin_u32(builtin::SubgroupSize);
        const Val sg_val = subgroup_reduce(value, sum);
        if_(eq(sg_lane, 0), [&] { store(sh[sg_id], sg_val); });
        barrier();  // publishes all subgroup partials (and psh in attention)
        const Var acc2 = var(Ty::F32, sum ? 0.0 : -1.0e30);
        for_range(sg_lane, num_sg, sg_sz, [&](Val k) {
            const Val v = load(sh[k]);
            const Val a = acc2.get();
            acc2.set(sum ? (a + v) : ext(glsl::FMax, Ty::F32, {a, v}));
        });
        const Val out = subgroup_reduce(acc2.get(), sum);
        barrier();  // allows sh to be reused immediately by caller
        return out;
    }
    store(sh[lid], value);
    barrier();
    for (uint32_t s = kLocalSize / 2; s > 0; s /= 2) {
        const Val c = lid < s;
        if_(c, [&] {
            const Val a = load(sh[lid]);
            const Val hi = lid + s;
            const Val b = load(sh[hi]);
            const Val r = sum ? a + b : ext(glsl::FMax, Ty::F32, {a, b});
            store(sh[lid], r);
        });
        barrier();
    }
    const Val zero = cu(0);
    const Val out = load(sh[zero]);
    barrier();
    return out;
}

// ---------------------------------------------------------------------------
// Kernels. Statements are split so that every instruction is emitted in a defined order
// (C++ leaves the evaluation order of sibling operands unspecified).
// ---------------------------------------------------------------------------
inline constexpr double kNegBig = -1.0e30;  // "minus infinity" that never produces inf-inf = NaN

// gid.x + gid.y * (numWorkgroups.x * kLocalSize): 2D grid for > 65535 workgroups
inline Val linear_invocation(Module& m) {
    const Val gid = m.builtin(builtin::GlobalInvocationId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val g0 = gid[0];
    const Val g1 = gid[1];
    const Val n0 = nwg[0];
    const Val span = n0 * kLocalSize;
    const Val off = g1 * span;
    return g0 + off;
}

// wg.x + wg.y * numWorkgroups.x
inline Val linear_workgroup(Module& m, Val wg, Val nwg) {
    const Val w0 = wg[0];
    const Val w1 = wg[1];
    const Val n0 = nwg[0];
    const Val off = w1 * n0;
    return w0 + off;
}

inline std::vector<uint32_t> k_rmsnorm_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("rmsnorm_f32");
    const Buffer x = m.buffer(0, Ty::F32, "x", true);
    const Buffer w = m.buffer(1, Ty::F32, "w", true);
    const Buffer y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"n", Ty::U32}, {"eps", Ty::F32}});
    const Shared sh = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val row = m.builtin(builtin::WorkgroupId)[0];
    const Val n = pc[0];
    const Val base = row * n;
    const Var acc = m.var(Ty::F32, 0.0);
    m.for_range(lid, n, kLocalSize, [&](Val i) {
        const Val v = m.load(x[base + i]);
        const Val a = acc.get();
        acc.set(m.ext(glsl::Fma, Ty::F32, {v, v, a}));
    });
    const Val total = m.reduce(sh, lid, acc.get(), true);
    const Val nf = m.to_f32(n);
    const Val mean = total / nf;
    const Val arg = mean + pc[1];
    const Val inv = m.ext(glsl::InverseSqrt, Ty::F32, {arg});
    m.for_range(lid, n, kLocalSize, [&](Val i) {
        const Ptr dst = y[base + i];
        const Val xv = m.load(x[base + i]);
        const Val t = xv * inv;
        const Val wv = m.load(w[i]);
        m.store(dst, t * wv);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_silu_mul_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("silu_mul_f32");
    const Buffer gate = m.buffer(0, Ty::F32, "gate", true);
    const Buffer up = m.buffer(1, Ty::F32, "up", true);
    const Buffer out = m.buffer(2, Ty::F32, "out");
    const auto pc = m.push_constants({{"n", Ty::U32}});
    const Val idx = linear_invocation(m);
    m.if_(idx < pc[0], [&] {
        const Val g = m.load(gate[idx]);
        const Val ng = -g;
        const Val e = m.ext(glsl::Exp, Ty::F32, {ng});
        const Val den = e + 1.0;
        const Val s = g / den;
        const Ptr dst = out[idx];
        const Val u = m.load(up[idx]);
        m.store(dst, s * u);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_gelu_mul_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gelu_mul_f32");
    const Buffer gate = m.buffer(0, Ty::F32, "gate", true);
    const Buffer up = m.buffer(1, Ty::F32, "up", true);
    const Buffer out = m.buffer(2, Ty::F32, "out");
    const auto pc = m.push_constants({{"n", Ty::U32}});
    const Val idx = linear_invocation(m);
    m.if_(idx < pc[0], [&] {
        const Val g = m.load(gate[idx]);
        const Val g2 = g * g;
        const Val g3 = g2 * g;
        const Val inner_raw = (g + (g3 * 0.044715)) * 0.7978845608028654;
        const Val inner = m.ext(glsl::FMin, Ty::F32, {m.ext(glsl::FMax, Ty::F32, {inner_raw, m.cf(-10.0f)}), m.cf(10.0f)});
        const Val th = m.ext(glsl::Tanh, Ty::F32, {inner});
        const Val gelu = (g * 0.5) * (th + 1.0);
        const Ptr dst = out[idx];
        const Val u = m.load(up[idx]);
        m.store(dst, gelu * u);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_gemv_f16_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gemv_f16_gguf");
    const Buffer W = m.buffer(0, Ty::U32, "W", true);
    const Buffer x = m.buffer(1, Ty::V4F, "x", true);
    const Buffer y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"M", Ty::U32}, {"K", Ty::U32}, {"accumulate", Ty::U32}});
    const Shared sh = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val row = linear_workgroup(m, wg, nwg);
    const Val tok = wg[2];
    const Val valid = row < pc[0];
    const Val rowc = m.select(valid, row, 0.0);
    const Val k4 = pc[1] >> 2u;
    const Val row_w = rowc * (k4 << 1u);
    const Val xoff = tok * k4;
    const Val yrow = (tok * pc[0]) + row;
    const Var acc = m.var(Ty::F32, 0.0);
    m.for_range(lid, k4, kLocalSize, [&](Val j) {
        const Val wi = row_w + (j << 1u);
        const Val lo2 = m.ext(glsl::UnpackHalf2x16, Ty::V2F, {m.load(W[wi])});
        const Val hi2 = m.ext(glsl::UnpackHalf2x16, Ty::V2F, {m.load(W[wi + 1u])});
        const Val wv = m.vec(Ty::V4F, {lo2[0], lo2[1], hi2[0], hi2[1]});
        const Val xv = m.load(x[xoff + j]);
        acc.set(acc.get() + m.dot(wv, xv));
    });
    const Val total = m.reduce(sh, lid, acc.get(), true);
    const Val first = m.eq(lid, 0);
    m.if_(first & valid, [&] {
        const Val c = m.ne(pc[2], 0);
        const Val yv = m.load(y[yrow]);
        const Val prev = m.select(c, yv, 0.0);
        const Ptr dst = y[yrow];
        m.store(dst, total + prev);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline constexpr double kTwoPi = 6.283185307179586;
inline constexpr double kTwoPiC1 = 6.25;         // 25/4: 5 significant bits -> k*C1 exact for k < 2^19
inline constexpr double kTwoPiC2 = 0.033203125;  // 17/512: 5 significant bits -> k*C2 exact for k < 2^19
inline constexpr double kTwoPiC3 = kTwoPi - kTwoPiC1 - kTwoPiC2;  // ~ -1.78e-5
inline constexpr double kTwoPiInv = 1.0 / kTwoPi;
inline constexpr double kPi = 3.141592653589793;
inline constexpr double kVeltkamp = 4097.0;      // 2^12 + 1 splits a 24-bit significand into 12 + 12 bits

// NeoX/HF rotate_half RoPE, in place: x[h*hd + i] pairs with x[h*hd + i + hd/2].
// angle_i = pos * inv_freq_i, inv_freq_i = theta^(-2i/hd). A GPU `pow` is only a few-ulp accurate and
// one ulp of inv_freq times pos = 32k is already ~2e-3 rad, so the host computes inv_freq in double and
// passes it as an fp32 (hi, lo) pair. The shader forms pos * (hi + lo) in double-float (Dekker
// TwoProduct, Veltkamp split) and reduces it to [-pi, pi] with a 3-constant Cody-Waite step before
// Sin/Cos (Vulkan only specifies them inside [-pi, pi]). Every op of the chain is NoContraction.
// Accurate to ~1e-6 rad for pos < 2^21.
inline std::vector<uint32_t> k_rope_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("rope_f32");
    const Buffer x = m.buffer(0, Ty::F32, "x");
    const Buffer fr = m.buffer(1, Ty::F32, "freqs", true);
    const auto pc = m.push_constants({{"pos", Ty::U32}, {"head_dim", Ty::U32}, {"num_heads", Ty::U32}});
    const Val idx = linear_invocation(m);
    const Val half = pc[1] >> 1;
    const Val npairs = pc[2] * half;
    m.if_(idx < npairs, [&] {
        const Val h = m.udiv(idx, half);
        const Val i = idx % half;
        const Val hb = h * pc[1];
        const Val base = hb + i;
        const Val hi = m.load(fr[i << 1]);
        const Val i2 = i << 1;
        const Val lo = m.load(fr[i2 + 1]);
        const Val p = m.to_f32(pc[0]);  // exact: pos < 2^24
        Val r{};
        m.no_contraction([&] {
            auto split = [&](Val a) {
                const Val c = a * kVeltkamp;
                const Val t = c - a;
                const Val ah = c - t;
                return std::pair<Val, Val>{ah, a - ah};
            };
            const Val ph = p * hi;
            const auto [p_h, p_l] = split(p);
            const auto [f_h, f_l] = split(hi);
            const Val e1 = p_h * f_h;
            const Val e2 = e1 - ph;
            const Val e3 = p_h * f_l;
            const Val e4 = e2 + e3;
            const Val e5 = p_l * f_h;
            const Val e6 = e4 + e5;
            const Val e7 = p_l * f_l;
            const Val pe = e6 + e7;  // p*hi == ph + pe exactly
            const Val plo = p * lo;
            const Val ang_lo = pe + plo;
            auto reduce = [&](Val k) {
                const Val a1 = k * kTwoPiC1;
                const Val b1 = ph - a1;
                const Val a2 = k * kTwoPiC2;
                const Val b2 = b1 - a2;
                const Val a3 = k * kTwoPiC3;
                const Val b3 = ang_lo - a3;
                return b2 + b3;
            };
            // fp32 ph * (1/2pi) is off by up to ~1/64 of a period near 2^21, so floor() can pick the
            // adjacent k and leave |r| up to ~0.1 rad past pi: step k once and reduce again.
            const Val q = ph * kTwoPiInv;
            const Val qh = q + 0.5;
            Val k = m.ext(glsl::Floor, Ty::F32, {qh});
            const Val r0 = reduce(k);
            const Val over = r0 > kPi;
            const Val kp = k + 1.0;
            k = m.select(over, kp, k);
            const Val under = r0 < -kPi;
            const Val km = k - 1.0;
            k = m.select(under, km, k);
            r = reduce(k);
        });
        const Val c = m.ext(glsl::Cos, Ty::F32, {r});
        const Val s = m.ext(glsl::Sin, Ty::F32, {r});
        const Val x0 = m.load(x[base]);
        const Val x1 = m.load(x[base + half]);
        {
            const Ptr dst = x[base];
            const Val a = x0 * c;
            const Val b = x1 * s;
            m.store(dst, a - b);
        }
        {
            const Ptr dst = x[base + half];
            const Val a = x0 * s;
            const Val b = x1 * c;
            m.store(dst, a + b);
        }
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// y[t,M] (+)= W[M,K] x[t,K]; K % 4 == 0, t = WorkgroupId.z. One workgroup per (row, token), vec4 loads,
// shared tree reduction.
inline std::vector<uint32_t> k_gemv_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gemv_f32");
    const Buffer W = m.buffer(0, Ty::V4F, "W", true);
    const Buffer x = m.buffer(1, Ty::V4F, "x", true);
    const Buffer y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"M", Ty::U32}, {"K", Ty::U32}, {"accumulate", Ty::U32}});
    const Shared sh = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val row = linear_workgroup(m, wg, nwg);
    const Val tok = wg[2];
    const Val valid = row < pc[0];
    const Val rowc = m.select(valid, row, 0.0);  // keep the whole workgroup in uniform control flow
    const Val k4 = pc[1] >> 2;
    const Val base = rowc * k4;
    const Val xoff = tok * k4;
    const Val yrow = (tok * pc[0]) + row;
    const Var acc = m.var(Ty::F32, 0.0);
    m.for_range(lid, k4, kLocalSize, [&](Val j) {
        const Val a = acc.get();
        const Val wv = m.load(W[base + j]);
        const Val xv = m.load(x[xoff + j]);
        const Val d = m.dot(wv, xv);
        acc.set(a + d);
    });
    const Val total = m.reduce(sh, lid, acc.get(), true);
    const Val first = m.eq(lid, 0);
    m.if_(first & valid, [&] {
        const Val c = m.ne(pc[2], 0);
        const Val yv = m.load(y[yrow]);
        const Val prev = m.select(c, yv, 0.0);
        const Ptr dst = y[yrow];
        m.store(dst, total + prev);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

enum class Q4Fmt { F32Scale, GgufQ4_0, GgufQ4_1 };

// Exact IEEE fp16 -> fp32 of the low 16 bits of `h` (u32; upper bits ignored), for every half pattern.
// GLSL.std.450 UnpackHalf2x16 may flush fp16 subnormals to zero, which would zero tiny GGUF d/m
// scales; this matches fp16_to_f32 in vulkan_kernels.hpp bit for bit:
//   e == 0  : +-mant * 2^-24 (ConvertUToF of mant < 2^10 and a power-of-two scale are exact, and the
//             result is >= 2^-24, an fp32 normal, so no fp32 denormal is ever produced)
//   e == 31 : sign | 0x7F800000 | mant << 13      (inf / NaN, payload kept)
//   else    : sign | (e + 112) << 23 | mant << 13
inline Val half_to_f32(Module& m, Val h) {
    const Val e = (h >> 10) & 31.0;
    const Val mant = h & 1023.0;
    const Val sign = (h & 32768.0) << 16;
    const Val mbits = mant << 13;
    const Val en = (e + 112.0) << 23;
    const Val norm = sign | en | mbits;
    const Val infnan = (sign | 2139095040.0) | mbits;  // 0x7F800000
    const Val sub_f = m.to_f32(mant) * 0x1.0p-24;
    const Val sub = m.op(op::Bitcast, Ty::U32, {sub_f}) | sign;
    const Val hi = m.select(m.eq(e, 31), infnan, norm);
    return m.bitcast_f32(m.select(m.eq(e, 0), sub, hi));
}

// y[M] (+)= dequant(Wq)[M,K] x[K]; K % 32 == 0. Element j (0..15) of a block is the low nibble of qs[j],
// element j+16 the high nibble (ggml order).
//   F32Scale (gemv_q4_0):       20 B = f32 d | qs[16];        w = (q - 8) * d
//   GgufQ4_0 (gemv_q4_0_gguf):  18 B = fp16 d | qs[16];       w = (q - 8) * d   (ggml block_q4_0)
//   GgufQ4_1 (gemv_q4_1_gguf):  20 B = fp16 d | fp16 m | qs;  w = q * d + m     (ggml block_q4_1)
// Weights are read as a u32 SSBO: 20-byte blocks are word aligned; an 18-byte block g starts at byte
// 18g = word (9g >> 1) plus (g & 1) half-words, so each lane funnel-shifts its qs words out of
// 32-bit aligned loads and takes d from the low or high half of the first word.
//
// One workgroup computes R = kQ4_0RowsPerGroup consecutive rows. LPB lanes share a block, each owning
// 4/LPB qs words, so a warp/SIMD reads contiguous qs words, one broadcast scale per block and
// contiguous x. Each lane loads its x slice once per block and reuses it, in registers, for all R rows
// (R accumulators). The R x kLocalSize partials are then summed in shared memory in two stages.
inline std::vector<uint32_t> k_gemv_q4(Q4Fmt fmt, uint32_t* nb_out = nullptr, uint32_t* pb = nullptr) {
    Module m(fmt == Q4Fmt::F32Scale ? "gemv_q4_0" : fmt == Q4Fmt::GgufQ4_0 ? "gemv_q4_0_gguf" : "gemv_q4_1_gguf");
    const Buffer W = m.buffer(0, Ty::U32, "Wq", true);
    const Buffer x = m.buffer(1, Ty::V4F, "x", true);
    const Buffer y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"M", Ty::U32}, {"K", Ty::U32}, {"accumulate", Ty::U32}});
    constexpr uint32_t R = kQ4_0RowsPerGroup, T = kLocalSize / R, LPB = kQ4LanesPerBlock, WPL = 4 / LPB;
    constexpr uint32_t BW = kQ4_0BlockWords;  // words per 20-byte block (F32Scale and GgufQ4_1)
    static_assert((R & (R - 1)) == 0 && R <= kLocalSize && (LPB == 1 || LPB == 2 || LPB == 4));
    constexpr auto log2u = [](uint32_t v) { uint32_t r = 0; while (v > 1) v >>= 1, ++r; return r; };
    // Row partials live at sh[r*STRIDE + lid]; the +T pad puts the T lanes of each of the rows a
    // 32-wide warp/SIMD reads in stage 1 on distinct banks.
    constexpr uint32_t STRIDE = kLocalSize + T;
    const Shared sh = m.shared(Ty::F32, m.use_subgroups() ? (R * kMaxSubgroupsPerWg) : (R * STRIDE), "part");
    const Shared sh2 = m.use_subgroups() ? sh : m.shared(Ty::F32, kLocalSize, "part2");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val row0 = linear_workgroup(m, wg, nwg) * R;
    const Val nb = pc[1] >> 5;
    // GGUF formats are batched (token = WorkgroupId.z); the repacked gemv_q4_0 keeps its single-token SPIR-V.
    const bool batched = fmt != Q4Fmt::F32Scale;
    Val xoff{}, yoff{};
    if (batched) {
        const Val tok = wg[2];
        xoff = tok * (pc[1] >> 2);
        yoff = tok * pc[0];
    }
    // Lane `sub` of a block owns qs words w0..w0+WPL-1, i.e. elements 4w..4w+3 (low nibbles, x vec4
    // 8b+w) and 16+4w..16+4w+3 (high nibbles, x vec4 8b+4+w). kLocalSize/LPB blocks per pass.
    const Val sub = lid & (LPB - 1);
    const Val blk = lid >> log2u(LPB);
    const Val w0 = sub * WPL;
    const Val sh_lo = m.cvec(Ty::V4U, {0, 8, 16, 24});
    const Val sh_hi = m.cvec(Ty::V4U, {4, 12, 20, 28});
    const Val mask = m.cvec(Ty::V4U, {15, 15, 15, 15});
    const Val eight = m.cvec(Ty::V4F, {8.0, 8.0, 8.0, 8.0});
    const Val last = pc[0] - 1;
    // Per-row base: in words for 20-byte blocks, in blocks for the 18-byte GGUF Q4_0 layout.
    Val rbase[R];
    for (uint32_t r = 0; r < R; ++r) {
        const Val rr = row0 + r;
        const Val rowc = m.ext(glsl::UMin, Ty::U32, {rr, last});  // tail rows re-read the last row; never stored
        const Val rb = rowc * nb;
        rbase[r] = fmt == Q4Fmt::GgufQ4_0 ? rb : rb * BW;
    }
    Var accs[R] = {m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0),
                   m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0)};
    static_assert(R == 8, "accs initialiser assumes 8 rows per workgroup");
    m.for_range(blk, nb, kLocalSize / LPB, [&](Val b) {
        Val xb = (b << 3) + w0;
        if (batched) xb = xb + xoff;
        Val xs[WPL][2];
        for (uint32_t j = 0; j < WPL; ++j) {
            xs[j][0] = m.load(x[xb + j]);
            const Val xh = xb + (4 + j);
            xs[j][1] = m.load(x[xh]);
        }
        Val sx{};  // Q4_1: sum of this lane's 4*2*WPL x values (m * sum(x) term)
        if (fmt == Q4Fmt::GgufQ4_1) {
            Val s4 = xs[0][0] + xs[0][1];
            for (uint32_t j = 1; j < WPL; ++j) {
                s4 = s4 + xs[j][0];
                s4 = s4 + xs[j][1];
            }
            sx = m.dot(s4, m.cvec(Ty::V4F, {1.0, 1.0, 1.0, 1.0}));
        }
        Val bw{}, qo{};
        if (fmt != Q4Fmt::GgufQ4_0) {
            bw = b * BW;
            qo = (bw + 1) + w0;
        }
        for (uint32_t r = 0; r < R; ++r) {
            Val d{}, mn{};
            Val qw[WPL];
            if (fmt == Q4Fmt::GgufQ4_0) {
                const Val g = rbase[r] + b;      // global block index
                const Val g9 = g * 9u;
                const Val wi = g9 >> 1;          // word holding d (byte 18g = 4*wi + 2*(g&1))
                const Val odd = g & 1u;
                const Val s16 = odd << 4;        // 0 or 16: bit offset of the block inside word wi
                const Val ns = 16.0 - s16;       // 16 or 0
                const Val dw = m.load(W[wi]);
                const Val dh = dw >> s16;
                d = half_to_f32(m, dh);
                const Val wb = wi + w0;
                const Var w0_var = m.var(Ty::U32);
                w0_var.set(dw);
                // Only load W[wb] when odd == 0 and w0 != 0 (25% of cases);
                // when odd == 1, qs starts at W[wi + 1 + w0] (4-byte aligned, words[0] unused);
                // when w0 == 0, W[wb] == W[wi] == dw (already in register).
                m.if_(m.eq(odd, 0) & m.ne(w0, 0), [&] {
                    w0_var.set(m.load(W[wb]));
                });
                Val words[WPL + 1];
                words[0] = w0_var.get();
                for (uint32_t k = 1; k <= WPL; ++k) words[k] = m.load(W[wb + k]);
                for (uint32_t j = 0; j < WPL; ++j) {
                    // qs word j of this lane = bytes [2 + 4*(w0+j), 6 + 4*(w0+j)) of the block
                    const Val lo16 = words[j] >> 16u;
                    const Val lo = lo16 >> s16;
                    const Val hi = words[j + 1] << ns;
                    qw[j] = lo | hi;
                }
            } else {
                const Val hdr = m.load(W[rbase[r] + bw]);
                if (fmt == Q4Fmt::F32Scale) {
                    d = m.bitcast_f32(hdr);
                } else {
                    d = half_to_f32(m, hdr);
                    const Val mh = hdr >> 16u;
                    mn = half_to_f32(m, mh);
                }
            }
            Val t{};
            for (uint32_t j = 0; j < WPL; ++j) {
                if (fmt != Q4Fmt::GgufQ4_0) {  // word-aligned qs: load just before unpacking
                    const Val ro = rbase[r] + qo;
                    qw[j] = m.load(W[ro + j]);
                }
                const Val q = qw[j];
                const Val qv = m.vec(Ty::V4U, {q, q, q, q});
                Val lo = m.to_f32((qv >> sh_lo) & mask);
                if (fmt != Q4Fmt::GgufQ4_1) lo = lo - eight;
                Val hi = m.to_f32((qv >> sh_hi) & mask);
                if (fmt != Q4Fmt::GgufQ4_1) hi = hi - eight;
                const Val dl = m.dot(lo, xs[j][0]);
                const Val dh = m.dot(hi, xs[j][1]);
                const Val tj = dl + dh;
                t = j == 0 ? tj : t + tj;
            }
            Val a = accs[r].get();
            if (fmt == Q4Fmt::GgufQ4_1) a = m.ext(glsl::Fma, Ty::F32, {mn, sx, a});
            accs[r].set(m.ext(glsl::Fma, Ty::F32, {d, t, a}));
        }
    });
    if (m.use_subgroups()) {
        const Val sg_id = m.builtin_u32(builtin::SubgroupId);
        const Val sg_lane = m.builtin_u32(builtin::SubgroupLocalInvocationId);
        const Val num_sg = m.builtin_u32(builtin::NumSubgroups);
        for (uint32_t r = 0; r < R; ++r) {
            const Val sg_sum = m.subgroup_reduce(accs[r].get(), true);
            m.if_(m.eq(sg_lane, 0), [&] {
                const Ptr dst = sh[static_cast<double>(r * kMaxSubgroupsPerWg) + sg_id];
                m.store(dst, sg_sum);
            });
        }
        m.barrier();
        const Val row = row0 + lid;
        const Val c1 = lid < R;
        const Val c2 = row < pc[0];
        m.if_(c1 & c2, [&] {
            const Val b2 = lid * kMaxSubgroupsPerWg;
            const Var tot = m.var(Ty::F32, 0.0);
            m.for_range(0u, num_sg, 1u, [&](Val s) { tot.set(tot.get() + m.load(sh[b2 + s])); });
            const Val c = m.ne(pc[2], 0);
            const Val yrow = batched ? row + yoff : row;
            const Val yv = m.load(y[yrow]);
            const Val prev = m.select(c, yv, 0.0);
            m.store(y[yrow], tot.get() + prev);
        });
    } else {
        for (uint32_t r = 0; r < R; ++r) {
            const Ptr dst = sh[static_cast<double>(r * STRIDE) + lid];
            m.store(dst, accs[r].get());
        }
        m.barrier();
        // stage 1: lane t sums row t/T's partials p, p+T, ..., p+(R-1)T (p = t%T) -> sh2[t]
        const Val rr = lid >> log2u(T);
        const Val p = lid & (T - 1);
        const Val base = (rr * STRIDE) + p;
        Val s = m.load(sh[base]);
        for (uint32_t i = 1; i < R; ++i) s = s + m.load(sh[base + i * T]);
        m.store(sh2[lid], s);
        m.barrier();
        // stage 2: lane r < R sums the T stage-1 sums of row row0 + r
        const Val row = row0 + lid;
        const Val c1 = lid < R;
        const Val c2 = row < pc[0];
        m.if_(c1 & c2, [&] {
            const Val b2 = lid * T;
            Val tot = m.load(sh2[b2]);
            for (uint32_t i = 1; i < T; ++i) tot = tot + m.load(sh2[b2 + i]);
            const Val c = m.ne(pc[2], 0);
            const Val yrow = batched ? row + yoff : row;
            const Val yv = m.load(y[yrow]);
            const Val prev = m.select(c, yv, 0.0);
            const Ptr dst = y[yrow];
            m.store(dst, tot + prev);
        });
    }
    if (nb_out) *nb_out = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// ---------------------------------------------------------------------------
// Row-tiled batched GEMM scaffold for the Q8_0 / Q4_K / Q6_K GGUF kernels (same tiling as k_gemv_q4):
//   y[t, M] (+)= dequant(W)[M, K] x[t, K],  t = WorkgroupId.z, K % block_elems == 0.
// R = kQ4_0RowsPerGroup rows per workgroup; LPB lanes share a block (kLocalSize / LPB blocks per pass).
// load_x(xb, sub) loads the lane's x slice of the block whose first vec4 is x[xb] (once per block,
// reused from registers for the R rows); row_dot(g, sub, xstate, acc) returns acc + the lane's partial
// dot of global block g of one row. W is the raw GGUF tensor as a u32 SSBO (size padded to 4 bytes).
// ---------------------------------------------------------------------------
template <uint32_t R = kQ4_0RowsPerGroup, class LoadX, class RowDot>
inline std::vector<uint32_t> k_gemv_tiled(const char* name, uint32_t block_elems, uint32_t lpb, LoadX&& load_x,
                                          RowDot&& row_dot, uint32_t* nb_out, uint32_t* pb) {
    Module m(name);
    const Buffer W = m.buffer(0, Ty::U32, "Wq", true);
    const Buffer x = m.buffer(1, Ty::V4F, "x", true);
    const Buffer y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"M", Ty::U32}, {"K", Ty::U32}, {"accumulate", Ty::U32}});
    constexpr uint32_t T = kLocalSize / R, STRIDE = kLocalSize + T;
    constexpr auto log2u = [](uint32_t v) { uint32_t r = 0; while (v > 1) v >>= 1, ++r; return r; };
    if ((lpb & (lpb - 1)) || lpb > kLocalSize || (block_elems & (block_elems - 1)))
        throw std::logic_error(std::string(name) + ": lanes per block and block size must be powers of two");
    const Shared sh = m.shared(Ty::F32, m.use_subgroups() ? (R * kMaxSubgroupsPerWg) : (R * STRIDE), "part");
    const Shared sh2 = m.use_subgroups() ? sh : m.shared(Ty::F32, kLocalSize, "part2");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val row0 = linear_workgroup(m, wg, nwg) * R;
    const Val tok = wg[2];
    const Val xoff = tok * (pc[1] >> 2);
    const Val yoff = tok * pc[0];
    const Val nb = pc[1] >> log2u(block_elems);
    const Val sub = lpb == 1 ? m.cu(0) : lid & (lpb - 1);
    const Val blk = lid >> log2u(lpb);
    const Val last = pc[0] - 1;
    Val rbase[R];
    for (uint32_t r = 0; r < R; ++r) {
        const Val rr = row0 + r;
        const Val rowc = m.ext(glsl::UMin, Ty::U32, {rr, last});  // tail rows re-read the last row; never stored
        rbase[r] = rowc * nb;
    }
    std::vector<Var> accs;
    for (uint32_t r = 0; r < R; ++r) accs.push_back(m.var(Ty::F32, 0.0));
    m.for_range(blk, nb, kLocalSize / lpb, [&](Val b) {
        const Val bx = b * (block_elems / 4);
        const Val xb = bx + xoff;
        const auto xs = load_x(m, x, xb, sub);
        for (uint32_t r = 0; r < R; ++r) {
            const Val g = rbase[r] + b;
            const Val a = accs[r].get();
            accs[r].set(row_dot(m, W, g, sub, xs, a));
        }
    });
    if (m.use_subgroups()) {
        const Val sg_id = m.builtin_u32(builtin::SubgroupId);
        const Val sg_lane = m.builtin_u32(builtin::SubgroupLocalInvocationId);
        const Val num_sg = m.builtin_u32(builtin::NumSubgroups);
        for (uint32_t r = 0; r < R; ++r) {
            const Val sg_sum = m.subgroup_reduce(accs[r].get(), true);
            m.if_(m.eq(sg_lane, 0), [&] {
                const Ptr dst = sh[static_cast<double>(r * kMaxSubgroupsPerWg) + sg_id];
                m.store(dst, sg_sum);
            });
        }
        m.barrier();
        const Val row = row0 + lid;
        const Val c1 = lid < R;
        const Val c2 = row < pc[0];
        m.if_(c1 & c2, [&] {
            const Val b2 = lid * kMaxSubgroupsPerWg;
            const Var tot = m.var(Ty::F32, 0.0);
            m.for_range(0u, num_sg, 1u, [&](Val s) { tot.set(tot.get() + m.load(sh[b2 + s])); });
            const Val c = m.ne(pc[2], 0);
            const Val yrow = row + yoff;
            const Val yv = m.load(y[yrow]);
            const Val prev = m.select(c, yv, 0.0);
            m.store(y[yrow], tot.get() + prev);
        });
    } else {
        for (uint32_t r = 0; r < R; ++r) {
            const Ptr dst = sh[static_cast<double>(r * STRIDE) + lid];
            m.store(dst, accs[r].get());
        }
        m.barrier();
        const Val rr = lid >> log2u(T);
        const Val p = lid & (T - 1);
        const Val base = (rr * STRIDE) + p;
        Val s = m.load(sh[base]);
        for (uint32_t i = 1; i < R; ++i) s = s + m.load(sh[base + i * T]);
        m.store(sh2[lid], s);
        m.barrier();
        const Val row = row0 + lid;
        const Val c1 = lid < R;
        const Val c2 = row < pc[0];
        m.if_(c1 & c2, [&] {
            const Val b2 = lid * T;
            Val tot = m.load(sh2[b2]);
            for (uint32_t i = 1; i < T; ++i) tot = tot + m.load(sh2[b2 + i]);
            const Val c = m.ne(pc[2], 0);
            const Val yrow = row + yoff;
            const Val yv = m.load(y[yrow]);
            const Val prev = m.select(c, yv, 0.0);
            const Ptr dst = y[yrow];
            m.store(dst, tot + prev);
        });
    }
    if (nb_out) *nb_out = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline Val u4c(Module& m, uint32_t v) { return m.cvec(Ty::V4U, {double(v), double(v), double(v), double(v)}); }
inline Val f4c(Module& m, double v) { return m.cvec(Ty::V4F, {v, v, v, v}); }

// Signed int8 in the low byte of each lane (upper bits ignored) -> exact float: ((b + 128) & 255) - 128.
inline Val s8_to_f32(Module& m, Val v) {
    if (v.t == Ty::V4U) {
        const Val biased = (v + u4c(m, 128)) & u4c(m, 255);
        return m.to_f32(biased) - f4c(m, 128.0);
    }
    const Val biased = (v + 128.0) & 255.0;
    return m.to_f32(biased) - 128.0;
}

// 32-bit little-endian load of bytes [A, A+4) of W where A = 4*w + 2*odd (A % 4 is 0 or 2; sh = 16*odd).
// Reads W[w + 1] too, so the caller guarantees it lies inside the (4-byte padded) tensor.
inline Val load_u32_half_aligned(Module& m, const Buffer& W, Val w, Val sh) {
    const Val lo = m.load(W[w]) >> sh;
    const Val w1 = w + 1;
    const Val hi0 = m.load(W[w1]) << 16u;
    const Val ns = 16.0 - sh;
    const Val hi = hi0 << ns;  // sh = 0: (v << 16) << 16 = 0 (a single shift by 32 is undefined in SPIR-V)
    return lo | hi;
}

// GGUF Q8_0, 34-byte blocks (fp16 d | int8 qs[32]): w = d * qs[j]. Block g starts at byte 34g = word
// (17g >> 1) plus (g & 1) half-words (same parity trick as the 18-byte Q4_0). LPB = 2 lanes per block,
// lane `sub` owns qs words 4sub..4sub+3 (elements 16sub..16sub+15, x vec4 xb + 4sub + j).
inline std::vector<uint32_t> k_gemv_q8_0_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    struct XS { Val v[4]; };
    auto load_x = [](Module& m, const Buffer& x, Val xb, Val sub) {
        XS s;
        const Val base = xb + (sub << 2u);
        for (uint32_t j = 0; j < 4; ++j) s.v[j] = m.load(x[base + j]);
        return s;
    };
    auto row_dot = [](Module& m, const Buffer& W, Val g, Val sub, const XS& xs, Val acc) {
        const Val g17 = g * 17u;
        const Val wi = g17 >> 1u;      // word holding d (byte 34g = 4*wi + 2*(g&1))
        const Val odd = g & 1u;
        const Val s16 = odd << 4u;     // 0 or 16: bit offset of the block inside word wi
        const Val ns = 16.0 - s16;     // 16 or 0
        const Val dw = m.load(W[wi]);
        const Val d = half_to_f32(m, dw >> s16);
        const Val wb = wi + (sub << 2u);
        Val words[5];
        for (uint32_t k = 0; k <= 4; ++k) words[k] = m.load(W[wb + k]);  // max wi + 8: inside the block
        const Val shv = m.cvec(Ty::V4U, {0, 8, 16, 24});
        Val t{};
        for (uint32_t j = 0; j < 4; ++j) {
            const Val lo16 = words[j] >> 16u;
            const Val lo = lo16 >> s16;
            const Val hi = words[j + 1] << ns;
            const Val q = lo | hi;  // qs bytes 4(4sub+j) .. +3 of the block
            const Val qv = m.vec(Ty::V4U, {q, q, q, q});
            const Val sv = s8_to_f32(m, qv >> shv);
            const Val dj = m.dot(sv, xs.v[j]);
            t = j == 0 ? dj : t + dj;
        }
        return m.ext(glsl::Fma, Ty::F32, {d, t, acc});
    };
    return k_gemv_tiled("gemv_q8_0_gguf", 32, 2, load_x, row_dot, nb, pb);
}

// GGUF Q4_K, 144-byte super-blocks of 256 (always word aligned): fp16 d | fp16 dmin | scales[12] | qs[128].
// Chunk j (0..3) of 64 elements: qs[32j + l] low nibble -> element 64j + l (sub-block 2j), high nibble ->
// element 64j + 32 + l (sub-block 2j + 1); w = d * sc[is] * q - dmin * m[is] with (sc, m) =
// get_scale_min_k4(is, scales). LPB = 8: lane sub -> j = sub >> 1, half h = sub & 1 owns l = 16h..16h+15.
inline std::vector<uint32_t> k_gemv_q4_k_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gemv_q4_k_gguf");
    const Buffer W = m.buffer(0, Ty::V4U, "Wq", true);
    const Buffer x = m.buffer(1, Ty::V4F, "x", true);
    const Buffer y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"M", Ty::U32}, {"K", Ty::U32}, {"accumulate", Ty::U32}});
    const Shared sh = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val row_in_wg = lid >> 6u;
    const Val lane = lid & 63u;
    const Val sub = lane & 7u;
    const Val blk0 = lane >> 3u;
    const Val row = (linear_workgroup(m, wg, nwg) * kQ4KRowsPerGroup) + row_in_wg;
    const Val tok = wg[2];
    const Val valid = row < pc[0];
    const Val rowc = m.select(valid, row, 0.0);
    const Val nblk = pc[1] >> 8u;
    const Val rbase = rowc * nblk;
    const Val xoff = tok * (pc[1] >> 2u);
    const Val yoff = tok * pc[0];
    const Val j = sub >> 1u;
    const Val h = sub & 1u;
    const Val is0 = j << 1u;
    const Val is1 = is0 + 1u;
    const Val x_sub = (j << 4u) + (h << 2u);
    const Val shl = m.cvec(Ty::V4U, {0, 8, 16, 24});
    const Val shh = m.cvec(Ty::V4U, {4, 12, 20, 28});
    const Val mask = u4c(m, 15);
    const Val one = f4c(m, 1.0);
    const Var acc = m.var(Ty::F32, 0.0);
    m.for_range(blk0, nblk, 8u, [&](Val b) {
        const Val bw9 = (rbase + b) * 9u;
        const Val hdr = m.load(W[bw9]);
        const Val qs4 = m.load(W[(bw9 + 1u) + sub]);
        const Val d = half_to_f32(m, hdr[0]);
        const Val dmin = half_to_f32(m, hdr[0] >> 16u);
        const Val s0 = hdr[1];
        const Val s1 = hdr[2];
        const Val s2 = hdr[3];
        auto byte = [&](Val k) {
            const Val c4 = k < 4.0;
            const Val c8 = k < 8.0;
            const Val w = m.select(c4, s0, m.select(c8, s1, s2));
            const Val shb = (k & 3u) << 3u;
            return (w >> shb) & 255.0;
        };
        auto scale_min = [&](Val is) {
            const Val a = byte(is);
            const Val b4 = byte(is + 4u);
            const Val c = byte((is + 4u) & 7u);
            const Val lowj = is < 4.0;
            const Val sc_hi = (b4 & 15u) | ((c >> 6u) << 4u);
            const Val m_hi = (b4 >> 4u) | ((a >> 6u) << 4u);
            const Val sc = m.select(lowj, a & 63u, sc_hi);
            const Val mn = m.select(lowj, b4 & 63u, m_hi);
            return std::pair<Val, Val>{m.to_f32(sc), m.to_f32(mn)};
        };
        const auto [sc0, m0] = scale_min(is0);
        const auto [sc1, m1] = scale_min(is1);
        const Val xl = (xoff + (b << 6u)) + x_sub;
        Val dlo{}, dhi{}, sl{}, shh_v{};
        for (uint32_t i = 0; i < 4; ++i) {
            const Val q = qs4[i];
            const Val qv = m.vec(Ty::V4U, {q, q, q, q});
            const Val xlo = m.load(x[xl + i]);
            const Val xhi = m.load(x[xl + (8 + i)]);
            const Val lo = m.to_f32((qv >> shl) & mask);
            const Val hi = m.to_f32((qv >> shh) & mask);
            const Val a = m.dot(lo, xlo);
            const Val bv = m.dot(hi, xhi);
            dlo = i == 0 ? a : dlo + a;
            dhi = i == 0 ? bv : dhi + bv;
            sl = i == 0 ? xlo : sl + xlo;
            shh_v = i == 0 ? xhi : shh_v + xhi;
        }
        const Val sxlo = m.dot(sl, one);
        const Val sxhi = m.dot(shh_v, one);
        const Val tq = (sc0 * dlo) + (sc1 * dhi);
        const Val tm = (m0 * sxlo) + (m1 * sxhi);
        const Val a1 = m.ext(glsl::Fma, Ty::F32, {d, tq, acc.get()});
        const Val nd = -dmin;
        acc.set(m.ext(glsl::Fma, Ty::F32, {nd, tm, a1}));
    });
    if (m.use_subgroups()) {
        const Val sg_sz = m.builtin_u32(builtin::SubgroupSize);
        m.if_(sg_sz < 65.0, [&] {
            const Val sg_sum = m.subgroup_reduce(acc.get(), true);
            const Val sg_lane = m.builtin_u32(builtin::SubgroupLocalInvocationId);
            const Val sg_in_row = m.udiv(lane, sg_sz);
            const Val n_sg_row = m.ext(glsl::UMax, Ty::U32, {m.udiv(m.cu(64u), sg_sz), m.cu(1u)});
            m.if_(m.eq(sg_lane, 0), [&] {
                m.store(sh[(row_in_wg * 8u) + sg_in_row], sg_sum);
            });
            m.barrier();
            m.if_(m.eq(lane, 0) & valid, [&] {
                const Var tot = m.var(Ty::F32, 0.0);
                const Val base = row_in_wg * 8u;
                m.for_range(0u, n_sg_row, 1u, [&](Val s) { tot.set(tot.get() + m.load(sh[base + s])); });
                const Val c = m.ne(pc[2], 0);
                const Val yrow = yoff + row;
                const Val prev = m.select(c, m.load(y[yrow]), 0.0);
                m.store(y[yrow], tot.get() + prev);
            });
        });
        m.if_(sg_sz > 64.0, [&] {
            m.store(sh[lid], acc.get());
            m.barrier();
            for (uint32_t s = 32; s > 0; s >>= 1) {
                m.if_(lane < static_cast<double>(s), [&] {
                    m.store(sh[lid], m.load(sh[lid]) + m.load(sh[lid + s]));
                });
                m.barrier();
            }
            m.if_(m.eq(lane, 0) & valid, [&] {
                const Val tot = m.load(sh[lid]);
                const Val c = m.ne(pc[2], 0);
                const Val yrow = yoff + row;
                const Val prev = m.select(c, m.load(y[yrow]), 0.0);
                m.store(y[yrow], tot + prev);
            });
        });
    } else {
        m.store(sh[lid], acc.get());
        m.barrier();
        for (uint32_t s = 32; s > 0; s >>= 1) {
            m.if_(lane < static_cast<double>(s), [&] {
                m.store(sh[lid], m.load(sh[lid]) + m.load(sh[lid + s]));
            });
            m.barrier();
        }
        m.if_(m.eq(lane, 0) & valid, [&] {
            const Val tot = m.load(sh[lid]);
            const Val c = m.ne(pc[2], 0);
            const Val yrow = yoff + row;
            const Val prev = m.select(c, m.load(y[yrow]), 0.0);
            m.store(y[yrow], tot + prev);
        });
    }
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_gemv_q4_k_gguf_mt(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gemv_q4_k_gguf_mt");
    const Buffer W = m.buffer(0, Ty::V4U, "Wq", true);
    const Buffer x = m.buffer(1, Ty::V4F, "x", true);
    const Buffer y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"M", Ty::U32}, {"K", Ty::U32}, {"T", Ty::U32}, {"accumulate", Ty::U32}, {"y_stride", Ty::U32}, {"y_row0", Ty::U32}});
    const Shared sh = m.shared(Ty::F32, 4u * kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val row_in_wg = lid >> 6u;
    const Val lane = lid & 63u;
    const Val sub = lane & 7u;
    const Val blk0 = lane >> 3u;
    const Val row = (linear_workgroup(m, wg, nwg) * kQ4KRowsPerGroup) + row_in_wg;
    const Val tok0 = wg[2] << 2u;
    const Val T = pc[2];
    const Val valid = row < pc[0];
    const Val rowc = m.select(valid, row, 0.0);
    const Val nblk = pc[1] >> 8u;
    const Val rbase = rowc * nblk;
    const Val k4 = pc[1] >> 2u;
    const Val tlast = T - 1u;
    Val xoffs[4];
    for (uint32_t ti = 0; ti < 4; ++ti) {
        const Val tok_i = m.ext(glsl::UMin, Ty::U32, {tok0 + ti, tlast});
        xoffs[ti] = tok_i * k4;
    }
    const Val j = sub >> 1u;
    const Val h = sub & 1u;
    const Val is0 = j << 1u;
    const Val is1 = is0 + 1u;
    const Val x_sub = (j << 4u) + (h << 2u);
    const Val shl = m.cvec(Ty::V4U, {0, 8, 16, 24});
    const Val shh = m.cvec(Ty::V4U, {4, 12, 20, 28});
    const Val mask = u4c(m, 15);
    Var acc[4] = {m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0)};
    m.for_range(blk0, nblk, 8u, [&](Val b) {
        const Val bw9 = (rbase + b) * 9u;
        const Val hdr = m.load(W[bw9]);
        const Val qs4 = m.load(W[(bw9 + 1u) + sub]);
        const Val d = half_to_f32(m, hdr[0]);
        const Val dmin = half_to_f32(m, hdr[0] >> 16u);
        const Val s0 = hdr[1];
        const Val s1 = hdr[2];
        const Val s2 = hdr[3];
        auto byte = [&](Val k) {
            const Val c4 = k < 4.0;
            const Val c8 = k < 8.0;
            const Val w = m.select(c4, s0, m.select(c8, s1, s2));
            const Val shb = (k & 3u) << 3u;
            return (w >> shb) & 255.0;
        };
        auto scale_min = [&](Val is) {
            const Val a = byte(is);
            const Val b4 = byte(is + 4u);
            const Val c = byte((is + 4u) & 7u);
            const Val lowj = is < 4.0;
            const Val sc_hi = (b4 & 15u) | ((c >> 6u) << 4u);
            const Val m_hi = (b4 >> 4u) | ((a >> 6u) << 4u);
            const Val sc = m.select(lowj, a & 63u, sc_hi);
            const Val mn = m.select(lowj, b4 & 63u, m_hi);
            return std::pair<Val, Val>{m.to_f32(sc), m.to_f32(mn)};
        };
        const auto [sc0, m0] = scale_min(is0);
        const auto [sc1, m1] = scale_min(is1);
        const Val ds0 = d * sc0, ds1 = d * sc1;
        const Val dm0 = (-dmin) * m0, dm1 = (-dmin) * m1;
        const Val vds0 = m.vec(Ty::V4F, {ds0, ds0, ds0, ds0});
        const Val vds1 = m.vec(Ty::V4F, {ds1, ds1, ds1, ds1});
        const Val vdm0 = m.vec(Ty::V4F, {dm0, dm0, dm0, dm0});
        const Val vdm1 = m.vec(Ty::V4F, {dm1, dm1, dm1, dm1});
        const Val xrel = (b << 6u) + x_sub;
        for (uint32_t i = 0; i < 4; ++i) {
            const Val q = qs4[i];
            const Val qv = m.vec(Ty::V4U, {q, q, q, q});
            const Val lo = m.to_f32((qv >> shl) & mask);
            const Val hi = m.to_f32((qv >> shh) & mask);
            const Val wlo = m.ext(glsl::Fma, Ty::V4F, {lo, vds0, vdm0});
            const Val whi = m.ext(glsl::Fma, Ty::V4F, {hi, vds1, vdm1});
            const Val xi0 = xrel + i;
            const Val xi1 = xrel + (8u + i);
            for (uint32_t ti = 0; ti < 4; ++ti) {
                const Val xlo = m.load(x[xoffs[ti] + xi0]);
                const Val xhi = m.load(x[xoffs[ti] + xi1]);
                acc[ti].set((acc[ti].get() + m.dot(wlo, xlo)) + m.dot(whi, xhi));
            }
        }
    });
    for (uint32_t ti = 0; ti < 4; ++ti) m.store(sh[(ti * kLocalSize) + lid], acc[ti].get());
    m.barrier();
    m.if_(lane < 32.0, [&] {
        for (uint32_t ti = 0; ti < 4; ++ti) {
            const Val p = (ti * kLocalSize) + lid;
            m.store(sh[p], m.load(sh[p]) + m.load(sh[p + 32u]));
        }
    });
    m.barrier();
    m.if_((lane < 4.0) & valid, [&] {
        const Val tok = tok0 + lane;
        m.if_(tok < T, [&] {
            const Val base = (lane * kLocalSize) + (row_in_wg << 6u);
            const Var tot = m.var(Ty::F32, 0.0);
            m.for_range(0u, 32u, 1u, [&](Val s) { tot.set(tot.get() + m.load(sh[base + s])); });
            const Val c = m.ne(pc[3], 0);
            const Val yrow = (tok * pc[4]) + (pc[5] + row);
            const Val prev = m.select(c, m.load(y[yrow]), 0.0);
            m.store(y[yrow], tot.get() + prev);
        });
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_gemv_q6_k_gguf_mt(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gemv_q6_k_gguf_mt");
    const Buffer W = m.buffer(0, Ty::U32, "Wq", true);
    const Buffer x = m.buffer(1, Ty::V4F, "x", true);
    const Buffer y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"M", Ty::U32}, {"K", Ty::U32}, {"T", Ty::U32}, {"accumulate", Ty::U32}, {"y_stride", Ty::U32}, {"y_row0", Ty::U32}});
    const Shared sh = m.shared(Ty::F32, 4u * kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val row_in_wg = lid >> 5u;
    const Val lane = lid & 31u;
    const Val row = (linear_workgroup(m, wg, nwg) * kQ6KRowsPerGroup) + row_in_wg;
    const Val tok0 = wg[2] << 2u;
    const Val T = pc[2];
    const Val valid = row < pc[0];
    const Val rowc = m.select(valid, row, 0.0);
    const Val nblk = pc[1] >> 8u;
    const Val rbase = rowc * nblk;
    const Val k4 = pc[1] >> 2u;
    const Val tlast = T - 1u;
    Val xoffs[4];
    for (uint32_t ti = 0; ti < 4; ++ti) {
        const Val tok_i = m.ext(glsl::UMin, Ty::U32, {tok0 + ti, tlast});
        xoffs[ti] = tok_i * k4;
    }
    const Val sub = lane & 15u;
    const Val blk0 = lane >> 4u;
    const Val n = sub >> 3u;
    const Val lq = sub & 7u;
    const Val ra = (n << 4u) + lq;
    const Val rb = ra + 8u;
    const Val rh = ((n << 3u) + lq) + 32u;
    const Val rs = (n << 1u) + 48u;
    const Val is8 = (lq >> 2u) << 3u;
    const Val is16 = is8 + 16u;
    const Val x_sub = (n << 5u) + lq;
    const Val shv = m.cvec(Ty::V4U, {0, 8, 16, 24});
    const Val m15 = u4c(m, 15), m3 = u4c(m, 3), c2 = u4c(m, 2), c4 = u4c(m, 4), c6 = u4c(m, 6);
    const Val off = f4c(m, 32.0);
    Var acc[4] = {m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0)};
    m.for_range(blk0, nblk, 2u, [&](Val b) {
        const Val A = (rbase + b) * 210u;
        const Val wbase = A >> 2u;
        const Val shb = (A & 2u) << 3u;
        const Val ns = 16.0 - shb;
        auto ld = [&](Val rel_word) { return load_u32_half_aligned(m, W, wbase + rel_word, shb); };
        const Val dw = m.load(W[wbase + 52u]) >> shb;
        const Val d = half_to_f32(m, dw);
        const Val sw0 = m.load(W[wbase + rs]);
        const Val sw1 = m.load(W[(wbase + rs) + 1u]);
        const Val sw2 = m.load(W[(wbase + rs) + 2u]);
        const Val S0 = (sw0 >> shb) | ((sw1 << 16u) << ns);
        const Val S1 = (sw1 >> shb) | ((sw2 << 16u) << ns);
        const Val ds0 = d * s8_to_f32(m, S0 >> is8);
        const Val ds2 = d * s8_to_f32(m, S0 >> is16);
        const Val ds4 = d * s8_to_f32(m, S1 >> is8);
        const Val ds6 = d * s8_to_f32(m, S1 >> is16);
        const Val qla = ld(ra);
        const Val qlb = ld(rb);
        const Val qh = ld(rh);
        const Val av = m.vec(Ty::V4U, {qla, qla, qla, qla}) >> shv;
        const Val bv = m.vec(Ty::V4U, {qlb, qlb, qlb, qlb}) >> shv;
        const Val hv = m.vec(Ty::V4U, {qh, qh, qh, qh}) >> shv;
        const Val q1 = (av & m15) | ((hv & m3) << c4);
        const Val q2 = (bv & m15) | (((hv >> c2) & m3) << c4);
        const Val q3 = ((av >> c4) & m15) | (((hv >> c4) & m3) << c4);
        const Val q4 = ((bv >> c4) & m15) | (((hv >> c6) & m3) << c4);
        const Val w0 = (m.to_f32(q1) - off) * m.vec(Ty::V4F, {ds0, ds0, ds0, ds0});
        const Val w1 = (m.to_f32(q2) - off) * m.vec(Ty::V4F, {ds2, ds2, ds2, ds2});
        const Val w2 = (m.to_f32(q3) - off) * m.vec(Ty::V4F, {ds4, ds4, ds4, ds4});
        const Val w3 = (m.to_f32(q4) - off) * m.vec(Ty::V4F, {ds6, ds6, ds6, ds6});
        const Val xrel = (b << 6u) + x_sub;
        for (uint32_t ti = 0; ti < 4; ++ti) {
            const Val xn = xoffs[ti] + xrel;
            const Val s01 = m.dot(w0, m.load(x[xn])) + m.dot(w1, m.load(x[xn + 8u]));
            const Val s23 = m.dot(w2, m.load(x[xn + 16u])) + m.dot(w3, m.load(x[xn + 24u]));
            acc[ti].set(acc[ti].get() + (s01 + s23));
        }
    });
    for (uint32_t ti = 0; ti < 4; ++ti) m.store(sh[(ti * kLocalSize) + lid], acc[ti].get());
    m.barrier();
    m.if_((lane < 4.0) & valid, [&] {
        const Val tok = tok0 + lane;
        m.if_(tok < T, [&] {
            const Val base = (lane * kLocalSize) + (row_in_wg << 5u);
            const Var tot = m.var(Ty::F32, 0.0);
            m.for_range(0u, 32u, 1u, [&](Val s) { tot.set(tot.get() + m.load(sh[base + s])); });
            const Val c = m.ne(pc[3], 0);
            const Val yrow = (tok * pc[4]) + (pc[5] + row);
            const Val prev = m.select(c, m.load(y[yrow]), 0.0);
            m.store(y[yrow], tot.get() + prev);
        });
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_gemv_q4_0_gguf_mt(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gemv_q4_0_gguf_mt");
    const Buffer W = m.buffer(0, Ty::U32, "Wq", true);
    const Buffer x = m.buffer(1, Ty::V4F, "x", true);
    const Buffer y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"M", Ty::U32}, {"K", Ty::U32}, {"T", Ty::U32}, {"accumulate", Ty::U32}, {"y_stride", Ty::U32}, {"y_row0", Ty::U32}});
    const Shared sh = m.shared(Ty::F32, 4u * kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val row_in_wg = lid >> 6u;
    const Val lane = lid & 63u;
    const Val sub = lane & 1u;
    const Val blk0 = lane >> 1u;
    const Val w0 = sub << 1u;
    const Val row = (linear_workgroup(m, wg, nwg) * 2u) + row_in_wg;
    const Val tok0 = wg[2] << 2u;
    const Val T = pc[2];
    const Val valid = row < pc[0];
    const Val rowc = m.select(valid, row, 0.0);
    const Val nblk = pc[1] >> 5u;
    const Val rbase = rowc * nblk;
    const Val k4 = pc[1] >> 2u;
    const Val tlast = T - 1u;
    Val xoffs[4];
    for (uint32_t ti = 0; ti < 4; ++ti) {
        const Val tok_i = m.ext(glsl::UMin, Ty::U32, {tok0 + ti, tlast});
        xoffs[ti] = tok_i * k4;
    }
    const Val sh_lo = m.cvec(Ty::V4U, {0, 8, 16, 24});
    const Val sh_hi = m.cvec(Ty::V4U, {4, 12, 20, 28});
    const Val mask = u4c(m, 15);
    const Val eight = f4c(m, 8.0);
    Var acc[4] = {m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0), m.var(Ty::F32, 0.0)};
    m.for_range(blk0, nblk, 32u, [&](Val b) {
        const Val g = rbase + b;
        const Val g9 = g * 9u;
        const Val wi = g9 >> 1u;
        const Val odd = g & 1u;
        const Val s16 = odd << 4u;
        const Val dw = m.load(W[wi]);
        const Val d = half_to_f32(m, dw >> s16);
        const Val vd = m.vec(Ty::V4F, {d, d, d, d});
        const Val wb = wi + w0;
        const Val w_a = m.load(W[wb]);
        const Val w_b = m.load(W[wb + 1u]);
        const Val w_c = m.load(W[wb + 2u]);
        const Val q0 = m.select(m.ne(odd, 0u), w_b, (w_a >> 16u) | (w_b << 16u));
        const Val q1 = m.select(m.ne(odd, 0u), w_c, (w_b >> 16u) | (w_c << 16u));
        const Val qv0 = m.vec(Ty::V4U, {q0, q0, q0, q0});
        const Val qv1 = m.vec(Ty::V4U, {q1, q1, q1, q1});
        const Val wlo0 = (m.to_f32((qv0 >> sh_lo) & mask) - eight) * vd;
        const Val whi0 = (m.to_f32((qv0 >> sh_hi) & mask) - eight) * vd;
        const Val wlo1 = (m.to_f32((qv1 >> sh_lo) & mask) - eight) * vd;
        const Val whi1 = (m.to_f32((qv1 >> sh_hi) & mask) - eight) * vd;
        const Val xrel = (b << 3u) + w0;
        for (uint32_t ti = 0; ti < 4; ++ti) {
            const Val xb = xoffs[ti] + xrel;
            const Val s0 = m.dot(wlo0, m.load(x[xb])) + m.dot(whi0, m.load(x[xb + 4u]));
            const Val s1 = m.dot(wlo1, m.load(x[xb + 1u])) + m.dot(whi1, m.load(x[xb + 5u]));
            acc[ti].set(acc[ti].get() + (s0 + s1));
        }
    });
    for (uint32_t ti = 0; ti < 4; ++ti) m.store(sh[(ti * kLocalSize) + lid], acc[ti].get());
    m.barrier();
    m.if_(lane < 32.0, [&] {
        for (uint32_t ti = 0; ti < 4; ++ti) {
            const Val p = (ti * kLocalSize) + lid;
            m.store(sh[p], m.load(sh[p]) + m.load(sh[p + 32u]));
        }
    });
    m.barrier();
    m.if_((lane < 4.0) & valid, [&] {
        const Val tok = tok0 + lane;
        m.if_(tok < T, [&] {
            const Val base = (lane * kLocalSize) + (row_in_wg << 6u);
            const Var tot = m.var(Ty::F32, 0.0);
            m.for_range(0u, 32u, 1u, [&](Val s) { tot.set(tot.get() + m.load(sh[base + s])); });
            const Val c = m.ne(pc[3], 0);
            const Val yrow = (tok * pc[4]) + (pc[5] + row);
            const Val prev = m.select(c, m.load(y[yrow]), 0.0);
            m.store(y[yrow], tot.get() + prev);
        });
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}
//   fp16 d (2B) | fp16 dmin (2B) | scales[12] (3w) | qh[32] (8w) | qs[128] (32w).
// Identical to Q4_K plus 5th bit from qh[l]: bit (2j) for low nibble (element 64j+l), bit (2j+1) for high nibble.
inline std::vector<uint32_t> k_gemv_q5_k_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    struct XS { Val lo[4], hi[4], sxlo, sxhi, is0, is1, qoff, qhoff, sh0, sh1; };
    auto load_x = [](Module& m, const Buffer& x, Val xb, Val sub) {
        XS s;
        const Val j = sub >> 1u;
        const Val h = sub & 1u;
        const Val xl = (xb + (j << 4u)) + (h << 2u);
        const Val one = f4c(m, 1.0);
        Val sl{}, shh{};
        for (uint32_t i = 0; i < 4; ++i) {
            s.lo[i] = m.load(x[xl + i]);
            const Val xh = xl + (8 + i);
            s.hi[i] = m.load(x[xh]);
            sl = i == 0 ? s.lo[i] : sl + s.lo[i];
            shh = i == 0 ? s.hi[i] : shh + s.hi[i];
        }
        s.sxlo = m.dot(sl, one);
        s.sxhi = m.dot(shh, one);
        s.is0 = j << 1u;
        s.is1 = s.is0 + 1u;
        s.qhoff = (h << 2u) + 4u;
        s.qoff = (j << 3u) + (h << 2u) + 12u;
        s.sh0 = j << 1u;
        s.sh1 = s.sh0 + 1u;
        return s;
    };
    auto row_dot = [](Module& m, const Buffer& W, Val g, Val /*sub*/, const XS& xs, Val acc) {
        const Val bw = g * 44u;
        const Val w0 = m.load(W[bw]);
        const Val d = half_to_f32(m, w0);
        const Val dmin = half_to_f32(m, w0 >> 16u);
        const Val s0 = m.load(W[bw + 1u]);
        const Val s1 = m.load(W[bw + 2u]);
        const Val s2 = m.load(W[bw + 3u]);
        auto byte = [&](Val k) {
            const Val c4 = k < 4.0;
            const Val c8 = k < 8.0;
            const Val w = m.select(c4, s0, m.select(c8, s1, s2));
            const Val sh = (k & 3u) << 3u;
            return (w >> sh) & 255.0;
        };
        auto scale_min = [&](Val is) {
            const Val a = byte(is);
            const Val b = byte(is + 4u);
            const Val is4 = is + 4u;
            const Val c = byte(is4 & 7u);
            const Val lowj = is < 4.0;
            const Val sc_hi = (b & 15u) | ((c >> 6u) << 4u);
            const Val m_hi = (b >> 4u) | ((a >> 6u) << 4u);
            const Val sc = m.select(lowj, a & 63u, sc_hi);
            const Val mn = m.select(lowj, b & 63u, m_hi);
            return std::pair<Val, Val>{m.to_f32(sc), m.to_f32(mn)};
        };
        const auto [sc0, m0] = scale_min(xs.is0);
        const auto [sc1, m1] = scale_min(xs.is1);
        const Val shl = m.cvec(Ty::V4U, {0, 8, 16, 24});
        const Val shh = m.cvec(Ty::V4U, {4, 12, 20, 28});
        const Val mask = u4c(m, 15);
        const Val one4 = u4c(m, 1);
        const Val c4 = u4c(m, 4);
        const Val sh0v = m.vec(Ty::V4U, {xs.sh0, xs.sh0, xs.sh0, xs.sh0});
        const Val sh1v = m.vec(Ty::V4U, {xs.sh1, xs.sh1, xs.sh1, xs.sh1});
        const Val qb = bw + xs.qoff;
        const Val qhb_base = bw + xs.qhoff;
        Val dlo{}, dhi{};
        for (uint32_t i = 0; i < 4; ++i) {
            const Val q = m.load(W[qb + i]);
            const Val qhw = m.load(W[qhb_base + i]);
            const Val qv = m.vec(Ty::V4U, {q, q, q, q});
            const Val qhv = m.vec(Ty::V4U, {qhw, qhw, qhw, qhw}) >> shl;
            const Val h0 = ((qhv >> sh0v) & one4) << c4;
            const Val h1 = ((qhv >> sh1v) & one4) << c4;
            const Val lo = m.to_f32(((qv >> shl) & mask) | h0);
            const Val hi = m.to_f32(((qv >> shh) & mask) | h1);
            const Val a = m.dot(lo, xs.lo[i]);
            const Val b = m.dot(hi, xs.hi[i]);
            dlo = i == 0 ? a : dlo + a;
            dhi = i == 0 ? b : dhi + b;
        }
        const Val tq = (sc0 * dlo) + (sc1 * dhi);
        const Val tm = (m0 * xs.sxlo) + (m1 * xs.sxhi);
        const Val a1 = m.ext(glsl::Fma, Ty::F32, {d, tq, acc});
        const Val nd = -dmin;
        return m.ext(glsl::Fma, Ty::F32, {nd, tm, a1});
    };
    return k_gemv_tiled("gemv_q5_k_gguf", kGgufQK_K, 8, load_x, row_dot, nb, pb);
}

// GGUF Q6_K, 210-byte super-blocks of 256: ql[128] | qh[64] | int8 scales[16] | fp16 d (byte 208). Half
// n (0..1) of 128 elements, l = 0..31, is = l / 16 (src/gguf_loader.hpp dequant_block_q6_k):
//   y[128n + l]      = d * sc[8n+is]   * ((ql[64n+l]    & 15 | ((qh[32n+l] >> 0) & 3) << 4) - 32)
//   y[128n + l + 32] = d * sc[8n+is+2] * ((ql[64n+l+32] & 15 | ((qh[32n+l] >> 2) & 3) << 4) - 32)
//   y[128n + l + 64] = d * sc[8n+is+4] * ((ql[64n+l]   >> 4 | ((qh[32n+l] >> 4) & 3) << 4) - 32)
//   y[128n + l + 96] = d * sc[8n+is+6] * ((ql[64n+l+32] >> 4 | ((qh[32n+l] >> 6) & 3) << 4) - 32)
// Block g starts at byte 210g (= 2*(g&1) mod 4); every field this kernel reads sits at a multiple of 4
// inside the block, so each 32-bit value is a half-word funnel shift. LPB = 8: lane sub -> n = sub >> 2,
// lq = sub & 3 owns l = 8lq..8lq+7 (2 words of ql / ql+32 / qh, 32 outputs).
inline std::vector<uint32_t> k_gemv_q6_k_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gemv_q6_k_gguf");
    const Buffer W = m.buffer(0, Ty::U32, "Wq", true);
    const Buffer x = m.buffer(1, Ty::V4F, "x", true);
    const Buffer y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"M", Ty::U32}, {"K", Ty::U32}, {"accumulate", Ty::U32}});
    const Shared sh = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val row_in_wg = lid >> 5u;
    const Val lane = lid & 31u;
    const Val row = (linear_workgroup(m, wg, nwg) * kQ6KRowsPerGroup) + row_in_wg;
    const Val tok = wg[2];
    const Val valid = row < pc[0];
    const Val rowc = m.select(valid, row, 0.0);
    const Val nblk = pc[1] >> 8u;
    const Val rbase = rowc * nblk;
    const Val xoff = tok * (pc[1] >> 2u);
    const Val yoff = tok * pc[0];
    const Val sub = lane & 15u;
    const Val blk0 = lane >> 4u;
    const Val n = sub >> 3u;
    const Val lq = sub & 7u;
    const Val ra = (n << 4u) + lq;
    const Val rb = ra + 8u;
    const Val rh = ((n << 3u) + lq) + 32u;
    const Val rs = (n << 1u) + 48u;
    const Val is8 = (lq >> 2u) << 3u;
    const Val is16 = is8 + 16u;
    const Val x_sub = (n << 5u) + lq;
    const Val shv = m.cvec(Ty::V4U, {0, 8, 16, 24});
    const Val m15 = u4c(m, 15), m3 = u4c(m, 3), c2 = u4c(m, 2), c4 = u4c(m, 4), c6 = u4c(m, 6);
    const Val off = f4c(m, 32.0);
    const Var acc = m.var(Ty::F32, 0.0);
    m.for_range(blk0, nblk, 2u, [&](Val b) {
        const Val A = (rbase + b) * 210u;
        const Val wbase = A >> 2u;
        const Val shb = (A & 2u) << 3u;
        const Val ns = 16.0 - shb;
        auto ld = [&](Val rel_word) { return load_u32_half_aligned(m, W, wbase + rel_word, shb); };
        const Val dw = m.load(W[wbase + 52u]) >> shb;
        const Val d = half_to_f32(m, dw);
        const Val sw0 = m.load(W[wbase + rs]);
        const Val sw1 = m.load(W[(wbase + rs) + 1u]);
        const Val sw2 = m.load(W[(wbase + rs) + 2u]);
        const Val S0 = (sw0 >> shb) | ((sw1 << 16u) << ns);
        const Val S1 = (sw1 >> shb) | ((sw2 << 16u) << ns);
        const Val sc0 = s8_to_f32(m, S0 >> is8);
        const Val sc2 = s8_to_f32(m, S0 >> is16);
        const Val sc4 = s8_to_f32(m, S1 >> is8);
        const Val sc6 = s8_to_f32(m, S1 >> is16);
        const Val qla = ld(ra);
        const Val qlb = ld(rb);
        const Val qh = ld(rh);
        const Val av = m.vec(Ty::V4U, {qla, qla, qla, qla}) >> shv;
        const Val bv = m.vec(Ty::V4U, {qlb, qlb, qlb, qlb}) >> shv;
        const Val hv = m.vec(Ty::V4U, {qh, qh, qh, qh}) >> shv;
        const Val q1 = (av & m15) | ((hv & m3) << c4);
        const Val q2 = (bv & m15) | (((hv >> c2) & m3) << c4);
        const Val q3 = ((av >> c4) & m15) | (((hv >> c4) & m3) << c4);
        const Val q4 = ((bv >> c4) & m15) | (((hv >> c6) & m3) << c4);
        const Val xn = (xoff + (b << 6u)) + x_sub;
        const Val d0 = m.dot(m.to_f32(q1) - off, m.load(x[xn]));
        const Val d1 = m.dot(m.to_f32(q2) - off, m.load(x[xn + 8u]));
        const Val d2 = m.dot(m.to_f32(q3) - off, m.load(x[xn + 16u]));
        const Val d3 = m.dot(m.to_f32(q4) - off, m.load(x[xn + 24u]));
        const Val t01 = (sc0 * d0) + (sc2 * d1);
        const Val t23 = (sc4 * d2) + (sc6 * d3);
        acc.set(m.ext(glsl::Fma, Ty::F32, {d, t01 + t23, acc.get()}));
    });
    m.store(sh[lid], acc.get());
    m.barrier();
    const Val base = row_in_wg << 5u;
    m.if_(lane < 8.0, [&] {
        const Val p = base + lane;
        const Val s = (m.load(sh[p]) + m.load(sh[p + 8u])) + (m.load(sh[p + 16u]) + m.load(sh[p + 24u]));
        m.store(sh[p], s);
    });
    m.barrier();
    m.if_(m.eq(lane, 0) & valid, [&] {
        Val tot = m.load(sh[base]);
        for (uint32_t i = 1; i < 8; ++i) tot = tot + m.load(sh[base + i]);
        const Val c = m.ne(pc[2], 0);
        const Val yrow = yoff + row;
        const Val prev = m.select(c, m.load(y[yrow]), 0.0);
        m.store(y[yrow], tot + prev);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// ---------------------------------------------------------------------------
// 2D Shared-Memory Tiled Prefill GEMM scaffold (BM=64 rows x BN=64 tokens x BK=16, 10 KiB shared mem):
//   y[t, M] (+)= dequant(W)[M, K] x[t, K],  t in [wg.z * 64, min(T, wg.z * 64 + 64)), K % block_elems == 0.
// Workgroup is 128 lanes (8x16 output grid): each lane owns an 8-row x 4-token register tile (32 accumulators)
// over the entire K dimension — ZERO reduction barriers and 64x reuse of both dequantized weights and activations.
// Each BK=16 K-step cooperatively stages:
//   - sh_A[64][5] vec4 (5 KiB, +1 vec4 stride padding avoids LDS bank conflicts): 2 lanes/row dequantize 8 floats each
//   - sh_B[64][5] vec4 (5 KiB): 2 lanes/token load 8 floats each from x
// Total Workgroup shared memory = 10 KiB (strictly <= 16 KiB Vulkan 1.0 guaranteed minimum).
// ---------------------------------------------------------------------------
template <class LoadA>
inline std::vector<uint32_t> k_gemm_2d_64x64x16(const char* name, uint32_t block_elems, LoadA&& load_a,
                                                uint32_t* nb_out, uint32_t* pb, bool f32_weights = false) {
    Module m(name);
    const Buffer W = m.buffer(0, f32_weights ? Ty::V4F : Ty::U32, "Wq", true);
    const Buffer x = m.buffer(1, Ty::V4F, "x", true);
    const Buffer y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"M", Ty::U32}, {"K", Ty::U32}, {"T", Ty::U32}, {"accumulate", Ty::U32}});

    constexpr uint32_t BM = kPrefillRowsPerGroup;  // 64 rows
    constexpr uint32_t BN = kPrefillTileT;         // 64 tokens
    constexpr uint32_t BK = kPrefillTileK;         // 16 elements (4 vec4)
    constexpr uint32_t BK4 = BK / 4;               // 4 vec4
    constexpr uint32_t STR = BK4 + 1;              // 5 vec4 (+1 padding eliminates bank conflicts)
    constexpr uint32_t RM_T = 8;                   // 8 output rows per thread
    constexpr uint32_t TN_T = 4;                   // 4 output tokens per thread
    static_assert(BM == 64 && BN == 64 && BK == 16 && (BM / RM_T) * (BN / TN_T) == kLocalSize);
    constexpr auto log2u = [](uint32_t v) { uint32_t r = 0; while (v > 1) v >>= 1, ++r; return r; };
    if ((block_elems & (block_elems - 1)) || block_elems < BK)
        throw std::logic_error(std::string(name) + ": block_elems must be a power of two >= 16");

    const Shared sh_A = m.shared(Ty::V4F, BM * STR, "sh_A");  // 5 KiB
    const Shared sh_B = m.shared(Ty::V4F, BN * STR, "sh_B");  // 5 KiB

    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val row0 = linear_workgroup(m, wg, nwg) * BM;
    const Val tok0 = wg[2] * BN;
    const Val M = pc[0], K = pc[1], T = pc[2], acc_flag = pc[3];
    const Val K4 = K >> 2u;
    const Val K16 = K >> 4u;
    const Val nb = K >> log2u(block_elems);
    const Val last_row = M - 1u;
    const Val last_tok = T - 1u;

    // Cooperative staging coordinates (2 threads per row/token, each stages 2 vec4 = 8 floats)
    const Val ld_idx = lid >> 1u;   // 0..63
    const Val p_ld = lid & 1u;      // 0..1
    const Val row_ld_c = m.ext(glsl::UMin, Ty::U32, {row0 + ld_idx, last_row});
    const Val tok_ld_c = m.ext(glsl::UMin, Ty::U32, {tok0 + ld_idx, last_tok});
    const Val w_row_base = f32_weights ? (row_ld_c * K4) : (row_ld_c * nb);
    const Val x_row_base = (tok_ld_c * K4) + (p_ld << 1u);
    const Val sh_dst = (ld_idx * STR) + (p_ld << 1u);

    // Output register tile coordinates: 8 rows x 16 token-groups = 128 threads
    const Val ty = lid >> 4u;       // 0..7  -> rows ty*8 .. ty*8+7
    const Val tx = lid & 15u;       // 0..15 -> tokens tx*4 .. tx*4+3
    const Val a_base = (ty << 3u) * STR;
    const Val b_base = (tx << 2u) * STR;

    std::vector<Var> accs;
    accs.reserve(RM_T * TN_T);
    for (uint32_t i = 0; i < RM_T * TN_T; ++i) accs.push_back(m.var(Ty::F32, 0.0));

    m.for_range(m.cu(0), K16, 1u, [&](Val k16) {
        // 1. Cooperatively dequantize 64 rows x 16 weights into sh_A
        Val a0{}, a1{};
        load_a(m, W, w_row_base, k16, p_ld, a0, a1);
        m.store(sh_A[sh_dst], a0);
        m.store(sh_A[sh_dst + 1u], a1);

        // 2. Cooperatively load 64 tokens x 16 activations into sh_B
        const Val xk = x_row_base + (k16 << 2u);
        m.store(sh_B[sh_dst], m.load(x[xk]));
        m.store(sh_B[sh_dst + 1u], m.load(x[xk + 1u]));

        m.barrier();

        // 3. Outer-product rank-4 update across BK=16 (4 vec4 steps): 8x4 = 32 vec4 dots per kk
        for (uint32_t kk = 0; kk < BK4; ++kk) {
            Val av[RM_T];
            Val bv[TN_T];
            for (uint32_t ri = 0; ri < RM_T; ++ri) av[ri] = m.load(sh_A[(a_base + (ri * STR)) + kk]);
            for (uint32_t ti = 0; ti < TN_T; ++ti) bv[ti] = m.load(sh_B[(b_base + (ti * STR)) + kk]);
            for (uint32_t ri = 0; ri < RM_T; ++ri)
                for (uint32_t ti = 0; ti < TN_T; ++ti) {
                    Var& acc = accs[ri * TN_T + ti];
                    acc.set(acc.get() + m.dot(av[ri], bv[ti]));
                }
        }

        m.barrier();
    });

    // Epilogue: direct write of 8x4 output tile (zero reduction barriers)
    const Val do_acc = m.ne(acc_flag, 0);
    const Val r_base = row0 + (ty << 3u);
    const Val t_base = tok0 + (tx << 2u);
    Var out_v = m.var(Ty::F32);
    for (uint32_t ri = 0; ri < RM_T; ++ri) {
        const Val row = r_base + ri;
        m.if_(row < M, [&] {
            for (uint32_t ti = 0; ti < TN_T; ++ti) {
                const Val tok = t_base + ti;
                m.if_(tok < T, [&] {
                    const Val yidx = (tok * M) + row;
                    out_v.set(accs[ri * TN_T + ti].get());
                    m.if_(do_acc, [&] { out_v.set(out_v.get() + m.load(y[yidx])); });
                    m.store(y[yidx], out_v.get());
                });
            }
        });
    }

    if (nb_out) *nb_out = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// 2D tiled prefill GEMM: FP32 (K % 16 == 0)
inline std::vector<uint32_t> k_gemm_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    auto load_a = [](Module& m, const Buffer& W, Val w_row_base, Val k16, Val p_ld, Val& v0, Val& v1) {
        const Val wb = (w_row_base + (k16 << 2u)) + (p_ld << 1u);
        v0 = m.load(W[wb]);
        v1 = m.load(W[wb + 1u]);
    };
    return k_gemm_2d_64x64x16("gemm_f32", kPrefillTileK, load_a, nb, pb, /*f32_weights=*/true);
}

inline std::vector<uint32_t> k_gemm_f16_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    auto load_a = [](Module& m, const Buffer& W, Val w_row_base, Val k16, Val p_ld, Val& v0, Val& v1) {
        const Val wb = ((w_row_base + k16) << 3u) + (p_ld << 2u);
        const Val a0 = m.ext(glsl::UnpackHalf2x16, Ty::V2F, {m.load(W[wb])});
        const Val a1 = m.ext(glsl::UnpackHalf2x16, Ty::V2F, {m.load(W[wb + 1u])});
        const Val b0 = m.ext(glsl::UnpackHalf2x16, Ty::V2F, {m.load(W[wb + 2u])});
        const Val b1 = m.ext(glsl::UnpackHalf2x16, Ty::V2F, {m.load(W[wb + 3u])});
        v0 = m.vec(Ty::V4F, {a0[0], a0[1], a1[0], a1[1]});
        v1 = m.vec(Ty::V4F, {b0[0], b0[1], b1[0], b1[1]});
    };
    return k_gemm_2d_64x64x16("gemm_f16_gguf", kPrefillTileK, load_a, nb, pb);
}

// 2D tiled prefill GEMM: GGUF Q4_0 (18B) and Q4_1 (20B), 32 elems/block
inline std::vector<uint32_t> k_gemm_q4_gguf(Q4Fmt fmt, uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    const char* nm = fmt == Q4Fmt::GgufQ4_0 ? "gemm_q4_0_gguf" : "gemm_q4_1_gguf";
    auto load_a = [fmt](Module& m, const Buffer& W, Val w_row_base, Val k16, Val p_ld, Val& v0, Val& v1) {
        const Val b32 = k16 >> 1u;
        const Val half16 = k16 & 1u;  // 0 -> low nibbles (elems 0..15), 1 -> high nibbles (elems 16..31)
        const Val g = w_row_base + b32;
        const Val w0 = p_ld << 1u;    // 0 or 2 (qs words 0..1 or 2..3)
        const Val nib_sh = half16 << 2u;
        const Val sh_nib = m.cvec(Ty::V4U, {0, 8, 16, 24}) + m.vec(Ty::V4U, {nib_sh, nib_sh, nib_sh, nib_sh});
        const Val mask = u4c(m, 15);
        const Val eight = f4c(m, 8.0);
        Val d{}, mn{}, qw0{}, qw1{};
        if (fmt == Q4Fmt::GgufQ4_0) {
            const Val g9 = g * 9u;
            const Val wi = g9 >> 1u;
            const Val odd = g & 1u;
            const Val s16 = odd << 4u;
            const Val ns = 16.0 - s16;
            const Val dw = m.load(W[wi]);
            d = half_to_f32(m, dw >> s16);
            const Val wb = wi + w0;
            const Var wd0_var = m.var(Ty::U32);
            wd0_var.set(dw);
            m.if_(m.eq(odd, 0) & m.ne(p_ld, 0), [&] {
                wd0_var.set(m.load(W[wb]));
            });
            const Val wd0 = wd0_var.get();
            const Val wd1 = m.load(W[wb + 1u]);
            const Val wd2 = m.load(W[wb + 2u]);
            qw0 = ((wd0 >> 16u) >> s16) | (wd1 << ns);
            qw1 = ((wd1 >> 16u) >> s16) | (wd2 << ns);
        } else {
            const Val bw = g * 5u;
            const Val hdr = m.load(W[bw]);
            d = half_to_f32(m, hdr);
            mn = half_to_f32(m, hdr >> 16u);
            const Val ro = (bw + 1u) + w0;
            qw0 = m.load(W[ro]);
            qw1 = m.load(W[ro + 1u]);
        }
        const Val qv0 = m.vec(Ty::V4U, {qw0, qw0, qw0, qw0});
        const Val qv1 = m.vec(Ty::V4U, {qw1, qw1, qw1, qw1});
        const Val f0 = m.to_f32((qv0 >> sh_nib) & mask);
        const Val f1 = m.to_f32((qv1 >> sh_nib) & mask);
        if (fmt == Q4Fmt::GgufQ4_0) {
            v0 = (f0 - eight) * d;
            v1 = (f1 - eight) * d;
        } else {
            const Val v_mn = m.vec(Ty::V4F, {mn, mn, mn, mn});
            v0 = (f0 * d) + v_mn;
            v1 = (f1 * d) + v_mn;
        }
    };
    return k_gemm_2d_64x64x16(nm, 32, load_a, nb, pb);
}

// 2D tiled prefill GEMM: GGUF Q8_0 (34B), 32 elems/block
inline std::vector<uint32_t> k_gemm_q8_0_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    auto load_a = [](Module& m, const Buffer& W, Val w_row_base, Val k16, Val p_ld, Val& v0, Val& v1) {
        const Val b32 = k16 >> 1u;
        const Val half16 = k16 & 1u;
        const Val g = w_row_base + b32;
        const Val g17 = g * 17u;
        const Val wi = g17 >> 1u;
        const Val s16 = (g & 1u) << 4u;
        const Val ns = 16.0 - s16;
        const Val d = half_to_f32(m, m.load(W[wi]) >> s16);
        const Val wb = (wi + (half16 << 2u)) + (p_ld << 1u);
        const Val wd0 = m.load(W[wb]);
        const Val wd1 = m.load(W[wb + 1u]);
        const Val wd2 = m.load(W[wb + 2u]);
        const Val q0 = ((wd0 >> 16u) >> s16) | (wd1 << ns);
        const Val q1 = ((wd1 >> 16u) >> s16) | (wd2 << ns);
        const Val shv = m.cvec(Ty::V4U, {0, 8, 16, 24});
        v0 = s8_to_f32(m, m.vec(Ty::V4U, {q0, q0, q0, q0}) >> shv) * d;
        v1 = s8_to_f32(m, m.vec(Ty::V4U, {q1, q1, q1, q1}) >> shv) * d;
    };
    return k_gemm_2d_64x64x16("gemm_q8_0_gguf", 32, load_a, nb, pb);
}

// 2D tiled prefill GEMM: GGUF Q4_K (144B, 256 elems/super-block)
inline std::vector<uint32_t> k_gemm_q4_k_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    auto load_a = [](Module& m, const Buffer& W, Val w_row_base, Val k16, Val p_ld, Val& v0, Val& v1) {
        const Val sb = k16 >> 4u;
        const Val sub8 = (k16 >> 1u) & 7u;  // 0..7 sub-block of 32 elems
        const Val j = sub8 >> 1u;           // 0..3 chunk of 64 elems
        const Val hi_nib = sub8 & 1u;       // 0 = low nibbles, 1 = high nibbles
        const Val half16 = k16 & 1u;        // 0 = l 0..15, 1 = l 16..31
        const Val bw = (w_row_base + sb) * 36u;
        const Val w0 = m.load(W[bw]);
        const Val d = half_to_f32(m, w0);
        const Val dmin = half_to_f32(m, w0 >> 16u);
        const Val s0 = m.load(W[bw + 1u]);
        const Val s1 = m.load(W[bw + 2u]);
        const Val s2 = m.load(W[bw + 3u]);
        auto byte = [&](Val k) {
            const Val w = m.select(k < 4.0, s0, m.select(k < 8.0, s1, s2));
            return (w >> ((k & 3u) << 3u)) & 255.0;
        };
        const Val a = byte(sub8);
        const Val b = byte(sub8 + 4u);
        const Val c = byte((sub8 + 4u) & 7u);
        const Val lowj = sub8 < 4.0;
        const Val sc = m.to_f32(m.select(lowj, a & 63u, (b & 15u) | ((c >> 6u) << 4u)));
        const Val mn = m.to_f32(m.select(lowj, b & 63u, (b >> 4u) | ((a >> 6u) << 4u)));
        const Val dsc = d * sc;
        const Val ndm = -(dmin * mn);
        const Val v_ndm = m.vec(Ty::V4F, {ndm, ndm, ndm, ndm});
        const Val nib_sh = hi_nib << 2u;
        const Val sh_nib = m.cvec(Ty::V4U, {0, 8, 16, 24}) + m.vec(Ty::V4U, {nib_sh, nib_sh, nib_sh, nib_sh});
        const Val mask = u4c(m, 15);
        const Val qb = (((bw + 4u) + (j << 3u)) + (half16 << 2u)) + (p_ld << 1u);
        const Val q0 = m.load(W[qb]);
        const Val q1 = m.load(W[qb + 1u]);
        v0 = (m.to_f32((m.vec(Ty::V4U, {q0, q0, q0, q0}) >> sh_nib) & mask) * dsc) + v_ndm;
        v1 = (m.to_f32((m.vec(Ty::V4U, {q1, q1, q1, q1}) >> sh_nib) & mask) * dsc) + v_ndm;
    };
    return k_gemm_2d_64x64x16("gemm_q4_k_gguf", kGgufQK_K, load_a, nb, pb);
}

inline std::vector<uint32_t> k_gemm_q2_k_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    auto load_a = [](Module& m, const Buffer& W, Val w_row_base, Val k16, Val p_ld, Val& v0, Val& v1) {
        const Val sb = k16 >> 4u;
        const Val is = k16 & 15u;
        const Val hn = is >> 3u;
        const Val j = (is >> 1u) & 3u;
        const Val hq = is & 1u;
        const Val bw = (w_row_base + sb) * 21u;
        const Val dw = m.load(W[bw + 20u]);
        const Val d = half_to_f32(m, dw);
        const Val dmin = half_to_f32(m, dw >> 16u);
        const Val sc_w = m.load(W[bw + (is >> 2u)]);
        const Val sc = (sc_w >> ((is & 3u) << 3u)) & 255u;
        const Val dsc = d * m.to_f32(sc & 15u);
        const Val ndm = -(dmin * m.to_f32(sc >> 4u));
        const Val v_ndm = m.vec(Ty::V4F, {ndm, ndm, ndm, ndm});
        const Val sh = j << 1u;
        const Val shv = m.cvec(Ty::V4U, {0, 8, 16, 24}) + m.vec(Ty::V4U, {sh, sh, sh, sh});
        const Val m3 = u4c(m, 3);
        const Val qb = (((bw + 4u) + (hn << 3u)) + (hq << 2u)) + (p_ld << 1u);
        const Val q0 = m.load(W[qb]);
        const Val q1 = m.load(W[qb + 1u]);
        v0 = (m.to_f32((m.vec(Ty::V4U, {q0, q0, q0, q0}) >> shv) & m3) * dsc) + v_ndm;
        v1 = (m.to_f32((m.vec(Ty::V4U, {q1, q1, q1, q1}) >> shv) & m3) * dsc) + v_ndm;
    };
    return k_gemm_2d_64x64x16("gemm_q2_k_gguf", kGgufQK_K, load_a, nb, pb);
}

// 2D tiled prefill GEMM: GGUF Q5_K (176B, 256 elems/super-block)
inline std::vector<uint32_t> k_gemm_q5_k_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    auto load_a = [](Module& m, const Buffer& W, Val w_row_base, Val k16, Val p_ld, Val& v0, Val& v1) {
        const Val sb = k16 >> 4u;
        const Val sub8 = (k16 >> 1u) & 7u;  // 0..7 sub-block (also bit index in qh[l])
        const Val j = sub8 >> 1u;
        const Val hi_nib = sub8 & 1u;
        const Val half16 = k16 & 1u;
        const Val bw = (w_row_base + sb) * 44u;
        const Val w0 = m.load(W[bw]);
        const Val d = half_to_f32(m, w0);
        const Val dmin = half_to_f32(m, w0 >> 16u);
        const Val s0 = m.load(W[bw + 1u]);
        const Val s1 = m.load(W[bw + 2u]);
        const Val s2 = m.load(W[bw + 3u]);
        auto byte = [&](Val k) {
            const Val w = m.select(k < 4.0, s0, m.select(k < 8.0, s1, s2));
            return (w >> ((k & 3u) << 3u)) & 255.0;
        };
        const Val a = byte(sub8);
        const Val b = byte(sub8 + 4u);
        const Val c = byte((sub8 + 4u) & 7u);
        const Val lowj = sub8 < 4.0;
        const Val sc = m.to_f32(m.select(lowj, a & 63u, (b & 15u) | ((c >> 6u) << 4u)));
        const Val mn = m.to_f32(m.select(lowj, b & 63u, (b >> 4u) | ((a >> 6u) << 4u)));
        const Val dsc = d * sc;
        const Val ndm = -(dmin * mn);
        const Val v_ndm = m.vec(Ty::V4F, {ndm, ndm, ndm, ndm});
        const Val sh_byte = m.cvec(Ty::V4U, {0, 8, 16, 24});
        const Val nib_sh = hi_nib << 2u;
        const Val sh_nib = sh_byte + m.vec(Ty::V4U, {nib_sh, nib_sh, nib_sh, nib_sh});
        const Val sub8v = m.vec(Ty::V4U, {sub8, sub8, sub8, sub8});
        const Val mask15 = u4c(m, 15), one4 = u4c(m, 1), c4 = u4c(m, 4);
        const Val l_w = (half16 << 2u) + (p_ld << 1u);
        const Val qhb = (bw + 4u) + l_w;
        const Val qb = ((bw + 12u) + (j << 3u)) + l_w;
        auto dq_word = [&](Val i) {
            const Val q = m.load(W[qb + i]);
            const Val qhw = m.load(W[qhb + i]);
            const Val qhv = m.vec(Ty::V4U, {qhw, qhw, qhw, qhw}) >> sh_byte;
            const Val hb = ((qhv >> sub8v) & one4) << c4;
            const Val lo = (m.vec(Ty::V4U, {q, q, q, q}) >> sh_nib) & mask15;
            return (m.to_f32(lo | hb) * dsc) + v_ndm;
        };
        v0 = dq_word(m.cu(0));
        v1 = dq_word(m.cu(1));
    };
    return k_gemm_2d_64x64x16("gemm_q5_k_gguf", kGgufQK_K, load_a, nb, pb);
}

// 2D tiled prefill GEMM: GGUF Q6_K (210B, 256 elems/super-block)
inline std::vector<uint32_t> k_gemm_q6_k_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    auto load_a = [](Module& m, const Buffer& W, Val w_row_base, Val k16, Val p_ld, Val& v0, Val& v1) {
        const Val sb = k16 >> 4u;
        const Val n = (k16 >> 3u) & 1u;     // half 0/1 of 128 elems
        const Val grp = (k16 >> 1u) & 3u;   // 0..3 (+0, +32, +64, +96)
        const Val is = k16 & 1u;            // 0 = l 0..15, 1 = l 16..31
        const Val l_word = (is << 2u) + (p_ld << 1u);

        const Val g = w_row_base + sb;
        const Val g105 = g * 105u;  // 210 bytes = 105 half-words (matches Q4_0 g*9 and Q8_0 g*17)
        const Val wbase = g105 >> 1u;
        const Val sh = (g & 1u) << 4u;      // 0 or 16
        auto ld = [&](Val rel_word) { return load_u32_half_aligned(m, W, wbase + rel_word, sh); };

        const Val dw = m.load(W[wbase + 52u]) >> sh;
        const Val d = half_to_f32(m, dw);
        const Val sc_idx = ((n << 3u) + (grp << 1u)) + is;
        const Val sc_w = ld(48u + (sc_idx >> 2u));
        const Val sc = s8_to_f32(m, sc_w >> ((sc_idx & 3u) << 3u));
        const Val dsc = d * sc;

        const Val ql_rel = ((n << 4u) + ((grp & 1u) << 3u)) + l_word;
        const Val qh_rel = (32u + (n << 3u)) + l_word;
        const Val sh_byte = m.cvec(Ty::V4U, {0, 8, 16, 24});
        const Val ql_nib_sh = (grp >> 1u) << 2u;
        const Val sh_nib = sh_byte + m.vec(Ty::V4U, {ql_nib_sh, ql_nib_sh, ql_nib_sh, ql_nib_sh});
        const Val qh_bit_sh = grp << 1u;
        const Val qh_shv = m.vec(Ty::V4U, {qh_bit_sh, qh_bit_sh, qh_bit_sh, qh_bit_sh});
        const Val mask15 = u4c(m, 15), mask3 = u4c(m, 3), c4 = u4c(m, 4);
        const Val off = f4c(m, 32.0);
        auto dq_word = [&](Val i) {
            const Val qlw = ld(ql_rel + i);
            const Val qhw = ld(qh_rel + i);
            const Val qlv = (m.vec(Ty::V4U, {qlw, qlw, qlw, qlw}) >> sh_nib) & mask15;
            const Val qhv = (((m.vec(Ty::V4U, {qhw, qhw, qhw, qhw}) >> sh_byte) >> qh_shv) & mask3) << c4;
            return (m.to_f32(qlv | qhv) - off) * dsc;
        };
        v0 = dq_word(m.cu(0));
        v1 = dq_word(m.cu(1));
    };
    return k_gemm_2d_64x64x16("gemm_q6_k_gguf", kGgufQK_K, load_a, nb, pb);
}

inline std::vector<uint32_t> k_softmax_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("softmax_f32");
    const Buffer x = m.buffer(0, Ty::F32, "x", true);
    const Buffer y = m.buffer(1, Ty::F32, "y");
    const auto pc = m.push_constants({{"ncols", Ty::U32}});
    const Shared sh = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val row = m.builtin(builtin::WorkgroupId)[0];
    const Val n = pc[0];
    const Val base = row * n;
    const Var mx = m.var(Ty::F32, kNegBig);
    m.for_range(lid, n, kLocalSize, [&](Val i) {
        const Val cur = mx.get();
        const Val v = m.load(x[base + i]);
        mx.set(m.ext(glsl::FMax, Ty::F32, {cur, v}));
    });
    const Val gmax = m.reduce(sh, lid, mx.get(), false);
    const Var sm = m.var(Ty::F32, 0.0);
    m.for_range(lid, n, kLocalSize, [&](Val i) {
        const Val cur = sm.get();
        const Val v = m.load(x[base + i]);
        const Val e = m.ext(glsl::Exp, Ty::F32, {v - gmax});
        sm.set(cur + e);
    });
    const Val total = m.reduce(sh, lid, sm.get(), true);
    const Val inv = 1.0 / total;
    m.for_range(lid, n, kLocalSize, [&](Val i) {
        const Ptr dst = y[base + i];
        const Val v = m.load(x[base + i]);
        const Val e = m.ext(glsl::Exp, Ty::F32, {v - gmax});
        m.store(dst, e * inv);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// Single-token GQA decode attention, one workgroup per query head, online softmax over tiles of
// kLocalSize cached positions (one KV pass).
//   Q[n_heads, D], K/V[seq_len, n_kv_heads, D], O[n_heads, D]; D % 4 == 0, D <= 256.
//   kv_head = h / (n_heads / n_kv_heads).
inline std::vector<uint32_t> k_attn_decode_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("attn_decode_f32");
    const Buffer Q = m.buffer(0, Ty::V4F, "Q", true);
    const Buffer K = m.buffer(1, Ty::V4F, "K", true);
    const Buffer V = m.buffer(2, Ty::F32, "V", true);
    const Buffer O = m.buffer(3, Ty::F32, "O");
    const auto pc = m.push_constants({{"seq_len", Ty::U32}, {"n_heads", Ty::U32}, {"n_kv_heads", Ty::U32},
                                      {"head_dim", Ty::U32}, {"scale", Ty::F32}});
    const Shared qsh = m.shared(Ty::V4F, kAttnMaxHeadDim / 4, "q_sh");
    const Shared psh = m.shared(Ty::F32, kLocalSize, "p_sh");
    const Shared red = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val h = m.builtin(builtin::WorkgroupId)[0];
    const Val D = pc[3];
    const Val S = pc[0];
    const Val nkv = pc[2];
    const Val d4 = D >> 2;
    const Val group = m.udiv(pc[1], nkv);
    const Val kvh = m.udiv(h, group);
    m.for_range(lid, d4, kLocalSize, [&](Val i) {
        const Ptr dst = qsh[i];
        const Val hq = h * d4;
        const Val q = m.load(Q[hq + i]);
        m.store(dst, q * pc[4]);
    });
    m.barrier();
    const Var m_run = m.var(Ty::F32, kNegBig);
    const Var l_run = m.var(Ty::F32, 0.0);
    const Var acc0 = m.var(Ty::F32, 0.0);
    const Var acc1 = m.var(Ty::F32, 0.0);
    const Val d0 = lid;
    const Val d1 = lid + kLocalSize;
    m.for_range(0u, S, kLocalSize, [&](Val t0) {
        const Val s = t0 + lid;
        const Val valid = s < S;
        const Var sc = m.var(Ty::F32, kNegBig);
        m.if_(valid, [&] {
            const Val sk = s * nkv;
            const Val kb = (sk + kvh) * d4;
            const Var dsum = m.var(Ty::F32, 0.0);
            m.for_range(0u, d4, 1u, [&](Val j) {
                const Val a = dsum.get();
                const Val kv = m.load(K[kb + j]);
                const Val qv = m.load(qsh[j]);
                const Val d = m.dot(kv, qv);
                dsum.set(a + d);
            });
            sc.set(dsum.get());
        });
        const Val score = sc.get();
        const Val tile_max = m.reduce(red, lid, score, false);
        const Val m_old = m_run.get();
        const Val m_new = m.ext(glsl::FMax, Ty::F32, {m_old, tile_max});
        const Val e = m.ext(glsl::Exp, Ty::F32, {score - m_new});
        const Val p = m.select(valid, e, 0.0);
        m.store(psh[lid], p);
        const Val tile_sum = m.reduce(red, lid, p, true);  // its barriers also publish psh
        const Val corr = m.ext(glsl::Exp, Ty::F32, {m_old - m_new});
        const Val lr = l_run.get();
        l_run.set(m.ext(glsl::Fma, Ty::F32, {lr, corr, tile_sum}));
        acc0.set(acc0.get() * corr);
        acc1.set(acc1.get() * corr);
        const Val rem = S - t0;
        const Val loc = m.cu(kLocalSize);
        const Val cnt = m.ext(glsl::UMin, Ty::U32, {rem, loc});
        m.for_range(0u, cnt, 1u, [&](Val jj) {
            const Val pj = m.load(psh[jj]);
            const Val tj = t0 + jj;
            const Val tk = tj * nkv;
            const Val vb = (tk + kvh) * D;
            m.if_(d0 < D, [&] {
                const Val v = m.load(V[vb + d0]);
                const Val a = acc0.get();
                acc0.set(m.ext(glsl::Fma, Ty::F32, {pj, v, a}));
            });
            m.if_(d1 < D, [&] {
                const Val v = m.load(V[vb + d1]);
                const Val a = acc1.get();
                acc1.set(m.ext(glsl::Fma, Ty::F32, {pj, v, a}));
            });
        });
        m_run.set(m_new);
        m.barrier();  // psh is rewritten by the next tile
    });
    const Val inv_l = 1.0 / l_run.get();
    m.if_(d0 < D, [&] {
        const Val hd = h * D;
        const Ptr dst = O[hd + d0];
        m.store(dst, acc0.get() * inv_l);
    });
    m.if_(d1 < D, [&] {
        const Val hd = h * D;
        const Ptr dst = O[hd + d1];
        m.store(dst, acc1.get() * inv_l);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// Batched RoPE (T tokens on WorkgroupId.z) supporting both NeoX (mode=0: i & i+rope_dim/2) and Llama norm
// (mode=1: 2i & 2i+1), partial rope_dim <= head_dim, and YaRN mscale. Uses host-precomputed (hi, lo) inv_freq.
inline std::vector<uint32_t> k_rope_batch_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("rope_batch_f32");
    const Buffer x = m.buffer(0, Ty::F32, "x");
    const Buffer fr = m.buffer(1, Ty::F32, "freqs", true);
    const auto pc = m.push_constants({{"pos0", Ty::U32}, {"head_dim", Ty::U32}, {"num_heads", Ty::U32},
                                      {"rope_dim", Ty::U32}, {"mode", Ty::U32}, {"mscale", Ty::F32}});
    const Val idx = linear_invocation(m);
    const Val tok = m.builtin(builtin::WorkgroupId)[2];
    const Val half = pc[3] >> 1u;
    const Val npairs = pc[2] * half;
    m.if_(idx < npairs, [&] {
        const Val h = m.udiv(idx, half);
        const Val i = idx % half;
        const Val tok_stride = pc[2] * pc[1];
        const Val hb = (tok * tok_stride) + (h * pc[1]);
        const Val is_norm = pc[4] > 0.0;
        const Val i2 = i << 1u;
        const Val o0 = m.select(is_norm, i2, i);
        const Val o1 = m.select(is_norm, i2 + 1u, i + half);
        const Val idx0 = hb + o0;
        const Val idx1 = hb + o1;
        const Val hi = m.load(fr[i2]);
        const Val lo = m.load(fr[i2 + 1u]);
        const Val pos_u = pc[0] + tok;
        const Val p = m.to_f32(pos_u);
        Val r{};
        m.no_contraction([&] {
            auto split = [&](Val a) {
                const Val c = a * kVeltkamp;
                const Val t = c - a;
                const Val ah = c - t;
                return std::pair<Val, Val>{ah, a - ah};
            };
            const Val ph = p * hi;
            const auto [p_h, p_l] = split(p);
            const auto [f_h, f_l] = split(hi);
            const Val e1 = p_h * f_h;
            const Val e2 = e1 - ph;
            const Val e3 = p_h * f_l;
            const Val e4 = e2 + e3;
            const Val e5 = p_l * f_h;
            const Val e6 = e4 + e5;
            const Val e7 = p_l * f_l;
            const Val pe = e6 + e7;
            const Val plo = p * lo;
            const Val ang_lo = pe + plo;
            auto reduce = [&](Val k) {
                const Val a1 = k * kTwoPiC1;
                const Val b1 = ph - a1;
                const Val a2 = k * kTwoPiC2;
                const Val b2 = b1 - a2;
                const Val a3 = k * kTwoPiC3;
                const Val b3 = ang_lo - a3;
                return b2 + b3;
            };
            const Val q = ph * kTwoPiInv;
            const Val qh = q + 0.5;
            Val k = m.ext(glsl::Floor, Ty::F32, {qh});
            const Val r0 = reduce(k);
            const Val over = r0 > kPi;
            const Val kp = k + 1.0;
            k = m.select(over, kp, k);
            const Val under = r0 < -kPi;
            const Val km = k - 1.0;
            k = m.select(under, km, k);
            r = reduce(k);
        });
        const Val c = m.ext(glsl::Cos, Ty::F32, {r}) * pc[5];
        const Val s = m.ext(glsl::Sin, Ty::F32, {r}) * pc[5];
        const Val x0 = m.load(x[idx0]);
        const Val x1 = m.load(x[idx1]);
        {
            const Ptr dst = x[idx0];
            const Val a = x0 * c;
            const Val b = x1 * s;
            m.store(dst, a - b);
        }
        {
            const Ptr dst = x[idx1];
            const Val a = x0 * s;
            const Val b = x1 * c;
            m.store(dst, a + b);
        }
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// In-place broadcast bias add: y[tok * n + i] += b[i] (tok = WorkgroupId.z).
inline std::vector<uint32_t> k_add_bias_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("add_bias_f32");
    const Buffer y = m.buffer(0, Ty::F32, "y");
    const Buffer b = m.buffer(1, Ty::F32, "b", true);
    const auto pc = m.push_constants({{"n", Ty::U32}});
    const Val i = linear_invocation(m);
    const Val tok = m.builtin(builtin::WorkgroupId)[2];
    m.if_(i < pc[0], [&] {
        const Val off = (tok * pc[0]) + i;
        const Val yv = m.load(y[off]);
        const Val bv = m.load(b[i]);
        const Ptr dst = y[off];
        m.store(dst, yv + bv);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// Scatter K[T, kv_dim] and V[T, kv_dim] into contiguous GPU KV cache at positions [start_pos, start_pos + T).
inline std::vector<uint32_t> k_kv_write_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("kv_write_f32");
    const Buffer k_in = m.buffer(0, Ty::F32, "k_in", true);
    const Buffer v_in = m.buffer(1, Ty::F32, "v_in", true);
    const Buffer k_dst = m.buffer(2, Ty::F32, "k_dst");
    const Buffer v_dst = m.buffer(3, Ty::F32, "v_dst");
    const auto pc = m.push_constants({{"start_pos", Ty::U32}, {"kv_dim", Ty::U32}, {"T", Ty::U32}});
    const Val idx = linear_invocation(m);
    const Val total = pc[2] * pc[1];
    m.if_(idx < total, [&] {
        const Val t = m.udiv(idx, pc[1]);
        const Val c = idx % pc[1];
        const Val dst_i = ((pc[0] + t) * pc[1]) + c;
        const Val kv = m.load(k_in[idx]);
        const Val vv = m.load(v_in[idx]);
        const Ptr kp = k_dst[dst_i];
        const Ptr vp = v_dst[dst_i];
        m.store(kp, kv);
        m.store(vp, vv);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

/**
 * kv_write_f32 into an fp16 cache: each invocation packs one pair of K and one pair of V values
 * (PackHalf2x16) into word ((start_pos + t) * kv_dim + c) / 2; kv_dim is even.
 */
inline std::vector<uint32_t> k_kv_write_f16(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("kv_write_f16");
    const Buffer k_in = m.buffer(0, Ty::F32, "k_in", true);
    const Buffer v_in = m.buffer(1, Ty::F32, "v_in", true);
    const Buffer k_dst = m.buffer(2, Ty::U32, "k_dst");
    const Buffer v_dst = m.buffer(3, Ty::U32, "v_dst");
    const auto pc = m.push_constants({{"start_pos", Ty::U32}, {"kv_dim", Ty::U32}, {"T", Ty::U32}});
    const Val idx = linear_invocation(m);
    const Val half_dim = pc[1] >> 1;
    const Val total = pc[2] * half_dim;
    m.if_(idx < total, [&] {
        const Val t = m.udiv(idx, half_dim);
        const Val c2 = idx % half_dim;
        const Val src = (t * pc[1]) + (c2 << 1);
        const Val dst_i = ((pc[0] + t) * half_dim) + c2;
        const Val k0 = m.load(k_in[src]);
        const Val k1 = m.load(k_in[src + 1u]);
        const Val v0 = m.load(v_in[src]);
        const Val v1 = m.load(v_in[src + 1u]);
        const Val kp = m.ext(glsl::PackHalf2x16, Ty::U32, {m.vec(Ty::V2F, {k0, k1})});
        const Val vp = m.ext(glsl::PackHalf2x16, Ty::U32, {m.vec(Ty::V2F, {v0, v1})});
        const Ptr kd = k_dst[dst_i];
        const Ptr vd = v_dst[dst_i];
        m.store(kd, kp);
        m.store(vd, vp);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// Batched causal GQA flash-decoding attention (T >= 1 tokens on WorkgroupId.y, head h on WorkgroupId.x).
// Query token t attends to keys [lo .. start_pos + t] with optional sliding window (window == 0 -> full causal).
/** With f16kv, K and V are fp16 caches read as u32 words (two halves each, UnpackHalf2x16). */
inline std::vector<uint32_t> k_attn_causal(bool f16kv, uint32_t* nb, uint32_t* pb) {
    Module m(f16kv ? "attn_causal_f16kv" : "attn_causal_f32");
    const Buffer Q = m.buffer(0, Ty::V4F, "Q", true);
    const Buffer K = m.buffer(1, f16kv ? Ty::U32 : Ty::V4F, "K", true);
    const Buffer V = m.buffer(2, f16kv ? Ty::U32 : Ty::F32, "V", true);
    const Buffer O = m.buffer(3, Ty::F32, "O");
    const auto pc = m.push_constants({{"start_pos", Ty::U32}, {"n_heads", Ty::U32}, {"n_kv_heads", Ty::U32},
                                      {"head_dim", Ty::U32}, {"window", Ty::U32}, {"scale", Ty::F32}});
    const Shared qsh = m.shared(Ty::V4F, kAttnMaxHeadDim / 4, "q_sh");
    const Shared psh = m.shared(Ty::F32, kLocalSize, "p_sh");
    const Shared red = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val h = wg[0];
    const Val tok = wg[1];
    const Val nh = pc[1];
    const Val nkv = pc[2];
    const Val D = pc[3];
    const Val win = pc[4];
    const Val d4 = D >> 2u;
    const Val group = m.udiv(nh, nkv);
    const Val kvh = m.udiv(h, group);
    const Val q_row = (tok * nh) + h;
    const Val q_base = q_row * d4;
    m.for_range(lid, d4, kLocalSize, [&](Val i) {
        const Ptr dst = qsh[i];
        const Val q = m.load(Q[q_base + i]);
        m.store(dst, q * pc[5]);
    });
    m.barrier();
    const Val end_pos = (pc[0] + tok) + 1u;
    const Val use_win = (win > 0.0) & (end_pos > win);
    const Val lo = m.select(use_win, end_pos - win, 0.0);
    const Val span = end_pos - lo;
    const Var m_run = m.var(Ty::F32, kNegBig);
    const Var l_run = m.var(Ty::F32, 0.0);
    const Var acc0 = m.var(Ty::F32, 0.0);
    const Var acc1 = m.var(Ty::F32, 0.0);
    const Val d0 = lid;
    const Val d1 = lid + kLocalSize;
    m.for_range(0u, span, kLocalSize, [&](Val t0) {
        const Val rel = t0 + lid;
        const Val valid = rel < span;
        const Var sc = m.var(Ty::F32, kNegBig);
        m.if_(valid, [&] {
            const Val s = lo + rel;
            const Val sk = s * nkv;
            const Val kb = (sk + kvh) * d4;
            const Var dsum = m.var(Ty::F32, 0.0);
            m.for_range(0u, d4, 1u, [&](Val j) {
                const Val a = dsum.get();
                Val kv;
                if (f16kv) {
                    const Val w = (kb + j) << 1;
                    const Val lo2 = m.ext(glsl::UnpackHalf2x16, Ty::V2F, {m.load(K[w])});
                    const Val hi2 = m.ext(glsl::UnpackHalf2x16, Ty::V2F, {m.load(K[w + 1u])});
                    kv = m.vec(Ty::V4F, {lo2[0], lo2[1], hi2[0], hi2[1]});
                } else {
                    kv = m.load(K[kb + j]);
                }
                const Val qv = m.load(qsh[j]);
                const Val d = m.dot(kv, qv);
                dsum.set(a + d);
            });
            sc.set(dsum.get());
        });
        const Val score = sc.get();
        const Val tile_max = m.reduce(red, lid, score, false);
        const Val m_old = m_run.get();
        const Val m_new = m.ext(glsl::FMax, Ty::F32, {m_old, tile_max});
        const Val e = m.ext(glsl::Exp, Ty::F32, {score - m_new});
        const Val p = m.select(valid, e, 0.0);
        m.store(psh[lid], p);
        const Val tile_sum = m.reduce(red, lid, p, true);
        const Val corr = m.ext(glsl::Exp, Ty::F32, {m_old - m_new});
        const Val lr = l_run.get();
        l_run.set(m.ext(glsl::Fma, Ty::F32, {lr, corr, tile_sum}));
        acc0.set(acc0.get() * corr);
        acc1.set(acc1.get() * corr);
        const Val rem = span - t0;
        const Val loc = m.cu(kLocalSize);
        const Val cnt = m.ext(glsl::UMin, Ty::U32, {rem, loc});
        m.for_range(0u, cnt, 1u, [&](Val jj) {
            const Val pj = m.load(psh[jj]);
            const Val tj = lo + (t0 + jj);
            const Val tk = tj * nkv;
            const Val vb = (tk + kvh) * D;
            auto load_v = [&](Val d) {
                if (!f16kv) return m.load(V[vb + d]);
                const Val e = vb + d;
                const Val pair = m.ext(glsl::UnpackHalf2x16, Ty::V2F, {m.load(V[e >> 1])});
                return m.select(m.eq(e & 1.0, 0), pair[0], pair[1]);
            };
            m.if_(d0 < D, [&] {
                const Val v = load_v(d0);
                const Val a = acc0.get();
                acc0.set(m.ext(glsl::Fma, Ty::F32, {pj, v, a}));
            });
            m.if_(d1 < D, [&] {
                const Val v = load_v(d1);
                const Val a = acc1.get();
                acc1.set(m.ext(glsl::Fma, Ty::F32, {pj, v, a}));
            });
        });
        m_run.set(m_new);
        m.barrier();
    });
    const Val inv_l = 1.0 / l_run.get();
    const Val o_base = q_row * D;
    m.if_(d0 < D, [&] {
        const Ptr dst = O[o_base + d0];
        m.store(dst, acc0.get() * inv_l);
    });
    m.if_(d1 < D, [&] {
        const Ptr dst = O[o_base + d1];
        m.store(dst, acc1.get() * inv_l);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_attn_causal_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    return k_attn_causal(false, nb, pb);
}

inline std::vector<uint32_t> k_attn_causal_f16kv(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    return k_attn_causal(true, nb, pb);
}

inline std::vector<uint32_t> k_attn_paged_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("attn_paged_f32");
    const Buffer Q = m.buffer(0, Ty::V4F, "Q", true);
    const Buffer K = m.buffer(1, Ty::V4F, "K", true);
    const Buffer V = m.buffer(2, Ty::F32, "V", true);
    const Buffer O = m.buffer(3, Ty::F32, "O");
    const Buffer PT = m.buffer(4, Ty::U32, "page_table", true);
    const auto pc = m.push_constants({{"start_pos", Ty::U32}, {"n_heads", Ty::U32}, {"n_kv_heads", Ty::U32},
                                      {"head_dim", Ty::U32}, {"window", Ty::U32}, {"block_size", Ty::U32},
                                      {"scale", Ty::F32}});
    const Shared qsh = m.shared(Ty::V4F, kAttnMaxHeadDim / 4, "q_sh");
    const Shared psh = m.shared(Ty::F32, kLocalSize, "p_sh");
    const Shared red = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val h = wg[0];
    const Val tok = wg[1];
    const Val nh = pc[1];
    const Val nkv = pc[2];
    const Val D = pc[3];
    const Val win = pc[4];
    const Val blk_sz = pc[5];
    const Val d4 = D >> 2u;
    const Val group = m.udiv(nh, nkv);
    const Val kvh = m.udiv(h, group);
    const Val q_row = (tok * nh) + h;
    const Val q_base = q_row * d4;
    m.for_range(lid, d4, kLocalSize, [&](Val i) {
        const Ptr dst = qsh[i];
        const Val q = m.load(Q[q_base + i]);
        m.store(dst, q * pc[6]);
    });
    m.barrier();
    const Val end_pos = (pc[0] + tok) + 1u;
    const Val use_win = (win > 0.0) & (end_pos > win);
    const Val lo = m.select(use_win, end_pos - win, 0.0);
    const Val span = end_pos - lo;
    const Var m_run = m.var(Ty::F32, kNegBig);
    const Var l_run = m.var(Ty::F32, 0.0);
    const Var acc0 = m.var(Ty::F32, 0.0);
    const Var acc1 = m.var(Ty::F32, 0.0);
    const Val d0 = lid;
    const Val d1 = lid + kLocalSize;
    m.for_range(0u, span, kLocalSize, [&](Val t0) {
        const Val rel = t0 + lid;
        const Val valid = rel < span;
        const Var sc = m.var(Ty::F32, kNegBig);
        m.if_(valid, [&] {
            const Val s = lo + rel;
            const Val lb = m.udiv(s, blk_sz);
            const Val off = s - (lb * blk_sz);
            const Val pb_id = m.load(PT[lb]);
            const Val ps = (pb_id * blk_sz) + off;
            const Val kb = ((ps * nkv) + kvh) * d4;
            const Var dsum = m.var(Ty::F32, 0.0);
            m.for_range(0u, d4, 1u, [&](Val j) {
                const Val kv = m.load(K[kb + j]);
                const Val qv = m.load(qsh[j]);
                dsum.set(dsum.get() + m.dot(kv, qv));
            });
            sc.set(dsum.get());
        });
        const Val score = sc.get();
        const Val tile_max = m.reduce(red, lid, score, false);
        const Val m_old = m_run.get();
        const Val m_new = m.ext(glsl::FMax, Ty::F32, {m_old, tile_max});
        const Val e = m.ext(glsl::Exp, Ty::F32, {score - m_new});
        const Val p = m.select(valid, e, 0.0);
        m.store(psh[lid], p);
        const Val tile_sum = m.reduce(red, lid, p, true);
        const Val corr = m.ext(glsl::Exp, Ty::F32, {m_old - m_new});
        l_run.set(m.ext(glsl::Fma, Ty::F32, {l_run.get(), corr, tile_sum}));
        acc0.set(acc0.get() * corr);
        acc1.set(acc1.get() * corr);
        const Val rem = span - t0;
        const Val loc = m.cu(kLocalSize);
        const Val cnt = m.ext(glsl::UMin, Ty::U32, {rem, loc});
        m.for_range(0u, cnt, 1u, [&](Val jj) {
            const Val pj = m.load(psh[jj]);
            const Val tj = lo + (t0 + jj);
            const Val lb = m.udiv(tj, blk_sz);
            const Val off = tj - (lb * blk_sz);
            const Val pb_id = m.load(PT[lb]);
            const Val ps = (pb_id * blk_sz) + off;
            const Val vb = ((ps * nkv) + kvh) * D;
            m.if_(d0 < D, [&] {
                const Val v = m.load(V[vb + d0]);
                acc0.set(m.ext(glsl::Fma, Ty::F32, {pj, v, acc0.get()}));
            });
            m.if_(d1 < D, [&] {
                const Val v = m.load(V[vb + d1]);
                acc1.set(m.ext(glsl::Fma, Ty::F32, {pj, v, acc1.get()}));
            });
        });
        m_run.set(m_new);
        m.barrier();
    });
    const Val inv_l = 1.0 / l_run.get();
    const Val o_base = q_row * D;
    m.if_(d0 < D, [&] { m.store(O[o_base + d0], acc0.get() * inv_l); });
    m.if_(d1 < D, [&] { m.store(O[o_base + d1], acc1.get() * inv_l); });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// Quantize & scatter K[T, kv_dim] and V[T, kv_dim] (kv_dim % 32 == 0) into compressed Q8 GPU KV cache
// at positions [start_pos, start_pos + T). Each 32-element block = 9 u32 words (36 B, 3.56x vs FP32):
//   word 0    = bitcast<u32>(d),  d = amax / 127.0f
//   words 1..8 = 32 packed biased uint8 values u = clamp(floor(x/d + 128.5), 1, 255), x_hat = (u - 128) * d.
inline std::vector<uint32_t> k_kv_write_q8(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("kv_write_q8");
    const Buffer k_in = m.buffer(0, Ty::V4F, "k_in", true);
    const Buffer v_in = m.buffer(1, Ty::V4F, "v_in", true);
    const Buffer k_dst = m.buffer(2, Ty::U32, "k_dst");
    const Buffer v_dst = m.buffer(3, Ty::U32, "v_dst");
    const auto pc = m.push_constants({{"start_pos", Ty::U32}, {"kv_dim", Ty::U32}, {"T", Ty::U32}});
    const Val idx = linear_invocation(m);
    const Val bpt = pc[1] >> 5u;
    const Val total = pc[2] * bpt;
    m.if_(idx < total, [&] {
        const Val t = m.udiv(idx, bpt);
        const Val b = idx % bpt;
        const Val in_v4 = idx << 3u;
        const Val dst_w = (((pc[0] + t) * bpt) + b) * kKvQ8BlockWords;
        const Val c128_5 = f4c(m, 128.5), c1 = f4c(m, 1.0), c255 = f4c(m, 255.0);
        const Val eps = m.cf(1e-30);
        auto quant_store = [&](const Buffer& src, const Buffer& dst) {
            Val v[8];
            for (uint32_t j = 0; j < 8; ++j) v[j] = m.load(src[in_v4 + j]);
            Val a4 = m.ext(glsl::FAbs, Ty::V4F, {v[0]});
            for (uint32_t j = 1; j < 8; ++j) a4 = m.ext(glsl::FMax, Ty::V4F, {a4, m.ext(glsl::FAbs, Ty::V4F, {v[j]})});
            const Val m01 = m.ext(glsl::FMax, Ty::F32, {a4[0], a4[1]});
            const Val m23 = m.ext(glsl::FMax, Ty::F32, {a4[2], a4[3]});
            const Val amax = m.ext(glsl::FMax, Ty::F32, {m01, m23});
            const Val d = amax * (1.0 / 127.0);
            const Val safe_amax = m.ext(glsl::FMax, Ty::F32, {amax, eps});
            const Val inv_d = m.select(amax > 0.0, 127.0 / safe_amax, 0.0);
            m.store(dst[dst_w], m.bitcast_u32(d));
            for (uint32_t j = 0; j < 8; ++j) {
                const Val qf = m.ext(glsl::Floor, Ty::V4F, {(v[j] * inv_d) + c128_5});
                const Val qc = m.ext(glsl::FMin, Ty::V4F, {m.ext(glsl::FMax, Ty::V4F, {qf, c1}), c255});
                const Val qu = m.to_u32(qc);
                const Val pk = ((qu[0] | (qu[1] << 8u)) | (qu[2] << 16u)) | (qu[3] << 24u);
                m.store(dst[dst_w + (1u + j)], pk);
            }
        };
        quant_store(k_in, k_dst);
        quant_store(v_in, v_dst);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// Quantize & scatter K[T, kv_dim] and V[T, kv_dim] (kv_dim % 32 == 0) into compressed asymmetric Q4 GPU KV cache
// at positions [start_pos, start_pos + T). Each 32-element block = 6 u32 words (24 B, 5.33x vs FP32):
//   word 0     = bitcast<u32>(mn)
//   word 1     = bitcast<u32>(d),  d = (mx - mn) / 15.0f
//   words 2..5 = 32 sequential 4-bit nibbles (8 nibbles/word), x_hat = mn + q * d.
inline std::vector<uint32_t> k_kv_write_q4(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("kv_write_q4");
    const Buffer k_in = m.buffer(0, Ty::V4F, "k_in", true);
    const Buffer v_in = m.buffer(1, Ty::V4F, "v_in", true);
    const Buffer k_dst = m.buffer(2, Ty::U32, "k_dst");
    const Buffer v_dst = m.buffer(3, Ty::U32, "v_dst");
    const auto pc = m.push_constants({{"start_pos", Ty::U32}, {"kv_dim", Ty::U32}, {"T", Ty::U32}, {"window", Ty::U32}});
    const Val idx = linear_invocation(m);
    const Val bpt = pc[1] >> 5u;
    const Val total = pc[2] * bpt;
    const Val win = pc[3];
    const Val has_win = win > 0.0;
    const Val win_mask = win - 1u;
    m.if_(idx < total, [&] {
        const Val t = m.udiv(idx, bpt);
        const Val b = idx % bpt;
        const Val in_v4 = idx << 3u;
        const Val pos_raw = pc[0] + t;
        const Val pos = m.select(has_win, pos_raw & win_mask, pos_raw);
        const Val dst_w = ((pos * bpt) + b) * kKvQ4BlockWords;
        const Val c0_5 = f4c(m, 0.5), c0 = f4c(m, 0.0), c15 = f4c(m, 15.0);
        const Val eps = m.cf(1e-30);
        auto quant_store = [&](const Buffer& src, const Buffer& dst) {
            Val v[8];
            for (uint32_t j = 0; j < 8; ++j) v[j] = m.load(src[in_v4 + j]);
            Val mn4 = v[0], mx4 = v[0];
            for (uint32_t j = 1; j < 8; ++j) {
                mn4 = m.ext(glsl::FMin, Ty::V4F, {mn4, v[j]});
                mx4 = m.ext(glsl::FMax, Ty::V4F, {mx4, v[j]});
            }
            const Val mn = m.ext(glsl::FMin, Ty::F32, {m.ext(glsl::FMin, Ty::F32, {mn4[0], mn4[1]}),
                                                       m.ext(glsl::FMin, Ty::F32, {mn4[2], mn4[3]})});
            const Val mx = m.ext(glsl::FMax, Ty::F32, {m.ext(glsl::FMax, Ty::F32, {mx4[0], mx4[1]}),
                                                       m.ext(glsl::FMax, Ty::F32, {mx4[2], mx4[3]})});
            const Val span = mx - mn;
            const Val d = span * (1.0 / 15.0);
            const Val safe_span = m.ext(glsl::FMax, Ty::F32, {span, eps});
            const Val inv_d = m.select(span > 0.0, 15.0 / safe_span, 0.0);
            m.store(dst[dst_w], m.bitcast_u32(mn));
            m.store(dst[dst_w + 1u], m.bitcast_u32(d));
            const Val v_mn = m.vec(Ty::V4F, {mn, mn, mn, mn});
            auto pack4 = [&](Val vj) {
                const Val qf = m.ext(glsl::Floor, Ty::V4F, {((vj - v_mn) * inv_d) + c0_5});
                const Val qc = m.ext(glsl::FMin, Ty::V4F, {m.ext(glsl::FMax, Ty::V4F, {qf, c0}), c15});
                const Val qu = m.to_u32(qc);
                return ((qu[0] | (qu[1] << 4u)) | (qu[2] << 8u)) | (qu[3] << 12u);
            };
            for (uint32_t j = 0; j < 4; ++j) {
                const Val lo16 = pack4(v[2 * j]);
                const Val hi16 = pack4(v[2 * j + 1]);
                m.store(dst[dst_w + (2u + j)], lo16 | (hi16 << 16u));
            }
        };
        quant_store(k_in, k_dst);
        quant_store(v_in, v_dst);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// Batched causal GQA flash-decoding attention reading compressed Q8 (9 u32 words / 32 elems) K/V buffers.
// head_dim % 32 == 0, head_dim <= 256. Same push-constant layout & dispatch grid as attn_causal_f32.
inline std::vector<uint32_t> k_attn_causal_q8(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("attn_causal_q8");
    const Buffer Q = m.buffer(0, Ty::V4F, "Q", true);
    const Buffer K = m.buffer(1, Ty::U32, "K", true);
    const Buffer V = m.buffer(2, Ty::U32, "V", true);
    const Buffer O = m.buffer(3, Ty::F32, "O");
    const auto pc = m.push_constants({{"start_pos", Ty::U32}, {"n_heads", Ty::U32}, {"n_kv_heads", Ty::U32},
                                      {"head_dim", Ty::U32}, {"window", Ty::U32}, {"scale", Ty::F32}});
    const Shared qsh = m.shared(Ty::V4F, kAttnMaxHeadDim / 4, "q_sh");
    const Shared psh = m.shared(Ty::F32, kLocalSize, "p_sh");
    const Shared red = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val h = wg[0], tok = wg[1];
    const Val nh = pc[1], nkv = pc[2], D = pc[3], win = pc[4];
    const Val d4 = D >> 2u;
    const Val bph = D >> 5u;
    const Val group = m.udiv(nh, nkv);
    const Val kvh = m.udiv(h, group);
    const Val q_row = (tok * nh) + h;
    const Val q_base = q_row * d4;
    m.for_range(lid, d4, kLocalSize, [&](Val i) {
        m.store(qsh[i], m.load(Q[q_base + i]) * pc[5]);
    });
    m.barrier();
    const Val end_pos = (pc[0] + tok) + 1u;
    const Val use_win = (win > 0.0) & (end_pos > win);
    const Val lo = m.select(use_win, end_pos - win, 0.0);
    const Val span = end_pos - lo;
    const Var m_run = m.var(Ty::F32, kNegBig);
    const Var l_run = m.var(Ty::F32, 0.0);
    const Var acc0 = m.var(Ty::F32, 0.0);
    const Var acc1 = m.var(Ty::F32, 0.0);
    const Val d0 = lid;
    const Val d1 = lid + kLocalSize;
    const Val b0 = d0 >> 5u, in_b0 = d0 & 31u;
    const Val w_off0 = 1u + (in_b0 >> 2u), sh0 = (in_b0 & 3u) << 3u;
    const Val b1 = d1 >> 5u, in_b1 = d1 & 31u;
    const Val w_off1 = 1u + (in_b1 >> 2u), sh1 = (in_b1 & 3u) << 3u;
    const Val sh_b = m.cvec(Ty::V4U, {0, 8, 16, 24});
    const Val m255 = u4c(m, 255);
    const Val c128 = f4c(m, 128.0);
    m.for_range(0u, span, kLocalSize, [&](Val t0) {
        const Val rel = t0 + lid;
        const Val valid = rel < span;
        const Var sc = m.var(Ty::F32, kNegBig);
        m.if_(valid, [&] {
            const Val s = lo + rel;
            const Val kb_h = ((s * nkv) + kvh) * bph;
            const Var dsum = m.var(Ty::F32, 0.0);
            m.for_range(0u, bph, 1u, [&](Val b) {
                const Val bw = (kb_h + b) * kKvQ8BlockWords;
                const Val kd = m.bitcast_f32(m.load(K[bw]));
                const Val qb = b << 3u;
                Val bdot{};
                for (uint32_t j = 0; j < 8; ++j) {
                    const Val w = m.load(K[bw + (1u + j)]);
                    const Val kv = m.to_f32((m.vec(Ty::V4U, {w, w, w, w}) >> sh_b) & m255) - c128;
                    const Val dj = m.dot(kv, m.load(qsh[qb + j]));
                    bdot = j == 0 ? dj : bdot + dj;
                }
                dsum.set(m.ext(glsl::Fma, Ty::F32, {kd, bdot, dsum.get()}));
            });
            sc.set(dsum.get());
        });
        const Val score = sc.get();
        const Val tile_max = m.reduce(red, lid, score, false);
        const Val m_old = m_run.get();
        const Val m_new = m.ext(glsl::FMax, Ty::F32, {m_old, tile_max});
        const Val e = m.ext(glsl::Exp, Ty::F32, {score - m_new});
        const Val p = m.select(valid, e, 0.0);
        m.store(psh[lid], p);
        const Val tile_sum = m.reduce(red, lid, p, true);
        const Val corr = m.ext(glsl::Exp, Ty::F32, {m_old - m_new});
        l_run.set(m.ext(glsl::Fma, Ty::F32, {l_run.get(), corr, tile_sum}));
        acc0.set(acc0.get() * corr);
        acc1.set(acc1.get() * corr);
        const Val cnt = m.ext(glsl::UMin, Ty::U32, {span - t0, m.cu(kLocalSize)});
        m.for_range(0u, cnt, 1u, [&](Val jj) {
            const Val pj = m.load(psh[jj]);
            const Val tj = lo + (t0 + jj);
            const Val vb_h = ((tj * nkv) + kvh) * bph;
            m.if_(d0 < D, [&] {
                const Val bw = (vb_h + b0) * kKvQ8BlockWords;
                const Val vd = m.bitcast_f32(m.load(V[bw]));
                const Val u = (m.load(V[bw + w_off0]) >> sh0) & 255u;
                const Val v = (m.to_f32(u) - 128.0) * vd;
                acc0.set(m.ext(glsl::Fma, Ty::F32, {pj, v, acc0.get()}));
            });
            m.if_(d1 < D, [&] {
                const Val bw = (vb_h + b1) * kKvQ8BlockWords;
                const Val vd = m.bitcast_f32(m.load(V[bw]));
                const Val u = (m.load(V[bw + w_off1]) >> sh1) & 255u;
                const Val v = (m.to_f32(u) - 128.0) * vd;
                acc1.set(m.ext(glsl::Fma, Ty::F32, {pj, v, acc1.get()}));
            });
        });
        m_run.set(m_new);
        m.barrier();
    });
    const Val inv_l = 1.0 / l_run.get();
    const Val o_base = q_row * D;
    m.if_(d0 < D, [&] { m.store(O[o_base + d0], acc0.get() * inv_l); });
    m.if_(d1 < D, [&] { m.store(O[o_base + d1], acc1.get() * inv_l); });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// Batched causal GQA flash-decoding attention reading compressed asymmetric Q4 (6 u32 words / 32 elems) K/V buffers.
// Precomputes per-32-block Q sums into qsum_sh[8] once per head/token for zero per-key offset overhead.
inline std::vector<uint32_t> k_attn_causal_q4(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("attn_causal_q4");
    const Buffer Q = m.buffer(0, Ty::V4F, "Q", true);
    const Buffer K = m.buffer(1, Ty::U32, "K", true);
    const Buffer V = m.buffer(2, Ty::U32, "V", true);
    const Buffer O = m.buffer(3, Ty::F32, "O");
    const auto pc = m.push_constants({{"start_pos", Ty::U32}, {"n_heads", Ty::U32}, {"n_kv_heads", Ty::U32},
                                      {"head_dim", Ty::U32}, {"window", Ty::U32}, {"scale", Ty::F32},
                                      {"kv_ring", Ty::U32}});
    const Shared qsh = m.shared(Ty::V4F, kAttnMaxHeadDim / 4, "q_sh");
    const Shared qsum_sh = m.shared(Ty::F32, kAttnMaxHeadDim / 32, "qsum_sh");
    const Shared psh = m.shared(Ty::F32, kLocalSize, "p_sh");
    const Shared red = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val h = wg[0], tok = wg[1];
    const Val nh = pc[1], nkv = pc[2], D = pc[3], win = pc[4];
    const Val d4 = D >> 2u;
    const Val bph = D >> 5u;
    const Val group = m.udiv(nh, nkv);
    const Val kvh = m.udiv(h, group);
    const Val q_row = (tok * nh) + h;
    const Val q_base = q_row * d4;
    m.for_range(lid, d4, kLocalSize, [&](Val i) {
        m.store(qsh[i], m.load(Q[q_base + i]) * pc[5]);
    });
    m.barrier();
    m.if_(lid < bph, [&] {
        const Val qb = lid << 3u;
        Val s4 = m.load(qsh[qb]);
        for (uint32_t j = 1; j < 8; ++j) s4 = s4 + m.load(qsh[qb + j]);
        m.store(qsum_sh[lid], m.dot(s4, f4c(m, 1.0)));
    });
    m.barrier();
    const Val end_pos = (pc[0] + tok) + 1u;
    const Val use_win = (win > 0.0) & (end_pos > win);
    const Val lo = m.select(use_win, end_pos - win, 0.0);
    const Val span = end_pos - lo;
    const Var m_run = m.var(Ty::F32, kNegBig);
    const Var l_run = m.var(Ty::F32, 0.0);
    const Var acc0 = m.var(Ty::F32, 0.0);
    const Var acc1 = m.var(Ty::F32, 0.0);
    const Var acc2 = m.var(Ty::F32, 0.0);
    const Var acc3 = m.var(Ty::F32, 0.0);
    const Val d0 = lid;
    const Val d1 = lid + kLocalSize;
    const Val d2 = lid + (2u * kLocalSize);
    const Val d3 = lid + (3u * kLocalSize);
    const Val b0 = d0 >> 5u, in_b0 = d0 & 31u;
    const Val w_off0 = 2u + (in_b0 >> 3u), sh0 = (in_b0 & 7u) << 2u;
    const Val b1 = d1 >> 5u, in_b1 = d1 & 31u;
    const Val w_off1 = 2u + (in_b1 >> 3u), sh1 = (in_b1 & 7u) << 2u;
    const Val b2 = d2 >> 5u, in_b2 = d2 & 31u;
    const Val w_off2 = 2u + (in_b2 >> 3u), sh2 = (in_b2 & 7u) << 2u;
    const Val b3 = d3 >> 5u, in_b3 = d3 & 31u;
    const Val w_off3 = 2u + (in_b3 >> 3u), sh3 = (in_b3 & 7u) << 2u;
    const Val kv_ring = pc[6];
    const Val ring_mask = kv_ring - 1u;
    const Val has_ring = kv_ring > 0.0;
    const Val sh_lo = m.cvec(Ty::V4U, {0, 4, 8, 12});
    const Val sh_hi = m.cvec(Ty::V4U, {16, 20, 24, 28});
    const Val m15 = u4c(m, 15);
    m.for_range(0u, span, kLocalSize, [&](Val t0) {
        const Val rel = t0 + lid;
        const Val valid = rel < span;
        const Var sc = m.var(Ty::F32, kNegBig);
        m.if_(valid, [&] {
            const Val s_raw = lo + rel;
            const Val s = m.select(has_ring, s_raw & ring_mask, s_raw);
            const Val kb_h = ((s * nkv) + kvh) * bph;
            const Var dsum = m.var(Ty::F32, 0.0);
            m.for_range(0u, bph, 1u, [&](Val b) {
                const Val bw = (kb_h + b) * kKvQ4BlockWords;
                const Val kmn = m.bitcast_f32(m.load(K[bw]));
                const Val kd = m.bitcast_f32(m.load(K[bw + 1u]));
                const Val qb = b << 3u;
                Val bdot{};
                for (uint32_t j = 0; j < 4; ++j) {
                    const Val w = m.load(K[bw + (2u + j)]);
                    const Val wv = m.vec(Ty::V4U, {w, w, w, w});
                    const Val qlo = m.to_f32((wv >> sh_lo) & m15);
                    const Val qhi = m.to_f32((wv >> sh_hi) & m15);
                    const Val dj = m.dot(qlo, m.load(qsh[qb + (2 * j)])) +
                                   m.dot(qhi, m.load(qsh[qb + (2 * j + 1)]));
                    bdot = j == 0 ? dj : bdot + dj;
                }
                const Val a1 = m.ext(glsl::Fma, Ty::F32, {kmn, m.load(qsum_sh[b]), dsum.get()});
                dsum.set(m.ext(glsl::Fma, Ty::F32, {kd, bdot, a1}));
            });
            sc.set(dsum.get());
        });
        const Val score = sc.get();
        const Val tile_max = m.reduce(red, lid, score, false);
        const Val m_old = m_run.get();
        const Val m_new = m.ext(glsl::FMax, Ty::F32, {m_old, tile_max});
        const Val e = m.ext(glsl::Exp, Ty::F32, {score - m_new});
        const Val p = m.select(valid, e, 0.0);
        m.store(psh[lid], p);
        const Val tile_sum = m.reduce(red, lid, p, true);
        const Val corr = m.ext(glsl::Exp, Ty::F32, {m_old - m_new});
        l_run.set(m.ext(glsl::Fma, Ty::F32, {l_run.get(), corr, tile_sum}));
        acc0.set(acc0.get() * corr);
        acc1.set(acc1.get() * corr);
        acc2.set(acc2.get() * corr);
        acc3.set(acc3.get() * corr);
        const Val cnt = m.ext(glsl::UMin, Ty::U32, {span - t0, m.cu(kLocalSize)});
        m.for_range(0u, cnt, 1u, [&](Val jj) {
            const Val pj = m.load(psh[jj]);
            const Val tj_raw = lo + (t0 + jj);
            const Val tj = m.select(has_ring, tj_raw & ring_mask, tj_raw);
            const Val vb_h = ((tj * nkv) + kvh) * bph;
            m.if_(d0 < D, [&] {
                const Val bw = (vb_h + b0) * kKvQ4BlockWords;
                const Val vmn = m.bitcast_f32(m.load(V[bw]));
                const Val vd = m.bitcast_f32(m.load(V[bw + 1u]));
                const Val q = (m.load(V[bw + w_off0]) >> sh0) & 15u;
                const Val v = m.ext(glsl::Fma, Ty::F32, {m.to_f32(q), vd, vmn});
                acc0.set(m.ext(glsl::Fma, Ty::F32, {pj, v, acc0.get()}));
            });
            m.if_(d1 < D, [&] {
                const Val bw = (vb_h + b1) * kKvQ4BlockWords;
                const Val vmn = m.bitcast_f32(m.load(V[bw]));
                const Val vd = m.bitcast_f32(m.load(V[bw + 1u]));
                const Val q = (m.load(V[bw + w_off1]) >> sh1) & 15u;
                const Val v = m.ext(glsl::Fma, Ty::F32, {m.to_f32(q), vd, vmn});
                acc1.set(m.ext(glsl::Fma, Ty::F32, {pj, v, acc1.get()}));
            });
            m.if_(d2 < D, [&] {
                const Val bw = (vb_h + b2) * kKvQ4BlockWords;
                const Val vmn = m.bitcast_f32(m.load(V[bw]));
                const Val vd = m.bitcast_f32(m.load(V[bw + 1u]));
                const Val q = (m.load(V[bw + w_off2]) >> sh2) & 15u;
                const Val v = m.ext(glsl::Fma, Ty::F32, {m.to_f32(q), vd, vmn});
                acc2.set(m.ext(glsl::Fma, Ty::F32, {pj, v, acc2.get()}));
            });
            m.if_(d3 < D, [&] {
                const Val bw = (vb_h + b3) * kKvQ4BlockWords;
                const Val vmn = m.bitcast_f32(m.load(V[bw]));
                const Val vd = m.bitcast_f32(m.load(V[bw + 1u]));
                const Val q = (m.load(V[bw + w_off3]) >> sh3) & 15u;
                const Val v = m.ext(glsl::Fma, Ty::F32, {m.to_f32(q), vd, vmn});
                acc3.set(m.ext(glsl::Fma, Ty::F32, {pj, v, acc3.get()}));
            });
        });
        m_run.set(m_new);
        m.barrier();
    });
    const Val inv_l = 1.0 / l_run.get();
    const Val o_base = q_row * D;
    m.if_(d0 < D, [&] { m.store(O[o_base + d0], acc0.get() * inv_l); });
    m.if_(d1 < D, [&] { m.store(O[o_base + d1], acc1.get() * inv_l); });
    m.if_(d2 < D, [&] { m.store(O[o_base + d2], acc2.get() * inv_l); });
    m.if_(d3 < D, [&] { m.store(O[o_base + d3], acc3.get() * inv_l); });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_add_scale_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("add_scale_f32");
    const Buffer A = m.buffer(0, Ty::F32, "a", true);
    const Buffer B = m.buffer(1, Ty::F32, "b", true);
    const Buffer O = m.buffer(2, Ty::F32, "out");
    const auto pc = m.push_constants({{"n", Ty::U32}, {"scale", Ty::F32}});
    const Val idx = linear_invocation(m);
    m.if_(idx < pc[0], [&] {
        m.store(O[idx], (m.load(A[idx]) + m.load(B[idx])) * pc[1]);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_softcap_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("softcap_f32");
    const Buffer X = m.buffer(0, Ty::F32, "x");
    const auto pc = m.push_constants({{"n", Ty::U32}, {"cap", Ty::F32}});
    const Val idx = linear_invocation(m);
    m.if_(idx < pc[0], [&] {
        const Val v = m.load(X[idx]) / pc[1];
        const Val vc = m.ext(glsl::FMin, Ty::F32, {m.ext(glsl::FMax, Ty::F32, {v, m.cf(-10.0f)}), m.cf(10.0f)});
        m.store(X[idx], m.ext(glsl::Tanh, Ty::F32, {vc}) * pc[1]);
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_moe_topk_softmax_f32(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("moe_topk_softmax_f32");
    const Buffer Logits = m.buffer(0, Ty::F32, "logits", true);
    const Buffer DownScale = m.buffer(1, Ty::F32, "down_scale", true);
    const Buffer OutIds = m.buffer(2, Ty::U32, "out_ids");
    const Buffer OutW = m.buffer(3, Ty::F32, "out_w");
    const auto pc = m.push_constants({{"E", Ty::U32}, {"K_top", Ty::U32}});
    const Shared psh = m.shared(Ty::F32, kLocalSize, "probs");
    const Shared red = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val tok = m.builtin(builtin::WorkgroupId)[0];
    const Val E = pc[0];
    const Val K_top = pc[1];
    const Val valid = lid < E;
    const Val raw = m.select(valid, m.load(Logits[(tok * E) + m.ext(glsl::UMin, Ty::U32, {lid, E - 1u})]), m.cf(-1e30f));
    const Val mx = m.reduce(red, lid, raw, false);
    const Val ex = m.select(valid, m.ext(glsl::Exp, Ty::F32, {raw - mx}), 0.0);
    const Val sm = m.reduce(red, lid, ex, true);
    const Val pr = ex / sm;
    m.store(psh[lid], m.select(valid, pr, m.cf(-1.0f)));
    m.barrier();
    m.if_(m.eq(lid, 0), [&] {
        const Var wsum = m.var(Ty::F32, 0.0);
        m.for_range(0u, K_top, 1u, [&](Val k) {
            const Var best_v = m.var(Ty::F32, -2.0);
            const Var best_i = m.var(Ty::U32, 0u);
            m.for_range(0u, E, 1u, [&](Val e) {
                const Val pv = m.load(psh[e]);
                m.if_(pv > best_v.get(), [&] {
                    best_v.set(pv);
                    best_i.set(e);
                });
            });
            const Val bi = best_i.get();
            const Val bv = best_v.get();
            m.store(OutIds[(tok * K_top) + k], bi);
            m.store(OutW[(tok * K_top) + k], bv);
            m.store(psh[bi], m.cf(-2.0f));
            wsum.set(wsum.get() + bv);
        });
        const Val denom = m.ext(glsl::FMax, Ty::F32, {wsum.get(), m.cf(6.103515625e-5f)});
        const Val inv_d = 1.0 / denom;
        m.for_range(0u, K_top, 1u, [&](Val k) {
            const Val bi = m.load(OutIds[(tok * K_top) + k]);
            const Val ds = m.load(DownScale[bi]);
            const Val nw = (m.load(OutW[(tok * K_top) + k]) * inv_d) * ds;
            m.store(OutW[(tok * K_top) + k], nw);
        });
    });
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline Val q4_0_half_dot(Module& m, const Buffer& W, Val g, Val sub, Val xbase, const Buffer& x,
                         Val sh_lo, Val sh_hi, Val mask, Val eight) {
    const Val w0 = (g * 9u) >> 1u;
    const Val odd = g & 1u;
    const Val u0 = m.load(W[w0]);
    const Val is_odd = m.ne(odd, 0);
    const Val d_half = m.select(is_odd, u0 >> 16u, u0 & 65535u);
    const Val d = half_to_f32(m, d_half);
    const Val u1 = m.load(W[w0 + 1u]);
    const Val u2 = m.load(W[w0 + 2u]);
    const Val u3 = m.load(W[w0 + 3u]);
    const Val u4 = m.load(W[w0 + 4u]);
    const Val qw0 = m.select(is_odd, u1, (u0 >> 16u) | (u1 << 16u));
    const Val qw1 = m.select(is_odd, u2, (u1 >> 16u) | (u2 << 16u));
    const Val qw2 = m.select(is_odd, u3, (u2 >> 16u) | (u3 << 16u));
    const Val qw3 = m.select(is_odd, u4, (u3 >> 16u) | (u4 << 16u));
    const Val qws[4] = {qw0, qw1, qw2, qw3};
    const Val is_hi = m.ne(sub, 0);
    const Val sh = m.select(is_hi, sh_hi, sh_lo);
    const Val xb = xbase + (sub << 2u);
    Val sum = m.cf(0.0f);
    for (uint32_t j = 0; j < 4; ++j) {
        const Val wv = m.vec(Ty::V4U, {qws[j], qws[j], qws[j], qws[j]});
        const Val qf = m.to_f32((wv >> sh) & mask) - eight;
        const Val xv = m.load(x[xb + j]);
        const Val dj = m.dot(qf, xv);
        sum = (j == 0) ? dj : (sum + dj);
    }
    return sum * d;
}

inline Val q4_0_block_dot_x(Module& m, const Buffer& W, Val g, const Val xlo[4], const Val xhi[4],
                            Val sh_lo, Val sh_hi, Val mask, Val eight) {
    const Val w0 = (g * 9u) >> 1u;
    const Val odd = g & 1u;
    const Val u0 = m.load(W[w0]);
    const Val is_odd = m.ne(odd, 0);
    const Val d_half = m.select(is_odd, u0 >> 16u, u0 & 65535u);
    const Val d = half_to_f32(m, d_half);
    const Val u1 = m.load(W[w0 + 1u]);
    const Val u2 = m.load(W[w0 + 2u]);
    const Val u3 = m.load(W[w0 + 3u]);
    const Val u4 = m.load(W[w0 + 4u]);
    const Val qw0 = m.select(is_odd, u1, (u0 >> 16u) | (u1 << 16u));
    const Val qw1 = m.select(is_odd, u2, (u1 >> 16u) | (u2 << 16u));
    const Val qw2 = m.select(is_odd, u3, (u2 >> 16u) | (u3 << 16u));
    const Val qw3 = m.select(is_odd, u4, (u3 >> 16u) | (u4 << 16u));
    const Val qws[4] = {qw0, qw1, qw2, qw3};
    Val sum = m.cf(0.0f);
    for (uint32_t j = 0; j < 4; ++j) {
        const Val wv = m.vec(Ty::V4U, {qws[j], qws[j], qws[j], qws[j]});
        const Val lo = m.to_f32((wv >> sh_lo) & mask) - eight;
        const Val hi = m.to_f32((wv >> sh_hi) & mask) - eight;
        const Val dj = m.dot(lo, xlo[j]) + m.dot(hi, xhi[j]);
        sum = (j == 0) ? dj : (sum + dj);
    }
    return sum * d;
}

inline Val q4_0_block_dot(Module& m, const Buffer& W, Val g, Val xbase, const Buffer& x,
                          Val sh_lo, Val sh_hi, Val mask, Val eight) {
    Val xlo[4], xhi[4];
    for (uint32_t j = 0; j < 4; ++j) {
        xlo[j] = m.load(x[xbase + j]);
        xhi[j] = m.load(x[xbase + (4u + j)]);
    }
    return q4_0_block_dot_x(m, W, g, xlo, xhi, sh_lo, sh_hi, mask, eight);
}

inline std::vector<uint32_t> k_gemv_moe_q4_0_gate_up_gelu(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gemv_moe_q4_0_gate_up_gelu");
    const Buffer W0 = m.buffer(0, Ty::U32, "W0", true);
    const Buffer W1 = m.buffer(1, Ty::U32, "W1", true);
    const Buffer W2 = m.buffer(2, Ty::U32, "W2", true);
    const Buffer W3 = m.buffer(3, Ty::U32, "W3", true);
    const Buffer X = m.buffer(4, Ty::V4F, "x", true);
    const Buffer TopIds = m.buffer(5, Ty::U32, "topk_ids", true);
    const Buffer Out = m.buffer(6, Ty::F32, "out");
    const auto pc = m.push_constants({{"Ie", Ty::U32}, {"K", Ty::U32}, {"K_top", Ty::U32}, {"exp_per_bank", Ty::U32}});
    const Shared red_g = m.shared(Ty::F32, kLocalSize, "red_g");
    const Shared red_u = m.shared(Ty::F32, kLocalSize, "red_u");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val row_in_wg = lid >> 5u;
    const Val lane = lid & 31u;
    const Val row = (wg[0] << 2u) + row_in_wg;
    const Val k = wg[1];
    const Val tok = wg[2];
    const Val Ie = pc[0], K = pc[1], K_top = pc[2], epb = pc[3];
    const Val valid = row < Ie;
    const Val rowc = m.select(valid, row, 0.0);
    const Val nblk = K >> 5u;
    const Val e = m.load(TopIds[(tok * K_top) + k]);
    const Val bank = m.udiv(e, epb);
    const Val le = e - (bank * epb);
    const Val g_row_blk = (((le * (Ie * 2u)) + rowc) * nblk);
    const Val u_row_blk = (((le * (Ie * 2u)) + (Ie + rowc)) * nblk);
    const Val xoff = tok * (K >> 2u);
    const Val sh_lo = m.cvec(Ty::V4U, {0, 8, 16, 24});
    const Val sh_hi = m.cvec(Ty::V4U, {4, 12, 20, 28});
    const Val mask = m.cvec(Ty::V4U, {15, 15, 15, 15});
    const Val eight = m.cvec(Ty::V4F, {8.0, 8.0, 8.0, 8.0});
    const Var g_acc = m.var(Ty::F32, 0.0);
    const Var u_acc = m.var(Ty::F32, 0.0);
    auto accum_bank = [&](const Buffer& W) {
        m.for_range(lane, nblk, 32u, [&](Val b) {
            const Val xb = xoff + (b << 3u);
            Val xlo[4], xhi[4];
            for (uint32_t j = 0; j < 4; ++j) {
                xlo[j] = m.load(X[xb + j]);
                xhi[j] = m.load(X[xb + (4u + j)]);
            }
            g_acc.set(g_acc.get() + q4_0_block_dot_x(m, W, g_row_blk + b, xlo, xhi, sh_lo, sh_hi, mask, eight));
            u_acc.set(u_acc.get() + q4_0_block_dot_x(m, W, u_row_blk + b, xlo, xhi, sh_lo, sh_hi, mask, eight));
        });
    };
    m.if_(m.eq(bank, 0), [&] { accum_bank(W0); });
    m.if_(m.eq(bank, 1), [&] { accum_bank(W1); });
    m.if_(m.eq(bank, 2), [&] { accum_bank(W2); });
    m.if_(m.eq(bank, 3), [&] { accum_bank(W3); });
    if (m.use_subgroups()) {
        const Val sg_sz = m.builtin_u32(builtin::SubgroupSize);
        m.if_(m.eq(sg_sz, 32), [&] {
            const Val gv = m.subgroup_reduce(g_acc.get(), true);
            const Val uv = m.subgroup_reduce(u_acc.get(), true);
            m.if_(m.eq(lane, 0) & valid, [&] {
                const Val g3 = (gv * gv) * gv;
                const Val ir = (gv + (g3 * 0.044715)) * 0.7978845608028654;
                const Val ic = m.ext(glsl::FMin, Ty::F32, {m.ext(glsl::FMax, Ty::F32, {ir, m.cf(-10.0f)}), m.cf(10.0f)});
                const Val gelu = (gv * 0.5) * (m.ext(glsl::Tanh, Ty::F32, {ic}) + 1.0);
                m.store(Out[(((tok * K_top) + k) * Ie) + row], gelu * uv);
            });
        });
        m.if_(m.ne(sg_sz, 32), [&] {
            m.store(red_g[lid], g_acc.get());
            m.store(red_u[lid], u_acc.get());
            m.barrier();
            for (uint32_t s = 16; s > 0; s >>= 1) {
                m.if_(lane < static_cast<double>(s), [&] {
                    m.store(red_g[lid], m.load(red_g[lid]) + m.load(red_g[lid + s]));
                    m.store(red_u[lid], m.load(red_u[lid]) + m.load(red_u[lid + s]));
                });
                m.barrier();
            }
            m.if_(m.eq(lane, 0) & valid, [&] {
                const Val gv = m.load(red_g[lid]);
                const Val uv = m.load(red_u[lid]);
                const Val g3 = (gv * gv) * gv;
                const Val ir = (gv + (g3 * 0.044715)) * 0.7978845608028654;
                const Val ic = m.ext(glsl::FMin, Ty::F32, {m.ext(glsl::FMax, Ty::F32, {ir, m.cf(-10.0f)}), m.cf(10.0f)});
                const Val gelu = (gv * 0.5) * (m.ext(glsl::Tanh, Ty::F32, {ic}) + 1.0);
                m.store(Out[(((tok * K_top) + k) * Ie) + row], gelu * uv);
            });
        });
    } else {
        m.store(red_g[lid], g_acc.get());
        m.store(red_u[lid], u_acc.get());
        m.barrier();
        for (uint32_t s = 16; s > 0; s >>= 1) {
            m.if_(lane < static_cast<double>(s), [&] {
                m.store(red_g[lid], m.load(red_g[lid]) + m.load(red_g[lid + s]));
                m.store(red_u[lid], m.load(red_u[lid]) + m.load(red_u[lid + s]));
            });
            m.barrier();
        }
        m.if_(m.eq(lane, 0) & valid, [&] {
            const Val gv = m.load(red_g[lid]);
            const Val uv = m.load(red_u[lid]);
            const Val g3 = (gv * gv) * gv;
            const Val ir = (gv + (g3 * 0.044715)) * 0.7978845608028654;
            const Val ic = m.ext(glsl::FMin, Ty::F32, {m.ext(glsl::FMax, Ty::F32, {ir, m.cf(-10.0f)}), m.cf(10.0f)});
            const Val gelu = (gv * 0.5) * (m.ext(glsl::Tanh, Ty::F32, {ic}) + 1.0);
            m.store(Out[(((tok * K_top) + k) * Ie) + row], gelu * uv);
        });
    }
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_gemv_moe_q4_0_down_acc(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gemv_moe_q4_0_down_acc");
    const Buffer W0 = m.buffer(0, Ty::U32, "W0", true);
    const Buffer W1 = m.buffer(1, Ty::U32, "W1", true);
    const Buffer Act = m.buffer(2, Ty::V4F, "act", true);
    const Buffer TopIds = m.buffer(3, Ty::U32, "topk_ids", true);
    const Buffer TopW = m.buffer(4, Ty::F32, "topk_w", true);
    const Buffer Out = m.buffer(5, Ty::F32, "out");
    const auto pc = m.push_constants({{"D", Ty::U32}, {"Ie", Ty::U32}, {"K_top", Ty::U32}, {"exp_per_bank", Ty::U32}});
    const Shared red = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val row_in_wg = lid >> 5u;
    const Val lane = lid & 31u;
    const Val row = (wg[0] << 2u) + row_in_wg;
    const Val tok = wg[1];
    const Val D = pc[0], Ie = pc[1], K_top = pc[2], epb = pc[3];
    const Val valid = row < D;
    const Val rowc = m.select(valid, row, 0.0);
    const Val nblk = Ie >> 5u;
    const Val sh_lo = m.cvec(Ty::V4U, {0, 8, 16, 24});
    const Val sh_hi = m.cvec(Ty::V4U, {4, 12, 20, 28});
    const Val mask = m.cvec(Ty::V4U, {15, 15, 15, 15});
    const Val eight = m.cvec(Ty::V4F, {8.0, 8.0, 8.0, 8.0});
    const Val sub = lane & 1u;
    const Val blk0 = lane >> 1u;
    const Var acc = m.var(Ty::F32, 0.0);
    m.for_range(0u, K_top, 1u, [&](Val k) {
        const Val e = m.load(TopIds[(tok * K_top) + k]);
        const Val w = m.load(TopW[(tok * K_top) + k]);
        const Val bank = m.udiv(e, epb);
        const Val le = e - (bank * epb);
        const Val rblk = ((le * D) + rowc) * nblk;
        const Val aoff = ((tok * K_top) + k) * (Ie >> 2u);
        const Var k_acc = m.var(Ty::F32, 0.0);
        m.if_(m.eq(bank, 0), [&] {
            m.for_range(blk0, nblk, 16u, [&](Val b) {
                k_acc.set(k_acc.get() + q4_0_half_dot(m, W0, rblk + b, sub, aoff + (b << 3u), Act, sh_lo, sh_hi, mask, eight));
            });
        });
        m.if_(m.eq(bank, 1), [&] {
            m.for_range(blk0, nblk, 16u, [&](Val b) {
                k_acc.set(k_acc.get() + q4_0_half_dot(m, W1, rblk + b, sub, aoff + (b << 3u), Act, sh_lo, sh_hi, mask, eight));
            });
        });
        acc.set(acc.get() + (w * k_acc.get()));
    });
    auto reduce_store = [&] {
        m.store(red[lid], acc.get());
        m.barrier();
        const Val base = row_in_wg << 5u;
        m.if_(lane < 8.0, [&] {
            const Val p = base + lane;
            m.store(red[p], (m.load(red[p]) + m.load(red[p + 8u])) + (m.load(red[p + 16u]) + m.load(red[p + 24u])));
        });
        m.barrier();
        m.if_(m.eq(lane, 0) & valid, [&] {
            Val tot = m.load(red[base]);
            for (uint32_t i = 1; i < 8; ++i) tot = tot + m.load(red[base + i]);
            m.store(Out[(tok * D) + row], tot);
        });
    };
    if (m.use_subgroups()) {
        const Val sg_sz = m.builtin_u32(builtin::SubgroupSize);
        m.if_(m.eq(sg_sz, 32), [&] {
            const Val tot = m.subgroup_reduce(acc.get(), true);
            m.if_(m.eq(lane, 0) & valid, [&] {
                m.store(Out[(tok * D) + row], tot);
            });
        });
        m.if_(m.ne(sg_sz, 32), reduce_store);
    } else {
        reduce_store();
    }
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline Val q2_k_quarter_dot(Module& m, const Buffer& W, Val g, Val sub, Val xbase, const Buffer& X) {
    const Val bw = g * 21u;
    const Val dw = m.load(W[bw + 20u]);
    const Val d = half_to_f32(m, dw);
    const Val dmin = half_to_f32(m, dw >> 16u);
    const Val hn = sub >> 1u;
    const Val hq = sub & 1u;
    const Val sc_off = hn << 1u;
    const Val sc_w0 = m.load(W[bw + sc_off]);
    const Val sc_w1 = m.load(W[(bw + sc_off) + 1u]);
    const Val qbase = (bw + 4u) + (sub << 2u);
    Val qw[4];
    for (uint32_t i = 0; i < 4; ++i) qw[i] = m.load(W[qbase + i]);
    const Val m3 = u4c(m, 3);
    const Val one = f4c(m, 1.0);
    const Val hq8 = hq << 3u;
    Val tot = m.cf(0.0f);
    for (uint32_t j = 0; j < 4; ++j) {
        const Val sc_w = (j < 2) ? sc_w0 : sc_w1;
        const Val bs = m.cu((j & 1u) * 16u) + hq8;
        const Val sc = (sc_w >> bs) & 255u;
        const Val dl = d * m.to_f32(sc & 15u);
        const Val ml = dmin * m.to_f32(sc >> 4u);
        const uint32_t sh = j * 2u;
        const Val shv = m.cvec(Ty::V4U, {double(sh), double(8u + sh), double(16u + sh), double(24u + sh)});
        Val s0{}, sx0{};
        for (uint32_t i = 0; i < 4; ++i) {
            const Val x0 = m.load(X[xbase + (j * 8u + i)]);
            const Val q0 = m.to_f32((m.vec(Ty::V4U, {qw[i], qw[i], qw[i], qw[i]}) >> shv) & m3);
            const Val d0 = m.dot(q0, x0);
            const Val u0 = m.dot(x0, one);
            s0 = (i == 0) ? d0 : (s0 + d0);
            sx0 = (i == 0) ? u0 : (sx0 + u0);
        }
        const Val term = (dl * s0) - (ml * sx0);
        tot = (j == 0) ? term : (tot + term);
    }
    return tot;
}

inline std::pair<Val, Val> q2_k_quarter_dot_gu(Module& m, const Buffer& W, Val g_blk, Val u_blk,
                                               Val sub, Val xbase, const Buffer& X) {
    const Val bw_g = g_blk * 21u;
    const Val bw_u = u_blk * 21u;
    const Val dw_g = m.load(W[bw_g + 20u]);
    const Val dg = half_to_f32(m, dw_g), dming = half_to_f32(m, dw_g >> 16u);
    const Val dw_u = m.load(W[bw_u + 20u]);
    const Val du = half_to_f32(m, dw_u), dminu = half_to_f32(m, dw_u >> 16u);
    const Val hn = sub >> 1u;
    const Val hq = sub & 1u;
    const Val sc_off = hn << 1u;
    const Val scg0 = m.load(W[bw_g + sc_off]), scg1 = m.load(W[(bw_g + sc_off) + 1u]);
    const Val scu0 = m.load(W[bw_u + sc_off]), scu1 = m.load(W[(bw_u + sc_off) + 1u]);
    const Val qbg = (bw_g + 4u) + (sub << 2u);
    const Val qbu = (bw_u + 4u) + (sub << 2u);
    Val qg[4], qu[4];
    for (uint32_t i = 0; i < 4; ++i) {
        qg[i] = m.load(W[qbg + i]);
        qu[i] = m.load(W[qbu + i]);
    }
    const Val m3 = u4c(m, 3);
    const Val one = f4c(m, 1.0);
    const Val hq8 = hq << 3u;
    Val tot_g = m.cf(0.0f), tot_u = m.cf(0.0f);
    for (uint32_t j = 0; j < 4; ++j) {
        const Val bs = m.cu((j & 1u) * 16u) + hq8;
        const Val scg = (((j < 2) ? scg0 : scg1) >> bs) & 255u;
        const Val scu = (((j < 2) ? scu0 : scu1) >> bs) & 255u;
        const Val dlg = dg * m.to_f32(scg & 15u), mlg = dming * m.to_f32(scg >> 4u);
        const Val dlu = du * m.to_f32(scu & 15u), mlu = dminu * m.to_f32(scu >> 4u);
        const uint32_t sh = j * 2u;
        const Val shv = m.cvec(Ty::V4U, {double(sh), double(8u + sh), double(16u + sh), double(24u + sh)});
        Val sg{}, su{}, sx{};
        for (uint32_t i = 0; i < 4; ++i) {
            const Val x0 = m.load(X[xbase + (j * 8u + i)]);
            const Val fg = m.to_f32((m.vec(Ty::V4U, {qg[i], qg[i], qg[i], qg[i]}) >> shv) & m3);
            const Val fu = m.to_f32((m.vec(Ty::V4U, {qu[i], qu[i], qu[i], qu[i]}) >> shv) & m3);
            const Val d0g = m.dot(fg, x0), d0u = m.dot(fu, x0), u0 = m.dot(x0, one);
            sg = (i == 0) ? d0g : (sg + d0g);
            su = (i == 0) ? d0u : (su + d0u);
            sx = (i == 0) ? u0 : (sx + u0);
        }
        const Val tg = (dlg * sg) - (mlg * sx);
        const Val tu = (dlu * su) - (mlu * sx);
        tot_g = (j == 0) ? tg : (tot_g + tg);
        tot_u = (j == 0) ? tu : (tot_u + tu);
    }
    return {tot_g, tot_u};
}

inline std::vector<uint32_t> k_gemv_q2_k_gguf(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gemv_q2_k_gguf");
    const Buffer W = m.buffer(0, Ty::U32, "Wq", true);
    const Buffer X = m.buffer(1, Ty::V4F, "x", true);
    const Buffer Y = m.buffer(2, Ty::F32, "y");
    const auto pc = m.push_constants({{"M", Ty::U32}, {"K", Ty::U32}, {"accumulate", Ty::U32}});
    const Shared red = m.shared(Ty::F32, kLocalSize, "red");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val nwg = m.builtin(builtin::NumWorkgroups);
    const Val row_in_wg = lid >> 5u;
    const Val lane = lid & 31u;
    const Val row = (linear_workgroup(m, wg, nwg) << 2u) + row_in_wg;
    const Val tok = wg[2];
    const Val valid = row < pc[0];
    const Val rowc = m.select(valid, row, 0.0);
    const Val nblk = pc[1] >> 8u;
    const Val rbase = rowc * nblk;
    const Val xoff = tok * (pc[1] >> 2u);
    const Val yoff = tok * pc[0];
    const Val sub = lane & 3u;
    const Val hn = sub >> 1u;
    const Val hq = sub & 1u;
    const Val blk0 = lane >> 2u;
    const Var acc = m.var(Ty::F32, 0.0);
    m.for_range(blk0, nblk, 8u, [&](Val b) {
        const Val xb = ((xoff + (b << 6u)) + (hn << 5u)) + (hq << 2u);
        acc.set(acc.get() + q2_k_quarter_dot(m, W, rbase + b, sub, xb, X));
    });
    auto store_y = [&](Val tot) {
        const Val c = m.ne(pc[2], 0);
        const Val yrow = yoff + row;
        const Val prev = m.select(c, m.load(Y[yrow]), 0.0);
        m.store(Y[yrow], tot + prev);
    };
    auto reduce_store_y = [&] {
        m.store(red[lid], acc.get());
        m.barrier();
        const Val base = row_in_wg << 5u;
        m.if_(lane < 8.0, [&] {
            const Val p = base + lane;
            m.store(red[p], (m.load(red[p]) + m.load(red[p + 8u])) + (m.load(red[p + 16u]) + m.load(red[p + 24u])));
        });
        m.barrier();
        m.if_(m.eq(lane, 0) & valid, [&] {
            Val tot = m.load(red[base]);
            for (uint32_t i = 1; i < 8; ++i) tot = tot + m.load(red[base + i]);
            store_y(tot);
        });
    };
    if (m.use_subgroups()) {
        const Val sg_sz = m.builtin_u32(builtin::SubgroupSize);
        m.if_(m.eq(sg_sz, 32), [&] {
            const Val tot = m.subgroup_reduce(acc.get(), true);
            m.if_(m.eq(lane, 0) & valid, [&] { store_y(tot); });
        });
        m.if_(m.ne(sg_sz, 32), reduce_store_y);
    } else {
        reduce_store_y();
    }
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

inline std::vector<uint32_t> k_gemv_moe_q2_k_gate_up_gelu(uint32_t* nb = nullptr, uint32_t* pb = nullptr) {
    Module m("gemv_moe_q2_k_gate_up_gelu");
    const Buffer W0 = m.buffer(0, Ty::U32, "W0", true);
    const Buffer W1 = m.buffer(1, Ty::U32, "W1", true);
    const Buffer W2 = m.buffer(2, Ty::U32, "W2", true);
    const Buffer W3 = m.buffer(3, Ty::U32, "W3", true);
    const Buffer X = m.buffer(4, Ty::V4F, "x", true);
    const Buffer TopIds = m.buffer(5, Ty::U32, "topk_ids", true);
    const Buffer Out = m.buffer(6, Ty::F32, "out");
    const auto pc = m.push_constants({{"Ie", Ty::U32}, {"K", Ty::U32}, {"K_top", Ty::U32}, {"exp_per_bank", Ty::U32}});
    const Shared red_g = m.shared(Ty::F32, kLocalSize, "red_g");
    const Shared red_u = m.shared(Ty::F32, kLocalSize, "red_u");
    const Val lid = m.builtin(builtin::LocalInvocationId)[0];
    const Val wg = m.builtin(builtin::WorkgroupId);
    const Val row_in_wg = lid >> 5u;
    const Val lane = lid & 31u;
    const Val row = (wg[0] << 2u) + row_in_wg;
    const Val k = wg[1];
    const Val tok = wg[2];
    const Val Ie = pc[0], K = pc[1], K_top = pc[2], epb = pc[3];
    const Val valid = row < Ie;
    const Val rowc = m.select(valid, row, 0.0);
    const Val nblk = K >> 8u;
    const Val e = m.load(TopIds[(tok * K_top) + k]);
    const Val bank = m.udiv(e, epb);
    const Val le = e - (bank * epb);
    const Val g_row_blk = (((le * (Ie * 2u)) + rowc) * nblk);
    const Val u_row_blk = (((le * (Ie * 2u)) + (Ie + rowc)) * nblk);
    const Val xoff = tok * (K >> 2u);
    const Val sub = lane & 3u;
    const Val hn = sub >> 1u;
    const Val hq = sub & 1u;
    const Val blk0 = lane >> 2u;
    const Var g_acc = m.var(Ty::F32, 0.0);
    const Var u_acc = m.var(Ty::F32, 0.0);
    auto accum_bank = [&](const Buffer& W) {
        m.for_range(blk0, nblk, 8u, [&](Val b) {
            const Val xb = ((xoff + (b << 6u)) + (hn << 5u)) + (hq << 2u);
            auto [dg, du] = q2_k_quarter_dot_gu(m, W, g_row_blk + b, u_row_blk + b, sub, xb, X);
            g_acc.set(g_acc.get() + dg);
            u_acc.set(u_acc.get() + du);
        });
    };
    m.if_(m.eq(bank, 0), [&] { accum_bank(W0); });
    m.if_(m.eq(bank, 1), [&] { accum_bank(W1); });
    m.if_(m.eq(bank, 2), [&] { accum_bank(W2); });
    m.if_(m.eq(bank, 3), [&] { accum_bank(W3); });
    auto emit_out = [&](Val gv, Val uv) {
        const Val g3 = (gv * gv) * gv;
        const Val ir = (gv + (g3 * 0.044715)) * 0.7978845608028654;
        const Val ic = m.ext(glsl::FMin, Ty::F32, {m.ext(glsl::FMax, Ty::F32, {ir, m.cf(-10.0f)}), m.cf(10.0f)});
        const Val gelu = (gv * 0.5) * (m.ext(glsl::Tanh, Ty::F32, {ic}) + 1.0);
        m.store(Out[(((tok * K_top) + k) * Ie) + row], gelu * uv);
    };
    auto reduce_emit = [&] {
        m.store(red_g[lid], g_acc.get());
        m.store(red_u[lid], u_acc.get());
        m.barrier();
        const Val base = row_in_wg << 5u;
        m.if_(lane < 8.0, [&] {
            const Val p = base + lane;
            m.store(red_g[p], (m.load(red_g[p]) + m.load(red_g[p + 8u])) + (m.load(red_g[p + 16u]) + m.load(red_g[p + 24u])));
            m.store(red_u[p], (m.load(red_u[p]) + m.load(red_u[p + 8u])) + (m.load(red_u[p + 16u]) + m.load(red_u[p + 24u])));
        });
        m.barrier();
        m.if_(m.eq(lane, 0) & valid, [&] {
            Val gv = m.load(red_g[base]), uv = m.load(red_u[base]);
            for (uint32_t i = 1; i < 8; ++i) {
                gv = gv + m.load(red_g[base + i]);
                uv = uv + m.load(red_u[base + i]);
            }
            emit_out(gv, uv);
        });
    };
    if (m.use_subgroups()) {
        const Val sg_sz = m.builtin_u32(builtin::SubgroupSize);
        m.if_(m.eq(sg_sz, 32), [&] {
            const Val gv = m.subgroup_reduce(g_acc.get(), true);
            const Val uv = m.subgroup_reduce(u_acc.get(), true);
            m.if_(m.eq(lane, 0) & valid, [&] { emit_out(gv, uv); });
        });
        m.if_(m.ne(sg_sz, 32), reduce_emit);
    } else {
        reduce_emit();
    }
    if (nb) *nb = m.num_bindings(), *pb = m.push_bytes();
    return m.finish();
}

// ---------------------------------------------------------------------------
// Kernel table
// ---------------------------------------------------------------------------
enum class Kernel : uint32_t {
    rmsnorm_f32 = 0,
    silu_mul_f32 = 1,
    rope_f32 = 2,
    gemv_f32 = 3,
    gemv_q4_0 = 4,
    softmax_f32 = 5,
    attn_decode_f32 = 6,
    gemv_q4_0_gguf = 7,
    gemv_q4_1_gguf = 8,
    gemv_q8_0_gguf = 9,
    gemv_q4_k_gguf = 10,
    gemv_q6_k_gguf = 11,
    gemv_q5_k_gguf = 12,
    rope_batch_f32 = 13,
    add_bias_f32 = 14,
    kv_write_f32 = 15,
    attn_causal_f32 = 16,
    gemm_f32 = 17,
    gemm_q4_0_gguf = 18,
    gemm_q4_1_gguf = 19,
    gemm_q8_0_gguf = 20,
    gemm_q4_k_gguf = 21,
    gemm_q5_k_gguf = 22,
    gemm_q6_k_gguf = 23,
    kv_write_q8 = 24,
    kv_write_q4 = 25,
    attn_causal_q8 = 26,
    attn_causal_q4 = 27,
    kv_write_f16 = 28,
    attn_causal_f16kv = 29,
    gelu_mul_f32 = 30,
    gemv_f16_gguf = 31,
    gemm_f16_gguf = 32,
    attn_paged_f32 = 33,
    add_scale_f32 = 34,
    softcap_f32 = 35,
    moe_topk_softmax_f32 = 36,
    gemv_moe_q4_0_gate_up_gelu = 37,
    gemv_moe_q4_0_down_acc = 38,
    gemv_q2_k_gguf = 39,
    gemv_moe_q2_k_gate_up_gelu = 40,
    gemm_q2_k_gguf = 41,
    gemv_q4_k_gguf_mt = 42,
    gemv_q6_k_gguf_mt = 43,
    gemv_q4_0_gguf_mt = 44,
    count = 45,
};

struct Shader {
    const char* name;
    std::vector<uint32_t> code;
    uint32_t num_bindings;
    uint32_t push_constant_bytes;
};

inline const char* kernel_name(Kernel k) {
    static constexpr const char* names[] = {"rmsnorm_f32", "silu_mul_f32",    "rope_f32",
                                            "gemv_f32",    "gemv_q4_0",       "softmax_f32",
                                            "attn_decode_f32", "gemv_q4_0_gguf", "gemv_q4_1_gguf",
                                            "gemv_q8_0_gguf",  "gemv_q4_k_gguf",  "gemv_q6_k_gguf",
                                            "gemv_q5_k_gguf",  "rope_batch_f32",  "add_bias_f32",
                                            "kv_write_f32",    "attn_causal_f32", "gemm_f32",
                                            "gemm_q4_0_gguf",  "gemm_q4_1_gguf",  "gemm_q8_0_gguf",
                                            "gemm_q4_k_gguf",  "gemm_q5_k_gguf",  "gemm_q6_k_gguf",
                                            "kv_write_q8",     "kv_write_q4",     "attn_causal_q8",
                                            "attn_causal_q4", "kv_write_f16",
                                            "attn_causal_f16kv", "gelu_mul_f32",
                                            "gemv_f16_gguf", "gemm_f16_gguf",
                                            "attn_paged_f32",
                                            "add_scale_f32", "softcap_f32",
                                            "moe_topk_softmax_f32",
                                            "gemv_moe_q4_0_gate_up_gelu",
                                            "gemv_moe_q4_0_down_acc",
                                            "gemv_q2_k_gguf",
                                            "gemv_moe_q2_k_gate_up_gelu",
                                            "gemm_q2_k_gguf",
                                            "gemv_q4_k_gguf_mt",
                                            "gemv_q6_k_gguf_mt",
                                            "gemv_q4_0_gguf_mt"};
    return names[static_cast<uint32_t>(k)];
}

// Builds every kernel (uncached). When use_subgroups is true, reduction kernels emit SPIR-V 1.3
// GroupNonUniformArithmetic ops (2-barrier workgroup reduce, 1-barrier 512 B SLM quantized GEMV).
inline std::vector<Shader> build_all(bool use_subgroups = false) {
    struct ScopeReset {
        bool prev;
        explicit ScopeReset(bool v) : prev(tls_use_subgroups()) { tls_use_subgroups() = v; }
        ~ScopeReset() { tls_use_subgroups() = prev; }
    } guard(use_subgroups);
    std::vector<Shader> out(static_cast<size_t>(Kernel::count));
    for (uint32_t i = 0; i < static_cast<uint32_t>(Kernel::count); ++i) {
        Shader& s = out[i];
        s.name = kernel_name(static_cast<Kernel>(i));
        uint32_t* nb = &s.num_bindings;
        uint32_t* pb = &s.push_constant_bytes;
        switch (static_cast<Kernel>(i)) {
            case Kernel::rmsnorm_f32: s.code = k_rmsnorm_f32(nb, pb); break;
            case Kernel::silu_mul_f32: s.code = k_silu_mul_f32(nb, pb); break;
            case Kernel::rope_f32: s.code = k_rope_f32(nb, pb); break;
            case Kernel::gemv_f32: s.code = k_gemv_f32(nb, pb); break;
            case Kernel::gemv_q4_0: s.code = k_gemv_q4(Q4Fmt::F32Scale, nb, pb); break;
            case Kernel::softmax_f32: s.code = k_softmax_f32(nb, pb); break;
            case Kernel::attn_decode_f32: s.code = k_attn_decode_f32(nb, pb); break;
            case Kernel::gemv_q4_0_gguf: s.code = k_gemv_q4(Q4Fmt::GgufQ4_0, nb, pb); break;
            case Kernel::gemv_q4_1_gguf: s.code = k_gemv_q4(Q4Fmt::GgufQ4_1, nb, pb); break;
            case Kernel::gemv_q8_0_gguf: s.code = k_gemv_q8_0_gguf(nb, pb); break;
            case Kernel::gemv_q4_k_gguf: s.code = k_gemv_q4_k_gguf(nb, pb); break;
            case Kernel::gemv_q6_k_gguf: s.code = k_gemv_q6_k_gguf(nb, pb); break;
            case Kernel::gemv_q5_k_gguf: s.code = k_gemv_q5_k_gguf(nb, pb); break;
            case Kernel::rope_batch_f32: s.code = k_rope_batch_f32(nb, pb); break;
            case Kernel::add_bias_f32: s.code = k_add_bias_f32(nb, pb); break;
            case Kernel::kv_write_f32: s.code = k_kv_write_f32(nb, pb); break;
            case Kernel::attn_causal_f32: s.code = k_attn_causal_f32(nb, pb); break;
            case Kernel::gemm_f32: s.code = k_gemm_f32(nb, pb); break;
            case Kernel::gemm_q4_0_gguf: s.code = k_gemm_q4_gguf(Q4Fmt::GgufQ4_0, nb, pb); break;
            case Kernel::gemm_q4_1_gguf: s.code = k_gemm_q4_gguf(Q4Fmt::GgufQ4_1, nb, pb); break;
            case Kernel::gemm_q8_0_gguf: s.code = k_gemm_q8_0_gguf(nb, pb); break;
            case Kernel::gemm_q4_k_gguf: s.code = k_gemm_q4_k_gguf(nb, pb); break;
            case Kernel::gemm_q5_k_gguf: s.code = k_gemm_q5_k_gguf(nb, pb); break;
            case Kernel::gemm_q6_k_gguf: s.code = k_gemm_q6_k_gguf(nb, pb); break;
            case Kernel::kv_write_q8: s.code = k_kv_write_q8(nb, pb); break;
            case Kernel::kv_write_q4: s.code = k_kv_write_q4(nb, pb); break;
            case Kernel::attn_causal_q8: s.code = k_attn_causal_q8(nb, pb); break;
            case Kernel::attn_causal_q4: s.code = k_attn_causal_q4(nb, pb); break;
            case Kernel::kv_write_f16: s.code = k_kv_write_f16(nb, pb); break;
            case Kernel::attn_causal_f16kv: s.code = k_attn_causal_f16kv(nb, pb); break;
            case Kernel::gelu_mul_f32: s.code = k_gelu_mul_f32(nb, pb); break;
            case Kernel::gemv_f16_gguf: s.code = k_gemv_f16_gguf(nb, pb); break;
            case Kernel::gemm_f16_gguf: s.code = k_gemm_f16_gguf(nb, pb); break;
            case Kernel::attn_paged_f32: s.code = k_attn_paged_f32(nb, pb); break;
            case Kernel::add_scale_f32: s.code = k_add_scale_f32(nb, pb); break;
            case Kernel::softcap_f32: s.code = k_softcap_f32(nb, pb); break;
            case Kernel::moe_topk_softmax_f32: s.code = k_moe_topk_softmax_f32(nb, pb); break;
            case Kernel::gemv_moe_q4_0_gate_up_gelu: s.code = k_gemv_moe_q4_0_gate_up_gelu(nb, pb); break;
            case Kernel::gemv_moe_q4_0_down_acc: s.code = k_gemv_moe_q4_0_down_acc(nb, pb); break;
            case Kernel::gemv_q2_k_gguf: s.code = k_gemv_q2_k_gguf(nb, pb); break;
            case Kernel::gemv_moe_q2_k_gate_up_gelu: s.code = k_gemv_moe_q2_k_gate_up_gelu(nb, pb); break;
            case Kernel::gemm_q2_k_gguf: s.code = k_gemm_q2_k_gguf(nb, pb); break;
            case Kernel::gemv_q4_k_gguf_mt: s.code = k_gemv_q4_k_gguf_mt(nb, pb); break;
            case Kernel::gemv_q6_k_gguf_mt: s.code = k_gemv_q6_k_gguf_mt(nb, pb); break;
            case Kernel::gemv_q4_0_gguf_mt: s.code = k_gemv_q4_0_gguf_mt(nb, pb); break;
            case Kernel::count: break;
        }
    }
    return out;
}

// Process-wide tables, built once on first use (thread-safe static initialisation).
inline const std::vector<Shader>& shaders(bool use_subgroups = false) {
    if (use_subgroups) {
        static const std::vector<Shader> sg_table = build_all(true);
        return sg_table;
    }
    static const std::vector<Shader> table = build_all(false);
    return table;
}

// ---------------------------------------------------------------------------
// Structural validator (the subset of spirv-val that matters for these modules). Used by the tests;
// never on the startup path. Returns an empty string when the module is well formed.
// ---------------------------------------------------------------------------
inline std::string validate(const std::vector<uint32_t>& w, uint32_t want_local_x = kLocalSize) {
    if (w.size() < 5) return "module shorter than header";
    if (w[0] != kMagic) return "bad magic";
    if (w[1] != kVersion1_0 && w[1] != kVersion1_3) return "version != SPIR-V 1.0/1.3";
    if (w[4] != 0) return "schema != 0";
    const uint32_t bound = w[3];
    std::vector<uint8_t> defined(bound, 0);
    auto define = [&](uint32_t id) -> bool {
        if (id == 0 || id >= bound || defined[id]) return false;
        defined[id] = 1;
        return true;
    };
    // logical layout sections: 0 Capability, 1 ExtInstImport, 2 MemoryModel, 3 EntryPoint,
    // 4 ExecutionMode, 5 debug, 6 annotations, 7 types/constants/globals, 8 function
    auto section_of = [](uint32_t opc) -> int {
        switch (opc) {
            case op::Capability: return 0;
            case op::ExtInstImport: return 1;
            case op::MemoryModel: return 2;
            case op::EntryPoint: return 3;
            case op::ExecutionMode: return 4;
            case op::Name: case op::MemberName: return 5;
            case op::Decorate: case op::MemberDecorate: return 6;
            case op::Function: return 8;
            default: return 7;
        }
    };
    int section = 0;
    bool in_fn = false, fn_seen = false, block_open = false, shader_cap = false, local_ok = false, entry = false;
    uint32_t max_id = 0;
    size_t i = 5;
    while (i < w.size()) {
        const uint32_t wc = w[i] >> 16, opc = w[i] & 0xFFFF;
        if (wc == 0 || i + wc > w.size()) return "bad instruction word count";
        const uint32_t* o = &w[i + 1];
        const uint32_t n = wc - 1;
        if (!in_fn) {
            if (fn_seen) return "instruction after OpFunctionEnd";
            const int s = section_of(opc);
            if (s < section) return "logical layout order violated";
            section = s;
        }
        switch (opc) {
            case op::Capability: shader_cap |= n == 1 && o[0] == 1; break;
            case op::EntryPoint: entry = n >= 3 && o[0] == kExecModelGLCompute; break;
            case op::ExecutionMode: local_ok = n == 5 && o[1] == kExecModeLocalSize && o[2] == want_local_x && o[3] == 1 && o[4] == 1; break;
            case op::Function: in_fn = true; if (!define(o[1])) return "bad function id"; max_id = std::max(max_id, o[1]); break;
            case op::FunctionEnd: if (block_open) return "unterminated block"; in_fn = false; fn_seen = true; break;
            case op::Label:
                if (!in_fn || block_open) return "OpLabel outside function or inside open block";
                block_open = true;
                if (!define(o[0])) return "label id redefined/out of bound";
                max_id = std::max(max_id, o[0]);
                break;
            case op::Branch: case op::BranchConditional: case op::Return:
                if (!block_open) return "terminator outside block";
                block_open = false;
                break;
            default: break;
        }
        if (in_fn && opc != op::Function && opc != op::Label && !block_open &&
            opc != op::Branch && opc != op::BranchConditional && opc != op::Return)
            return "instruction outside any block";
        // result ids
        uint32_t rid = 0;
        switch (opc) {
            case op::ExtInstImport: case op::TypeVoid: case op::TypeBool: case op::TypeInt: case op::TypeFloat:
            case op::TypeVector: case op::TypeArray: case op::TypeRuntimeArray: case op::TypeStruct:
            case op::TypePointer: case op::TypeFunction:
                rid = o[0];
                break;
            case op::Name: case op::MemberName: case op::MemoryModel: case op::EntryPoint: case op::ExecutionMode:
            case op::Capability: case op::Decorate: case op::MemberDecorate: case op::Store: case op::ControlBarrier:
            case op::LoopMerge: case op::SelectionMerge: case op::Label: case op::Branch: case op::BranchConditional:
            case op::Return: case op::FunctionEnd: case op::Function:
                break;
            default:
                if (n < 2) return "result-typed instruction too short";
                if (o[0] >= bound || !defined[o[0]]) return "result type used before definition";
                rid = o[1];
        }
        if (rid) {
            if (!define(rid)) return "result id redefined or out of bound";
            max_id = std::max(max_id, rid);
        }
        i += wc;
    }
    if (in_fn || !fn_seen) return "missing or unterminated function";
    if (!shader_cap) return "missing Capability Shader";
    if (!entry) return "missing GLCompute entry point";
    if (!local_ok) return "bad LocalSize";
    if (max_id + 1 != bound) return "bound is not tight";
    return {};
}

}  // namespace warpgrid::vulkan::spirv
