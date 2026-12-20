# AOT ID: ['3_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._inductor.runtime.runtime_utils import assert_tensor_metadata

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


cpp_fused_scatter_zeros_like_0 = async_compile.cpp_pybinding(['float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* out_ptr0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(4L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0L) && x0 < static_cast<int64_t>(4L)))
                {
                    auto tmp0 = static_cast<float>(0.0);
                    auto tmp1 = at::vec::Vectorized<float>(tmp0);
                    tmp1.store(out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(4L));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_gelu_1 = async_compile.cpp_pybinding(['float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(256L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(256L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = static_cast<float>(0.5);
                    auto tmp2 = at::vec::Vectorized<float>(tmp1);
                    auto tmp3 = tmp0 * tmp2;
                    auto tmp4 = static_cast<float>(0.7071067811865476);
                    auto tmp5 = at::vec::Vectorized<float>(tmp4);
                    auto tmp6 = tmp0 * tmp5;
                    auto tmp7 = tmp6.erf();
                    auto tmp8 = static_cast<float>(1.0);
                    auto tmp9 = at::vec::Vectorized<float>(tmp8);
                    auto tmp10 = tmp7 + tmp9;
                    auto tmp11 = tmp3 * tmp10;
                    tmp11.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_gelu_native_layer_norm_2 = async_compile.cpp_pybinding(['const float*', 'const float*', 'const float*', 'float*', 'float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       float* out_ptr0,
                       float* out_ptr1,
                       float* out_ptr2)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        {
            Welford<float> tmp_acc0 = Welford<float>();
            Welford<at::vec::Vectorized<float>> tmp_acc0_vec = Welford<at::vec::Vectorized<float>>();
            Welford<at::vec::Vectorized<float>> masked_tmp_acc0_vec = Welford<at::vec::Vectorized<float>>();
            static WelfordHelper<float, 4096> scalar_welford_helper0(static_cast<int64_t>(128L));
            static WelfordHelper<at::vec::Vectorized<float>, 4096> welford_helper0(static_cast<int64_t>(16L));
            static WelfordHelper<at::vec::Vectorized<float>, 4096> masked_welford_helper0(static_cast<int64_t>(0L));
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
            {
                {
                    if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                    {
                        auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                        auto tmp1 = static_cast<float>(0.5);
                        auto tmp2 = at::vec::Vectorized<float>(tmp1);
                        auto tmp3 = tmp0 * tmp2;
                        auto tmp4 = static_cast<float>(0.7071067811865476);
                        auto tmp5 = at::vec::Vectorized<float>(tmp4);
                        auto tmp6 = tmp0 * tmp5;
                        auto tmp7 = tmp6.erf();
                        auto tmp8 = static_cast<float>(1.0);
                        auto tmp9 = at::vec::Vectorized<float>(tmp8);
                        auto tmp10 = tmp7 + tmp9;
                        auto tmp11 = tmp3 * tmp10;
                        tmp_acc0_vec = welford_combine(tmp_acc0_vec, tmp11, &welford_helper0);
                    }
                }
            }
            tmp_acc0 = welford_combine(tmp_acc0, &scalar_welford_helper0);
            tmp_acc0_vec = welford_combine(tmp_acc0_vec, &welford_helper0);
            masked_tmp_acc0_vec = welford_combine(masked_tmp_acc0_vec, &masked_welford_helper0);
            tmp_acc0 = welford_combine(tmp_acc0, welford_vec_reduce_all(masked_tmp_acc0_vec));
            tmp_acc0 = welford_combine(tmp_acc0, welford_vec_reduce_all(tmp_acc0_vec));
            out_ptr0[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0.mean);
            out_ptr1[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0.m2);
        }
    }
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp12 = out_ptr0[static_cast<int64_t>(0L)];
                    auto tmp15 = out_ptr1[static_cast<int64_t>(0L)];
                    auto tmp23 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp25 = at::vec::Vectorized<float>::loadu(in_ptr2 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = static_cast<float>(0.5);
                    auto tmp2 = at::vec::Vectorized<float>(tmp1);
                    auto tmp3 = tmp0 * tmp2;
                    auto tmp4 = static_cast<float>(0.7071067811865476);
                    auto tmp5 = at::vec::Vectorized<float>(tmp4);
                    auto tmp6 = tmp0 * tmp5;
                    auto tmp7 = tmp6.erf();
                    auto tmp8 = static_cast<float>(1.0);
                    auto tmp9 = at::vec::Vectorized<float>(tmp8);
                    auto tmp10 = tmp7 + tmp9;
                    auto tmp11 = tmp3 * tmp10;
                    auto tmp13 = at::vec::Vectorized<float>(tmp12);
                    auto tmp14 = tmp11 - tmp13;
                    auto tmp16 = static_cast<float>(128.0);
                    auto tmp17 = tmp15 / tmp16;
                    auto tmp18 = static_cast<float>(1e-05);
                    auto tmp19 = float(tmp17 + tmp18);
                    auto tmp20 = 1 / std::sqrt(tmp19);
                    auto tmp21 = at::vec::Vectorized<float>(tmp20);
                    auto tmp22 = tmp14 * tmp21;
                    auto tmp24 = tmp22 * tmp23;
                    auto tmp26 = tmp24 + tmp25;
                    tmp26.store(out_ptr2 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__native_batch_norm_legit_no_training_amax_mean_relu_3 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*', 'float*', 'float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3,
                       float* out_ptr0,
                       float* out_ptr1,
                       float* out_ptr2)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(1L))
            {
                {
                    float tmp_acc0 = 0;
                    at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                    float tmp_acc1 = -std::numeric_limits<float>::infinity();
                    at::vec::Vectorized<float> tmp_acc1_vec = at::vec::Vectorized<float>(-std::numeric_limits<float>::infinity());
                    for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                    {
                        {
                            if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                            {
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp1 = in_ptr0[static_cast<int64_t>(x0)];
                                auto tmp4 = in_ptr1[static_cast<int64_t>(x0)];
                                auto tmp10 = in_ptr2[static_cast<int64_t>(x0)];
                                auto tmp13 = in_ptr3[static_cast<int64_t>(x0)];
                                auto tmp2 = at::vec::Vectorized<float>(tmp1);
                                auto tmp3 = tmp0 - tmp2;
                                auto tmp5 = static_cast<float>(1e-05);
                                auto tmp6 = float(tmp4 + tmp5);
                                auto tmp7 = 1 / std::sqrt(tmp6);
                                auto tmp8 = at::vec::Vectorized<float>(tmp7);
                                auto tmp9 = tmp3 * tmp8;
                                auto tmp11 = at::vec::Vectorized<float>(tmp10);
                                auto tmp12 = tmp9 * tmp11;
                                auto tmp14 = at::vec::Vectorized<float>(tmp13);
                                auto tmp15 = tmp12 + tmp14;
                                auto tmp16 = at::vec::clamp_min(tmp15, decltype(tmp15)(0));
                                tmp16.store(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0));
                                tmp_acc0_vec = tmp_acc0_vec + tmp16;
                                tmp_acc1_vec = at::vec::maximum(tmp_acc1_vec, tmp16);
                            }
                        }
                    }
                    tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
                    out_ptr0[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc0);
                    tmp_acc1 = max_propagate_nan(tmp_acc1, at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return at::vec::maximum(x, y); }, tmp_acc1_vec));
                    out_ptr1[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc1);
                }
            }
        }
        #pragma omp single
        {
            {
                for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(64L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                            auto tmp1 = static_cast<float>(400.0);
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 / tmp2;
                            tmp3.store(out_ptr2 + static_cast<int64_t>(x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_gelu_4 = async_compile.cpp_pybinding(['float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(64L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = static_cast<float>(0.5);
                    auto tmp2 = at::vec::Vectorized<float>(tmp1);
                    auto tmp3 = tmp0 * tmp2;
                    auto tmp4 = static_cast<float>(0.7071067811865476);
                    auto tmp5 = at::vec::Vectorized<float>(tmp4);
                    auto tmp6 = tmp0 * tmp5;
                    auto tmp7 = tmp6.erf();
                    auto tmp8 = static_cast<float>(1.0);
                    auto tmp9 = at::vec::Vectorized<float>(tmp8);
                    auto tmp10 = tmp7 + tmp9;
                    auto tmp11 = tmp3 * tmp10;
                    tmp11.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__softmax_5 = async_compile.cpp_pybinding(['float*', 'float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       float* out_ptr0,
                       float* out_ptr1)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    auto in_ptr0 = in_out_ptr0;
    {
        {
            float tmp_acc0 = -std::numeric_limits<float>::infinity();
            at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(-std::numeric_limits<float>::infinity());
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(4L); x0+=static_cast<int64_t>(8L))
            {
                {
                    if(C10_LIKELY(x0 >= static_cast<int64_t>(0L) && x0 < static_cast<int64_t>(4L)))
                    {
                        auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(4L));
                        tmp_acc0_vec = max_masked_reduce(tmp_acc0_vec, tmp0, static_cast<int64_t>(4L));
                    }
                }
            }
            tmp_acc0 = max_propagate_nan(tmp_acc0, at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return at::vec::maximum(x, y); }, tmp_acc0_vec));
            out_ptr0[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0);
        }
    }
    {
        {
            float tmp_acc0 = 0;
            at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(4L); x0+=static_cast<int64_t>(8L))
            {
                {
                    if(C10_LIKELY(x0 >= static_cast<int64_t>(0L) && x0 < static_cast<int64_t>(4L)))
                    {
                        auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(4L));
                        auto tmp1 = out_ptr0[static_cast<int64_t>(0L)];
                        auto tmp2 = at::vec::Vectorized<float>(tmp1);
                        auto tmp3 = tmp0 - tmp2;
                        auto tmp4 = tmp3.exp();
                        tmp4.store(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(4L));
                        tmp_acc0_vec = sum_masked_reduce(tmp_acc0_vec, tmp4, static_cast<int64_t>(4L));
                    }
                }
            }
            tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
            out_ptr1[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0);
        }
    }
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(4L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0L) && x0 < static_cast<int64_t>(4L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(4L));
                    auto tmp1 = out_ptr1[static_cast<int64_t>(0L)];
                    auto tmp2 = at::vec::Vectorized<float>(tmp1);
                    auto tmp3 = tmp0 / tmp2;
                    tmp3.store(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(4L));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_clamp_min_div_scatter_sum_zeros_like_6 = async_compile.cpp_pybinding(['float*', 'const int64_t*', 'float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const int64_t* in_ptr1,
                       float* out_ptr0,
                       float* out_ptr1)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    auto in_ptr0 = in_out_ptr0;
    {
        {
            float tmp_acc0 = 0;
            at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(2L); x0+=static_cast<int64_t>(8L))
            {
                {
                    if(C10_LIKELY(x0 >= static_cast<int64_t>(0L) && x0 < static_cast<int64_t>(2L)))
                    {
                        auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(2L));
                        tmp_acc0_vec = sum_masked_reduce(tmp_acc0_vec, tmp0, static_cast<int64_t>(2L));
                    }
                }
            }
            tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
            out_ptr0[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0);
        }
    }
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(2L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0L) && x0 < static_cast<int64_t>(2L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(2L));
                    auto tmp1 = out_ptr0[static_cast<int64_t>(0L)];
                    auto tmp6 = at::vec::VectorizedN<int64_t,2>::loadu(in_ptr1 + static_cast<int64_t>(x0), static_cast<int64_t>(2L));
                    auto tmp2 = static_cast<float>(1e-09);
                    auto tmp3 = max_propagate_nan(tmp1, tmp2);
                    auto tmp4 = at::vec::Vectorized<float>(tmp3);
                    auto tmp5 = tmp0 / tmp4;
                    auto tmp7 =
                    [&]
                    {
                        __at_align__ std::array<int64_t, 8> tmpbuf;
                        tmp6.store(tmpbuf.data(), static_cast<int64_t>(2L));
                        return tmpbuf;
                    }
                    ()
                    ;
                    auto tmp8 =
                    [&]
                    {
                        __at_align__ std::array<int64_t, 8> tmpbuf;
                        #pragma GCC unroll 8
                        for (long x0_inner = 0; x0_inner < static_cast<int64_t>(2L); x0_inner++)
                        {
                            tmpbuf[x0_inner] = static_cast<int64_t>(tmp7[x0_inner]);
                        }
                        return at::vec::VectorizedN<int64_t,2>::loadu(tmpbuf.data(), static_cast<int64_t>(2L));
                    }
                    ()
                    ;
                    TORCH_CHECK((at::vec::VecMask<int64_t,2>::set(at::vec::VecMask<int64_t,2>::from(1), (at::vec::VecMask<int64_t,2>((at::vec::VectorizedN<int64_t,2>(0) <= tmp8) & (tmp8 < at::vec::VectorizedN<int64_t,2>(4L)))), static_cast<int64_t>(2L))).all_masked(), "index out of bounds: 0 <= tmp8 < 4L");
                    tmp5.store(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(2L));
                    [&]
                    {
                        __at_align__ std::array<float, 8> tmpbuf;
                        tmp5.store(tmpbuf.data(), static_cast<int64_t>(2L));
                        #pragma GCC unroll 8
                        for (long x0_inner = 0; x0_inner < static_cast<int64_t>(2L); x0_inner++)
                        {
                            out_ptr1[static_cast<int64_t>(tmp7[x0_inner])] = tmpbuf[x0_inner];
                        }
                    }
                    ()
                    ;
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__native_batch_norm_legit_no_training_relu_7 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(1L))
            {
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                            auto tmp1 = in_ptr0[static_cast<int64_t>(x0)];
                            auto tmp4 = in_ptr1[static_cast<int64_t>(x0)];
                            auto tmp10 = in_ptr2[static_cast<int64_t>(x0)];
                            auto tmp13 = in_ptr3[static_cast<int64_t>(x0)];
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 - tmp2;
                            auto tmp5 = static_cast<float>(1e-05);
                            auto tmp6 = float(tmp4 + tmp5);
                            auto tmp7 = 1 / std::sqrt(tmp6);
                            auto tmp8 = at::vec::Vectorized<float>(tmp7);
                            auto tmp9 = tmp3 * tmp8;
                            auto tmp11 = at::vec::Vectorized<float>(tmp10);
                            auto tmp12 = tmp9 * tmp11;
                            auto tmp14 = at::vec::Vectorized<float>(tmp13);
                            auto tmp15 = tmp12 + tmp14;
                            auto tmp16 = at::vec::clamp_min(tmp15, decltype(tmp15)(0));
                            tmp16.store(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__native_batch_norm_legit_no_training_mean_8 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       float* in_out_ptr1,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    auto out_ptr0 = in_out_ptr1;
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(1L))
            {
                {
                    float tmp_acc0 = 0;
                    at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                    for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                    {
                        {
                            if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                            {
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp1 = in_ptr0[static_cast<int64_t>(x0)];
                                auto tmp4 = in_ptr1[static_cast<int64_t>(x0)];
                                auto tmp10 = in_ptr2[static_cast<int64_t>(x0)];
                                auto tmp13 = in_ptr3[static_cast<int64_t>(x0)];
                                auto tmp2 = at::vec::Vectorized<float>(tmp1);
                                auto tmp3 = tmp0 - tmp2;
                                auto tmp5 = static_cast<float>(1e-05);
                                auto tmp6 = float(tmp4 + tmp5);
                                auto tmp7 = 1 / std::sqrt(tmp6);
                                auto tmp8 = at::vec::Vectorized<float>(tmp7);
                                auto tmp9 = tmp3 * tmp8;
                                auto tmp11 = at::vec::Vectorized<float>(tmp10);
                                auto tmp12 = tmp9 * tmp11;
                                auto tmp14 = at::vec::Vectorized<float>(tmp13);
                                auto tmp15 = tmp12 + tmp14;
                                tmp15.store(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0));
                                tmp_acc0_vec = tmp_acc0_vec + tmp15;
                            }
                        }
                    }
                    tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
                    in_out_ptr1[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc0);
                }
            }
        }
        #pragma omp single
        {
            {
                for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(64L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                            auto tmp1 = static_cast<float>(400.0);
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 / tmp2;
                            tmp3.store(in_out_ptr1 + static_cast<int64_t>(x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_relu_9 = async_compile.cpp_pybinding(['float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(8L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(8L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = at::vec::clamp_min(tmp0, decltype(tmp0)(0));
                    tmp1.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__native_batch_norm_legit_no_training_add_mean_mul_relu_sigmoid_unsqueeze_10 = async_compile.cpp_pybinding(['float*', 'float*', 'float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       float* in_out_ptr1,
                       float* in_out_ptr2,
                       float* in_out_ptr3,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3,
                       const float* in_ptr4)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    auto out_ptr0 = in_out_ptr3;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(64L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = decltype(tmp0)(1)/(decltype(tmp0)(1) + tmp0.neg().exp());
                    tmp1.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(1L))
            {
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr1 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                            auto tmp1 = in_out_ptr0[static_cast<int64_t>(x0)];
                            auto tmp4 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 * tmp2;
                            auto tmp5 = tmp3 + tmp4;
                            auto tmp6 = at::vec::clamp_min(tmp5, decltype(tmp5)(0));
                            tmp6.store(in_out_ptr1 + static_cast<int64_t>(x1 + 400L*x0));
                        }
                    }
                }
            }
        }
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(1L))
            {
                {
                    float tmp_acc0 = 0;
                    at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                    for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                    {
                        {
                            if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                            {
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr2 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp1 = in_ptr1[static_cast<int64_t>(x0)];
                                auto tmp4 = in_ptr2[static_cast<int64_t>(x0)];
                                auto tmp10 = in_ptr3[static_cast<int64_t>(x0)];
                                auto tmp13 = in_ptr4[static_cast<int64_t>(x0)];
                                auto tmp2 = at::vec::Vectorized<float>(tmp1);
                                auto tmp3 = tmp0 - tmp2;
                                auto tmp5 = static_cast<float>(1e-05);
                                auto tmp6 = float(tmp4 + tmp5);
                                auto tmp7 = 1 / std::sqrt(tmp6);
                                auto tmp8 = at::vec::Vectorized<float>(tmp7);
                                auto tmp9 = tmp3 * tmp8;
                                auto tmp11 = at::vec::Vectorized<float>(tmp10);
                                auto tmp12 = tmp9 * tmp11;
                                auto tmp14 = at::vec::Vectorized<float>(tmp13);
                                auto tmp15 = tmp12 + tmp14;
                                tmp15.store(in_out_ptr2 + static_cast<int64_t>(x1 + 400L*x0));
                                tmp_acc0_vec = tmp_acc0_vec + tmp15;
                            }
                        }
                    }
                    tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
                    in_out_ptr3[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc0);
                }
            }
        }
        #pragma omp single
        {
            {
                for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(64L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                            auto tmp1 = static_cast<float>(400.0);
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 / tmp2;
                            tmp3.store(in_out_ptr3 + static_cast<int64_t>(x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_add_mul_relu_sigmoid_unsqueeze_11 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       float* in_out_ptr1,
                       const float* in_ptr0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(64L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = decltype(tmp0)(1)/(decltype(tmp0)(1) + tmp0.neg().exp());
                    tmp1.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(1L))
            {
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr1 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                            auto tmp1 = in_out_ptr0[static_cast<int64_t>(x0)];
                            auto tmp4 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 * tmp2;
                            auto tmp5 = tmp3 + tmp4;
                            auto tmp6 = at::vec::clamp_min(tmp5, decltype(tmp5)(0));
                            tmp6.store(in_out_ptr1 + static_cast<int64_t>(x1 + 400L*x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_12 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const float* in_ptr0,
                       const float* in_ptr1)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(64L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = decltype(tmp0)(1)/(decltype(tmp0)(1) + tmp0.neg().exp());
                    tmp1.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(1L))
            {
                {
                    float tmp_acc0 = 0;
                    at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                    for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                    {
                        {
                            if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                            {
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp1 = in_out_ptr0[static_cast<int64_t>(x0)];
                                auto tmp4 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp2 = at::vec::Vectorized<float>(tmp1);
                                auto tmp3 = tmp0 * tmp2;
                                auto tmp5 = tmp3 + tmp4;
                                auto tmp6 = at::vec::clamp_min(tmp5, decltype(tmp5)(0));
                                tmp_acc0_vec = tmp_acc0_vec + tmp6;
                            }
                        }
                    }
                    tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
                    in_out_ptr0[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc0);
                }
            }
        }
        #pragma omp single
        {
            {
                for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(64L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                            auto tmp1 = static_cast<float>(400.0);
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 / tmp2;
                            tmp3.store(in_out_ptr0 + static_cast<int64_t>(x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__native_batch_norm_legit_no_training_gelu_mean_native_layer_norm_13 = async_compile.cpp_pybinding(['float*', 'float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'float*', 'float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       float* in_out_ptr1,
                       float* in_out_ptr2,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3,
                       const float* in_ptr4,
                       const float* in_ptr5,
                       const float* in_ptr6,
                       float* out_ptr0,
                       float* out_ptr1,
                       float* out_ptr2)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    auto in_ptr0 = in_out_ptr0;
    auto out_ptr3 = in_out_ptr2;
    {
        {
            Welford<float> tmp_acc0 = Welford<float>();
            Welford<at::vec::Vectorized<float>> tmp_acc0_vec = Welford<at::vec::Vectorized<float>>();
            Welford<at::vec::Vectorized<float>> masked_tmp_acc0_vec = Welford<at::vec::Vectorized<float>>();
            static WelfordHelper<float, 4096> scalar_welford_helper0(static_cast<int64_t>(128L));
            static WelfordHelper<at::vec::Vectorized<float>, 4096> welford_helper0(static_cast<int64_t>(16L));
            static WelfordHelper<at::vec::Vectorized<float>, 4096> masked_welford_helper0(static_cast<int64_t>(0L));
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
            {
                {
                    if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                    {
                        auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                        tmp_acc0_vec = welford_combine(tmp_acc0_vec, tmp0, &welford_helper0);
                    }
                }
            }
            tmp_acc0 = welford_combine(tmp_acc0, &scalar_welford_helper0);
            tmp_acc0_vec = welford_combine(tmp_acc0_vec, &welford_helper0);
            masked_tmp_acc0_vec = welford_combine(masked_tmp_acc0_vec, &masked_welford_helper0);
            tmp_acc0 = welford_combine(tmp_acc0, welford_vec_reduce_all(masked_tmp_acc0_vec));
            tmp_acc0 = welford_combine(tmp_acc0, welford_vec_reduce_all(tmp_acc0_vec));
            out_ptr0[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0.mean);
            out_ptr1[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0.m2);
        }
    }
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = out_ptr0[static_cast<int64_t>(0L)];
                    auto tmp4 = out_ptr1[static_cast<int64_t>(0L)];
                    auto tmp12 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp14 = at::vec::Vectorized<float>::loadu(in_ptr2 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp2 = at::vec::Vectorized<float>(tmp1);
                    auto tmp3 = tmp0 - tmp2;
                    auto tmp5 = static_cast<float>(128.0);
                    auto tmp6 = tmp4 / tmp5;
                    auto tmp7 = static_cast<float>(1e-05);
                    auto tmp8 = float(tmp6 + tmp7);
                    auto tmp9 = 1 / std::sqrt(tmp8);
                    auto tmp10 = at::vec::Vectorized<float>(tmp9);
                    auto tmp11 = tmp3 * tmp10;
                    auto tmp13 = tmp11 * tmp12;
                    auto tmp15 = tmp13 + tmp14;
                    auto tmp16 = static_cast<float>(0.5);
                    auto tmp17 = at::vec::Vectorized<float>(tmp16);
                    auto tmp18 = tmp15 * tmp17;
                    auto tmp19 = static_cast<float>(0.7071067811865476);
                    auto tmp20 = at::vec::Vectorized<float>(tmp19);
                    auto tmp21 = tmp15 * tmp20;
                    auto tmp22 = tmp21.erf();
                    auto tmp23 = static_cast<float>(1.0);
                    auto tmp24 = at::vec::Vectorized<float>(tmp23);
                    auto tmp25 = tmp22 + tmp24;
                    auto tmp26 = tmp18 * tmp25;
                    tmp26.store(out_ptr2 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(1L))
            {
                {
                    float tmp_acc0 = 0;
                    at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                    for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                    {
                        {
                            if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                            {
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr1 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp1 = in_ptr3[static_cast<int64_t>(x0)];
                                auto tmp4 = in_ptr4[static_cast<int64_t>(x0)];
                                auto tmp10 = in_ptr5[static_cast<int64_t>(x0)];
                                auto tmp13 = in_ptr6[static_cast<int64_t>(x0)];
                                auto tmp2 = at::vec::Vectorized<float>(tmp1);
                                auto tmp3 = tmp0 - tmp2;
                                auto tmp5 = static_cast<float>(1e-05);
                                auto tmp6 = float(tmp4 + tmp5);
                                auto tmp7 = 1 / std::sqrt(tmp6);
                                auto tmp8 = at::vec::Vectorized<float>(tmp7);
                                auto tmp9 = tmp3 * tmp8;
                                auto tmp11 = at::vec::Vectorized<float>(tmp10);
                                auto tmp12 = tmp9 * tmp11;
                                auto tmp14 = at::vec::Vectorized<float>(tmp13);
                                auto tmp15 = tmp12 + tmp14;
                                tmp15.store(in_out_ptr1 + static_cast<int64_t>(x1 + 400L*x0));
                                tmp_acc0_vec = tmp_acc0_vec + tmp15;
                            }
                        }
                    }
                    tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
                    in_out_ptr2[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc0);
                }
            }
        }
        #pragma omp single
        {
            {
                for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(64L); x0+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(64L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(out_ptr3 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                            auto tmp1 = static_cast<float>(400.0);
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 / tmp2;
                            tmp3.store(in_out_ptr2 + static_cast<int64_t>(x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_gelu_native_layer_norm_14 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'float*', 'float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       float* out_ptr0,
                       float* out_ptr1,
                       float* out_ptr2)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    auto in_ptr0 = in_out_ptr0;
    {
        {
            Welford<float> tmp_acc0 = Welford<float>();
            Welford<at::vec::Vectorized<float>> tmp_acc0_vec = Welford<at::vec::Vectorized<float>>();
            Welford<at::vec::Vectorized<float>> masked_tmp_acc0_vec = Welford<at::vec::Vectorized<float>>();
            static WelfordHelper<float, 4096> scalar_welford_helper0(static_cast<int64_t>(128L));
            static WelfordHelper<at::vec::Vectorized<float>, 4096> welford_helper0(static_cast<int64_t>(16L));
            static WelfordHelper<at::vec::Vectorized<float>, 4096> masked_welford_helper0(static_cast<int64_t>(0L));
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
            {
                {
                    if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                    {
                        auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                        tmp_acc0_vec = welford_combine(tmp_acc0_vec, tmp0, &welford_helper0);
                    }
                }
            }
            tmp_acc0 = welford_combine(tmp_acc0, &scalar_welford_helper0);
            tmp_acc0_vec = welford_combine(tmp_acc0_vec, &welford_helper0);
            masked_tmp_acc0_vec = welford_combine(masked_tmp_acc0_vec, &masked_welford_helper0);
            tmp_acc0 = welford_combine(tmp_acc0, welford_vec_reduce_all(masked_tmp_acc0_vec));
            tmp_acc0 = welford_combine(tmp_acc0, welford_vec_reduce_all(tmp_acc0_vec));
            out_ptr0[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0.mean);
            out_ptr1[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0.m2);
        }
    }
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = out_ptr0[static_cast<int64_t>(0L)];
                    auto tmp4 = out_ptr1[static_cast<int64_t>(0L)];
                    auto tmp12 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp14 = at::vec::Vectorized<float>::loadu(in_ptr2 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp2 = at::vec::Vectorized<float>(tmp1);
                    auto tmp3 = tmp0 - tmp2;
                    auto tmp5 = static_cast<float>(128.0);
                    auto tmp6 = tmp4 / tmp5;
                    auto tmp7 = static_cast<float>(1e-05);
                    auto tmp8 = float(tmp6 + tmp7);
                    auto tmp9 = 1 / std::sqrt(tmp8);
                    auto tmp10 = at::vec::Vectorized<float>(tmp9);
                    auto tmp11 = tmp3 * tmp10;
                    auto tmp13 = tmp11 * tmp12;
                    auto tmp15 = tmp13 + tmp14;
                    auto tmp16 = static_cast<float>(0.5);
                    auto tmp17 = at::vec::Vectorized<float>(tmp16);
                    auto tmp18 = tmp15 * tmp17;
                    auto tmp19 = static_cast<float>(0.7071067811865476);
                    auto tmp20 = at::vec::Vectorized<float>(tmp19);
                    auto tmp21 = tmp15 * tmp20;
                    auto tmp22 = tmp21.erf();
                    auto tmp23 = static_cast<float>(1.0);
                    auto tmp24 = at::vec::Vectorized<float>(tmp23);
                    auto tmp25 = tmp22 + tmp24;
                    auto tmp26 = tmp18 * tmp25;
                    tmp26.store(out_ptr2 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__native_batch_norm_legit_no_training_relu_15 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(96L); x0+=static_cast<int64_t>(1L))
            {
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                            auto tmp1 = in_ptr0[static_cast<int64_t>(x0)];
                            auto tmp4 = in_ptr1[static_cast<int64_t>(x0)];
                            auto tmp10 = in_ptr2[static_cast<int64_t>(x0)];
                            auto tmp13 = in_ptr3[static_cast<int64_t>(x0)];
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 - tmp2;
                            auto tmp5 = static_cast<float>(1e-05);
                            auto tmp6 = float(tmp4 + tmp5);
                            auto tmp7 = 1 / std::sqrt(tmp6);
                            auto tmp8 = at::vec::Vectorized<float>(tmp7);
                            auto tmp9 = tmp3 * tmp8;
                            auto tmp11 = at::vec::Vectorized<float>(tmp10);
                            auto tmp12 = tmp9 * tmp11;
                            auto tmp14 = at::vec::Vectorized<float>(tmp13);
                            auto tmp15 = tmp12 + tmp14;
                            auto tmp16 = at::vec::clamp_min(tmp15, decltype(tmp15)(0));
                            tmp16.store(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__native_batch_norm_legit_no_training_mean_16 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       float* in_out_ptr1,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    auto out_ptr0 = in_out_ptr1;
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(96L); x0+=static_cast<int64_t>(1L))
            {
                {
                    float tmp_acc0 = 0;
                    at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                    for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                    {
                        {
                            if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                            {
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp1 = in_ptr0[static_cast<int64_t>(x0)];
                                auto tmp4 = in_ptr1[static_cast<int64_t>(x0)];
                                auto tmp10 = in_ptr2[static_cast<int64_t>(x0)];
                                auto tmp13 = in_ptr3[static_cast<int64_t>(x0)];
                                auto tmp2 = at::vec::Vectorized<float>(tmp1);
                                auto tmp3 = tmp0 - tmp2;
                                auto tmp5 = static_cast<float>(1e-05);
                                auto tmp6 = float(tmp4 + tmp5);
                                auto tmp7 = 1 / std::sqrt(tmp6);
                                auto tmp8 = at::vec::Vectorized<float>(tmp7);
                                auto tmp9 = tmp3 * tmp8;
                                auto tmp11 = at::vec::Vectorized<float>(tmp10);
                                auto tmp12 = tmp9 * tmp11;
                                auto tmp14 = at::vec::Vectorized<float>(tmp13);
                                auto tmp15 = tmp12 + tmp14;
                                tmp15.store(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0));
                                tmp_acc0_vec = tmp_acc0_vec + tmp15;
                            }
                        }
                    }
                    tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
                    in_out_ptr1[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc0);
                }
            }
        }
        #pragma omp single
        {
            {
                for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(96L); x0+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(96L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                            auto tmp1 = static_cast<float>(400.0);
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 / tmp2;
                            tmp3.store(in_out_ptr1 + static_cast<int64_t>(x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_relu_17 = async_compile.cpp_pybinding(['float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(12L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(8L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = at::vec::clamp_min(tmp0, decltype(tmp0)(0));
                    tmp1.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
                if(C10_UNLIKELY(x0 >= static_cast<int64_t>(8L) && x0 < static_cast<int64_t>(12L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(4L));
                    auto tmp1 = at::vec::clamp_min(tmp0, decltype(tmp0)(0));
                    tmp1.store(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(4L));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__native_batch_norm_legit_no_training_add_mul_relu_sigmoid_unsqueeze_18 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       float* in_out_ptr1,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3,
                       const float* in_ptr4)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(96L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(96L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = decltype(tmp0)(1)/(decltype(tmp0)(1) + tmp0.neg().exp());
                    tmp1.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(96L); x0+=static_cast<int64_t>(1L))
            {
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr1 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                            auto tmp1 = in_out_ptr0[static_cast<int64_t>(x0)];
                            auto tmp4 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                            auto tmp5 = in_ptr1[static_cast<int64_t>(x0)];
                            auto tmp8 = in_ptr2[static_cast<int64_t>(x0)];
                            auto tmp14 = in_ptr3[static_cast<int64_t>(x0)];
                            auto tmp17 = in_ptr4[static_cast<int64_t>(x0)];
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 * tmp2;
                            auto tmp6 = at::vec::Vectorized<float>(tmp5);
                            auto tmp7 = tmp4 - tmp6;
                            auto tmp9 = static_cast<float>(1e-05);
                            auto tmp10 = float(tmp8 + tmp9);
                            auto tmp11 = 1 / std::sqrt(tmp10);
                            auto tmp12 = at::vec::Vectorized<float>(tmp11);
                            auto tmp13 = tmp7 * tmp12;
                            auto tmp15 = at::vec::Vectorized<float>(tmp14);
                            auto tmp16 = tmp13 * tmp15;
                            auto tmp18 = at::vec::Vectorized<float>(tmp17);
                            auto tmp19 = tmp16 + tmp18;
                            auto tmp20 = tmp3 + tmp19;
                            auto tmp21 = at::vec::clamp_min(tmp20, decltype(tmp20)(0));
                            tmp21.store(in_out_ptr1 + static_cast<int64_t>(x1 + 400L*x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_19 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const float* in_ptr0,
                       const float* in_ptr1)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(96L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(96L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = decltype(tmp0)(1)/(decltype(tmp0)(1) + tmp0.neg().exp());
                    tmp1.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(96L); x0+=static_cast<int64_t>(1L))
            {
                {
                    float tmp_acc0 = 0;
                    at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                    for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                    {
                        {
                            if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                            {
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp1 = in_out_ptr0[static_cast<int64_t>(x0)];
                                auto tmp4 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp2 = at::vec::Vectorized<float>(tmp1);
                                auto tmp3 = tmp0 * tmp2;
                                auto tmp5 = tmp3 + tmp4;
                                auto tmp6 = at::vec::clamp_min(tmp5, decltype(tmp5)(0));
                                tmp_acc0_vec = tmp_acc0_vec + tmp6;
                            }
                        }
                    }
                    tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
                    in_out_ptr0[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc0);
                }
            }
        }
        #pragma omp single
        {
            {
                for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(96L); x0+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(96L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                            auto tmp1 = static_cast<float>(400.0);
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 / tmp2;
                            tmp3.store(in_out_ptr0 + static_cast<int64_t>(x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__native_batch_norm_legit_no_training_relu_20 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(1L))
            {
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                            auto tmp1 = in_ptr0[static_cast<int64_t>(x0)];
                            auto tmp4 = in_ptr1[static_cast<int64_t>(x0)];
                            auto tmp10 = in_ptr2[static_cast<int64_t>(x0)];
                            auto tmp13 = in_ptr3[static_cast<int64_t>(x0)];
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 - tmp2;
                            auto tmp5 = static_cast<float>(1e-05);
                            auto tmp6 = float(tmp4 + tmp5);
                            auto tmp7 = 1 / std::sqrt(tmp6);
                            auto tmp8 = at::vec::Vectorized<float>(tmp7);
                            auto tmp9 = tmp3 * tmp8;
                            auto tmp11 = at::vec::Vectorized<float>(tmp10);
                            auto tmp12 = tmp9 * tmp11;
                            auto tmp14 = at::vec::Vectorized<float>(tmp13);
                            auto tmp15 = tmp12 + tmp14;
                            auto tmp16 = at::vec::clamp_min(tmp15, decltype(tmp15)(0));
                            tmp16.store(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__native_batch_norm_legit_no_training_mean_21 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       float* in_out_ptr1,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    auto out_ptr0 = in_out_ptr1;
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(1L))
            {
                {
                    float tmp_acc0 = 0;
                    at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                    for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                    {
                        {
                            if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                            {
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp1 = in_ptr0[static_cast<int64_t>(x0)];
                                auto tmp4 = in_ptr1[static_cast<int64_t>(x0)];
                                auto tmp10 = in_ptr2[static_cast<int64_t>(x0)];
                                auto tmp13 = in_ptr3[static_cast<int64_t>(x0)];
                                auto tmp2 = at::vec::Vectorized<float>(tmp1);
                                auto tmp3 = tmp0 - tmp2;
                                auto tmp5 = static_cast<float>(1e-05);
                                auto tmp6 = float(tmp4 + tmp5);
                                auto tmp7 = 1 / std::sqrt(tmp6);
                                auto tmp8 = at::vec::Vectorized<float>(tmp7);
                                auto tmp9 = tmp3 * tmp8;
                                auto tmp11 = at::vec::Vectorized<float>(tmp10);
                                auto tmp12 = tmp9 * tmp11;
                                auto tmp14 = at::vec::Vectorized<float>(tmp13);
                                auto tmp15 = tmp12 + tmp14;
                                tmp15.store(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0));
                                tmp_acc0_vec = tmp_acc0_vec + tmp15;
                            }
                        }
                    }
                    tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
                    in_out_ptr1[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc0);
                }
            }
        }
        #pragma omp single
        {
            {
                for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                            auto tmp1 = static_cast<float>(400.0);
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 / tmp2;
                            tmp3.store(in_out_ptr1 + static_cast<int64_t>(x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_relu_22 = async_compile.cpp_pybinding(['float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(16L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(16L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = at::vec::clamp_min(tmp0, decltype(tmp0)(0));
                    tmp1.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused__native_batch_norm_legit_no_training_add_mul_relu_sigmoid_unsqueeze_23 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       float* in_out_ptr1,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3,
                       const float* in_ptr4)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = decltype(tmp0)(1)/(decltype(tmp0)(1) + tmp0.neg().exp());
                    tmp1.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(1L))
            {
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr1 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                            auto tmp1 = in_out_ptr0[static_cast<int64_t>(x0)];
                            auto tmp4 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                            auto tmp5 = in_ptr1[static_cast<int64_t>(x0)];
                            auto tmp8 = in_ptr2[static_cast<int64_t>(x0)];
                            auto tmp14 = in_ptr3[static_cast<int64_t>(x0)];
                            auto tmp17 = in_ptr4[static_cast<int64_t>(x0)];
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 * tmp2;
                            auto tmp6 = at::vec::Vectorized<float>(tmp5);
                            auto tmp7 = tmp4 - tmp6;
                            auto tmp9 = static_cast<float>(1e-05);
                            auto tmp10 = float(tmp8 + tmp9);
                            auto tmp11 = 1 / std::sqrt(tmp10);
                            auto tmp12 = at::vec::Vectorized<float>(tmp11);
                            auto tmp13 = tmp7 * tmp12;
                            auto tmp15 = at::vec::Vectorized<float>(tmp14);
                            auto tmp16 = tmp13 * tmp15;
                            auto tmp18 = at::vec::Vectorized<float>(tmp17);
                            auto tmp19 = tmp16 + tmp18;
                            auto tmp20 = tmp3 + tmp19;
                            auto tmp21 = at::vec::clamp_min(tmp20, decltype(tmp20)(0));
                            tmp21.store(in_out_ptr1 + static_cast<int64_t>(x1 + 400L*x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_24 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const float* in_ptr0,
                       const float* in_ptr1)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = decltype(tmp0)(1)/(decltype(tmp0)(1) + tmp0.neg().exp());
                    tmp1.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(1L))
            {
                {
                    float tmp_acc0 = 0;
                    at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                    for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                    {
                        {
                            if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                            {
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp1 = in_out_ptr0[static_cast<int64_t>(x0)];
                                auto tmp4 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x1 + 400L*x0), static_cast<int64_t>(8));
                                auto tmp2 = at::vec::Vectorized<float>(tmp1);
                                auto tmp3 = tmp0 * tmp2;
                                auto tmp5 = tmp3 + tmp4;
                                auto tmp6 = at::vec::clamp_min(tmp5, decltype(tmp5)(0));
                                tmp_acc0_vec = tmp_acc0_vec + tmp6;
                            }
                        }
                    }
                    tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
                    in_out_ptr0[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc0);
                }
            }
        }
        #pragma omp single
        {
            {
                for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                            auto tmp1 = static_cast<float>(400.0);
                            auto tmp2 = at::vec::Vectorized<float>(tmp1);
                            auto tmp3 = tmp0 / tmp2;
                            tmp3.store(in_out_ptr0 + static_cast<int64_t>(x0));
                        }
                    }
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_bmm_cat_gelu_native_layer_norm_permute_stack_unsqueeze_view_25 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'float*', 'float*', 'float*', 'float*', 'float*', 'float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3,
                       const float* in_ptr4,
                       const float* in_ptr5,
                       const float* in_ptr6,
                       const float* in_ptr7,
                       float* out_ptr0,
                       float* out_ptr1,
                       float* out_ptr2,
                       float* out_ptr3,
                       float* out_ptr4,
                       float* out_ptr5,
                       float* out_ptr6)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    auto in_ptr0 = in_out_ptr0;
    {
        {
            Welford<float> tmp_acc0 = Welford<float>();
            Welford<at::vec::Vectorized<float>> tmp_acc0_vec = Welford<at::vec::Vectorized<float>>();
            Welford<at::vec::Vectorized<float>> masked_tmp_acc0_vec = Welford<at::vec::Vectorized<float>>();
            static WelfordHelper<float, 4096> scalar_welford_helper0(static_cast<int64_t>(128L));
            static WelfordHelper<at::vec::Vectorized<float>, 4096> welford_helper0(static_cast<int64_t>(16L));
            static WelfordHelper<at::vec::Vectorized<float>, 4096> masked_welford_helper0(static_cast<int64_t>(0L));
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
            {
                {
                    if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                    {
                        auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                        tmp_acc0_vec = welford_combine(tmp_acc0_vec, tmp0, &welford_helper0);
                    }
                }
            }
            tmp_acc0 = welford_combine(tmp_acc0, &scalar_welford_helper0);
            tmp_acc0_vec = welford_combine(tmp_acc0_vec, &welford_helper0);
            masked_tmp_acc0_vec = welford_combine(masked_tmp_acc0_vec, &masked_welford_helper0);
            tmp_acc0 = welford_combine(tmp_acc0, welford_vec_reduce_all(masked_tmp_acc0_vec));
            tmp_acc0 = welford_combine(tmp_acc0, welford_vec_reduce_all(tmp_acc0_vec));
            out_ptr0[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0.mean);
            out_ptr1[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0.m2);
        }
    }
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = out_ptr0[static_cast<int64_t>(0L)];
                    auto tmp4 = out_ptr1[static_cast<int64_t>(0L)];
                    auto tmp12 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp14 = at::vec::Vectorized<float>::loadu(in_ptr2 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp2 = at::vec::Vectorized<float>(tmp1);
                    auto tmp3 = tmp0 - tmp2;
                    auto tmp5 = static_cast<float>(128.0);
                    auto tmp6 = tmp4 / tmp5;
                    auto tmp7 = static_cast<float>(1e-05);
                    auto tmp8 = float(tmp6 + tmp7);
                    auto tmp9 = 1 / std::sqrt(tmp8);
                    auto tmp10 = at::vec::Vectorized<float>(tmp9);
                    auto tmp11 = tmp3 * tmp10;
                    auto tmp13 = tmp11 * tmp12;
                    auto tmp15 = tmp13 + tmp14;
                    auto tmp16 = static_cast<float>(0.5);
                    auto tmp17 = at::vec::Vectorized<float>(tmp16);
                    auto tmp18 = tmp15 * tmp17;
                    auto tmp19 = static_cast<float>(0.7071067811865476);
                    auto tmp20 = at::vec::Vectorized<float>(tmp19);
                    auto tmp21 = tmp15 * tmp20;
                    auto tmp22 = tmp21.erf();
                    auto tmp23 = static_cast<float>(1.0);
                    auto tmp24 = at::vec::Vectorized<float>(tmp23);
                    auto tmp25 = tmp22 + tmp24;
                    auto tmp26 = tmp18 * tmp25;
                    tmp26.store(out_ptr2 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                {
                    auto tmp0 = in_ptr3[static_cast<int64_t>(0L)];
                    auto tmp1 = at::vec::Vectorized<float>::loadu(in_ptr4 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp4 = in_ptr3[static_cast<int64_t>(1L)];
                    auto tmp5 = at::vec::Vectorized<float>::loadu(in_ptr4 + static_cast<int64_t>(128L + x0), static_cast<int64_t>(8));
                    auto tmp9 = in_ptr3[static_cast<int64_t>(2L)];
                    auto tmp10 = at::vec::Vectorized<float>::loadu(in_ptr4 + static_cast<int64_t>(256L + x0), static_cast<int64_t>(8));
                    auto tmp14 = in_ptr3[static_cast<int64_t>(3L)];
                    auto tmp15 = at::vec::Vectorized<float>::loadu(in_ptr4 + static_cast<int64_t>(384L + x0), static_cast<int64_t>(8));
                    auto tmp2 = at::vec::Vectorized<float>(tmp0);
                    auto tmp3 = tmp2 * tmp1;
                    auto tmp6 = at::vec::Vectorized<float>(tmp4);
                    auto tmp7 = tmp6 * tmp5;
                    auto tmp8 = tmp3 + tmp7;
                    auto tmp11 = at::vec::Vectorized<float>(tmp9);
                    auto tmp12 = tmp11 * tmp10;
                    auto tmp13 = tmp8 + tmp12;
                    auto tmp16 = at::vec::Vectorized<float>(tmp14);
                    auto tmp17 = tmp16 * tmp15;
                    auto tmp18 = tmp13 + tmp17;
                    tmp18.store(out_ptr3 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    {
        {
            Welford<float> tmp_acc0 = Welford<float>();
            Welford<at::vec::Vectorized<float>> tmp_acc0_vec = Welford<at::vec::Vectorized<float>>();
            Welford<at::vec::Vectorized<float>> masked_tmp_acc0_vec = Welford<at::vec::Vectorized<float>>();
            static WelfordHelper<float, 4096> scalar_welford_helper0(static_cast<int64_t>(256L));
            static WelfordHelper<at::vec::Vectorized<float>, 4096> welford_helper0(static_cast<int64_t>(32L));
            static WelfordHelper<at::vec::Vectorized<float>, 4096> masked_welford_helper0(static_cast<int64_t>(0L));
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(256L); x0+=static_cast<int64_t>(8L))
            {
                {
                    if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(256L)))
                    {
                        auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr5 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                        tmp_acc0_vec = welford_combine(tmp_acc0_vec, tmp0, &welford_helper0);
                    }
                }
            }
            tmp_acc0 = welford_combine(tmp_acc0, &scalar_welford_helper0);
            tmp_acc0_vec = welford_combine(tmp_acc0_vec, &welford_helper0);
            masked_tmp_acc0_vec = welford_combine(masked_tmp_acc0_vec, &masked_welford_helper0);
            tmp_acc0 = welford_combine(tmp_acc0, welford_vec_reduce_all(masked_tmp_acc0_vec));
            tmp_acc0 = welford_combine(tmp_acc0, welford_vec_reduce_all(tmp_acc0_vec));
            out_ptr4[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0.mean);
            out_ptr5[static_cast<int64_t>(0L)] = static_cast<float>(tmp_acc0.m2);
        }
    }
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(256L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(256L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr5 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = out_ptr4[static_cast<int64_t>(0L)];
                    auto tmp4 = out_ptr5[static_cast<int64_t>(0L)];
                    auto tmp12 = at::vec::Vectorized<float>::loadu(in_ptr6 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp14 = at::vec::Vectorized<float>::loadu(in_ptr7 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp2 = at::vec::Vectorized<float>(tmp1);
                    auto tmp3 = tmp0 - tmp2;
                    auto tmp5 = static_cast<float>(256.0);
                    auto tmp6 = tmp4 / tmp5;
                    auto tmp7 = static_cast<float>(1e-05);
                    auto tmp8 = float(tmp6 + tmp7);
                    auto tmp9 = 1 / std::sqrt(tmp8);
                    auto tmp10 = at::vec::Vectorized<float>(tmp9);
                    auto tmp11 = tmp3 * tmp10;
                    auto tmp13 = tmp11 * tmp12;
                    auto tmp15 = tmp13 + tmp14;
                    tmp15.store(out_ptr6 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_gelu_26 = async_compile.cpp_pybinding(['float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = static_cast<float>(0.5);
                    auto tmp2 = at::vec::Vectorized<float>(tmp1);
                    auto tmp3 = tmp0 * tmp2;
                    auto tmp4 = static_cast<float>(0.7071067811865476);
                    auto tmp5 = at::vec::Vectorized<float>(tmp4);
                    auto tmp6 = tmp0 * tmp5;
                    auto tmp7 = tmp6.erf();
                    auto tmp8 = static_cast<float>(1.0);
                    auto tmp9 = at::vec::Vectorized<float>(tmp8);
                    auto tmp10 = tmp7 + tmp9;
                    auto tmp11 = tmp3 * tmp10;
                    tmp11.store(in_out_ptr0 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1 = args
        args.clear()
        buf145 = empty_strided_cpu((1, 4), (4, 1), torch.float32)
        assert_size_stride_grouped((arg8_1, arg6_1, arg7_1), ((256, ), (1, 382), (256, 382)), ((1, ), (382, 1), (382, 1)), 'input')
        cpp_fused_scatter_zeros_like_0(buf145)
        buf0 = empty_strided_cpu((1, 256), (256, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_4], Original ATen: [aten.t, aten.addmm]
        extern_kernels.addmm(arg8_1, arg6_1, reinterpret_tensor(arg7_1, (382, 256), (1, 382), 0), alpha=1, beta=1, out=buf0)
        del arg6_1
        del arg7_1
        del arg8_1
        buf1 = buf0; del buf0  # reuse
        assert_size_stride_grouped((arg10_1, arg9_1), ((128, ), (128, 256)), ((1, ), (256, 1)), 'input')
        cpp_fused_gelu_1(buf1)
        buf2 = empty_strided_cpu((1, 128), (128, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_5, input_7], Original ATen: [aten.gelu, aten.t, aten.addmm]
        extern_kernels.addmm(arg10_1, buf1, reinterpret_tensor(arg9_1, (256, 128), (1, 256), 0), alpha=1, beta=1, out=buf2)
        del arg10_1
        del arg9_1
        buf3 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        buf4 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        assert_size_stride_grouped((arg11_1, arg12_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf158 = buf1; del buf1  # reuse
        buf157 = reinterpret_tensor(buf158, (1, 128), (256, 1), 128)  # alias
        assert_size_stride_grouped((arg0_1, arg1_1), ((1, 11, 400), (64, 11, 7)), ((4400, 400, 1), (77, 7, 1)), 'input')
        cpp_fused_gelu_native_layer_norm_2(buf2, arg11_1, arg12_1, buf3, buf4, buf157)
        del arg11_1
        del arg12_1
        # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
        buf6 = extern_kernels.convolution(arg0_1, arg1_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf6, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg0_1
        del arg1_1
        assert_size_stride_grouped((arg2_1, arg3_1, arg4_1, arg5_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf7 = buf6; del buf6  # reuse
        buf8 = empty_strided_cpu((1, 64), (64, 1), torch.float32)
        buf11 = buf2; del buf2  # reuse
        buf9 = reinterpret_tensor(buf11, (1, 64), (128, 1), 64)  # alias
        buf10 = reinterpret_tensor(buf11, (1, 64), (128, 1), 0)  # alias
        assert_size_stride_grouped((arg14_1, arg13_1), ((64, ), (64, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_amax_mean_relu_3(buf7, arg2_1, arg3_1, arg4_1, arg5_1, buf8, buf9, buf10)
        del arg2_1
        del arg3_1
        del arg4_1
        del arg5_1
        del buf10
        del buf9
        buf12 = buf8; del buf8  # reuse
        # Topologically Sorted Source Nodes: [input_10], Original ATen: [aten.t, aten.addmm]
        extern_kernels.addmm(arg14_1, buf11, reinterpret_tensor(arg13_1, (128, 64), (1, 128), 0), alpha=1, beta=1, out=buf12)
        del arg13_1
        del arg14_1
        buf13 = buf12; del buf12  # reuse
        assert_size_stride_grouped((arg16_1, arg15_1), ((4, ), (4, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused_gelu_4(buf13)
        buf14 = empty_strided_cpu((1, 4), (4, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_11, input_13], Original ATen: [aten.gelu, aten.t, aten.addmm]
        extern_kernels.addmm(arg16_1, buf13, reinterpret_tensor(arg15_1, (64, 4), (1, 64), 0), alpha=1, beta=1, out=buf14)
        del arg15_1
        del arg16_1
        buf15 = buf4; del buf4  # reuse
        buf16 = buf14; del buf14  # reuse
        buf17 = buf3; del buf3  # reuse
        buf18 = buf16; del buf16  # reuse
        cpp_fused__softmax_5(buf18, buf15, buf17)
        # Topologically Sorted Source Nodes: [topk], Original ATen: [aten.topk]
        buf19 = torch.ops.aten.topk.default(buf18, 2, -1, True, True)
        buf20 = buf19[0]
        assert_tensor_metadata(buf20, (1, 2), (2, 1), torch.float32, 'torch.ops.aten.topk.default')
        assert_alignment(buf20, 16, 'torch.ops.aten.topk.default')
        buf21 = buf19[1]
        assert_tensor_metadata(buf21, (1, 2), (2, 1), torch.int64, 'torch.ops.aten.topk.default')
        assert_alignment(buf21, 16, 'torch.ops.aten.topk.default')
        del buf19
        buf143 = buf17; del buf17  # reuse
        buf144 = buf20; del buf20  # reuse
        assert_size_stride(arg17_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused_clamp_min_div_scatter_sum_zeros_like_6(buf144, buf21, buf143, buf145)
        # Topologically Sorted Source Nodes: [conv1d_1], Original ATen: [aten.convolution]
        buf22 = extern_kernels.convolution(buf7, arg17_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf22, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg17_1
        assert_size_stride_grouped((arg18_1, arg19_1, arg20_1, arg21_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf23 = buf22; del buf22  # reuse
        assert_size_stride(arg22_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_7(buf23, arg18_1, arg19_1, arg20_1, arg21_1)
        del arg18_1
        del arg19_1
        del arg20_1
        del arg21_1
        # Topologically Sorted Source Nodes: [batch_norm_1, h, conv1d_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf24 = extern_kernels.convolution(buf23, arg22_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf24, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg22_1
        del buf23
        assert_size_stride(arg123_1, (64, 64, 9), (576, 9, 1), 'input')
        # Topologically Sorted Source Nodes: [conv1d_15], Original ATen: [aten.convolution]
        buf105 = extern_kernels.convolution(buf7, arg123_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf105, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg123_1
        assert_size_stride_grouped((arg124_1, arg125_1, arg126_1, arg127_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf106 = buf105; del buf105  # reuse
        assert_size_stride(arg128_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_7(buf106, arg124_1, arg125_1, arg126_1, arg127_1)
        del arg124_1
        del arg125_1
        del arg126_1
        del arg127_1
        # Topologically Sorted Source Nodes: [batch_norm_15, h_24, conv1d_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf107 = extern_kernels.convolution(buf106, arg128_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf107, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg128_1
        del buf106
        assert_size_stride_grouped((arg23_1, arg24_1, arg25_1, arg26_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf25 = buf24; del buf24  # reuse
        buf26 = buf13; del buf13  # reuse
        buf27 = buf26; del buf26  # reuse
        assert_size_stride_grouped((arg28_1, arg27_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_8(buf25, buf27, arg23_1, arg24_1, arg25_1, arg26_1)
        del arg23_1
        del arg24_1
        del arg25_1
        del arg26_1
        buf28 = empty_strided_cpu((1, 8), (8, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s, linear_4], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg28_1, buf27, reinterpret_tensor(arg27_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf28)
        del arg27_1
        del arg28_1
        buf29 = buf28; del buf28  # reuse
        assert_size_stride_grouped((arg30_1, arg29_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_9(buf29)
        buf30 = buf27; del buf27  # reuse
        # Topologically Sorted Source Nodes: [s_1, linear_5], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg30_1, buf29, reinterpret_tensor(arg29_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf30)
        del arg29_1
        del arg30_1
        buf31 = buf30; del buf30  # reuse
        buf32 = buf25; del buf25  # reuse
        assert_size_stride_grouped((arg129_1, arg130_1, arg131_1, arg132_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf108 = buf107; del buf107  # reuse
        buf109 = empty_strided_cpu((1, 64), (64, 1), torch.float32)
        buf110 = buf109; del buf109  # reuse
        assert_size_stride_grouped((arg134_1, arg133_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_add_mean_mul_relu_sigmoid_unsqueeze_10(buf31, buf32, buf108, buf110, buf7, arg129_1, arg130_1, arg131_1, arg132_1)
        del arg129_1
        del arg130_1
        del arg131_1
        del arg132_1
        del buf31
        buf111 = buf29; del buf29  # reuse
        # Topologically Sorted Source Nodes: [s_18, linear_19], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg134_1, buf110, reinterpret_tensor(arg133_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf111)
        del arg133_1
        del arg134_1
        buf112 = buf111; del buf111  # reuse
        assert_size_stride_grouped((arg136_1, arg135_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_9(buf112)
        buf113 = buf110; del buf110  # reuse
        # Topologically Sorted Source Nodes: [s_19, linear_20], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg136_1, buf112, reinterpret_tensor(arg135_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf113)
        del arg135_1
        del arg136_1
        buf114 = buf113; del buf113  # reuse
        buf115 = buf108; del buf108  # reuse
        assert_size_stride(arg31_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused_add_mul_relu_sigmoid_unsqueeze_11(buf114, buf115, buf7)
        # Topologically Sorted Source Nodes: [conv1d_3], Original ATen: [aten.convolution]
        buf33 = extern_kernels.convolution(buf32, arg31_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf33, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg31_1
        assert_size_stride_grouped((arg32_1, arg33_1, arg34_1, arg35_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf34 = buf33; del buf33  # reuse
        assert_size_stride(arg36_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_7(buf34, arg32_1, arg33_1, arg34_1, arg35_1)
        del arg32_1
        del arg33_1
        del arg34_1
        del arg35_1
        # Topologically Sorted Source Nodes: [batch_norm_3, h_4, conv1d_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf35 = extern_kernels.convolution(buf34, arg36_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf35, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg36_1
        del buf34
        assert_size_stride(arg137_1, (64, 64, 9), (576, 9, 1), 'input')
        # Topologically Sorted Source Nodes: [conv1d_17], Original ATen: [aten.convolution]
        buf116 = extern_kernels.convolution(buf115, arg137_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf116, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg137_1
        assert_size_stride_grouped((arg138_1, arg139_1, arg140_1, arg141_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf117 = buf116; del buf116  # reuse
        assert_size_stride(arg142_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_7(buf117, arg138_1, arg139_1, arg140_1, arg141_1)
        del arg138_1
        del arg139_1
        del arg140_1
        del arg141_1
        # Topologically Sorted Source Nodes: [batch_norm_17, h_28, conv1d_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf118 = extern_kernels.convolution(buf117, arg142_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf118, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg142_1
        del buf117
        assert_size_stride_grouped((arg37_1, arg38_1, arg39_1, arg40_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf36 = buf35; del buf35  # reuse
        buf37 = buf114; del buf114  # reuse
        buf38 = buf37; del buf37  # reuse
        assert_size_stride_grouped((arg42_1, arg41_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_8(buf36, buf38, arg37_1, arg38_1, arg39_1, arg40_1)
        del arg37_1
        del arg38_1
        del arg39_1
        del arg40_1
        buf39 = buf112; del buf112  # reuse
        # Topologically Sorted Source Nodes: [s_3, linear_6], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg42_1, buf38, reinterpret_tensor(arg41_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf39)
        del arg41_1
        del arg42_1
        buf40 = buf39; del buf39  # reuse
        assert_size_stride_grouped((arg44_1, arg43_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_9(buf40)
        buf41 = buf38; del buf38  # reuse
        # Topologically Sorted Source Nodes: [s_4, linear_7], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg44_1, buf40, reinterpret_tensor(arg43_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf41)
        del arg43_1
        del arg44_1
        buf42 = buf41; del buf41  # reuse
        buf43 = reinterpret_tensor(buf42, (1, 64, 1, 1), (64, 1, 64, 64), 0); del buf42  # reuse
        buf44 = buf43; del buf43  # reuse
        assert_size_stride_grouped((arg46_1, arg45_1), ((128, ), (128, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_12(buf44, buf36, buf32)
        del buf32
        del buf36
        buf45 = buf11; del buf11  # reuse
        # Topologically Sorted Source Nodes: [s_5, unsqueeze_1, h_6, add_1, input_15, input_16, input_17, input_18], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf44, (1, 64), (0, 1), 0), reinterpret_tensor(arg45_1, (64, 128), (1, 64), 0), alpha=1, beta=1, out=buf45)
        del arg45_1
        del arg46_1
        buf46 = buf143; del buf143  # reuse
        buf47 = buf15; del buf15  # reuse
        assert_size_stride_grouped((arg47_1, arg48_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf147 = buf45; del buf45  # reuse
        buf155 = empty_strided_cpu((1, 512), (512, 1), torch.float32)
        buf151 = reinterpret_tensor(buf155, (1, 128), (512, 1), 0)  # alias
        assert_size_stride_grouped((arg143_1, arg144_1, arg145_1, arg146_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf119 = buf118; del buf118  # reuse
        buf120 = reinterpret_tensor(buf44, (1, 64), (64, 1), 0); del buf44  # reuse
        buf121 = buf120; del buf120  # reuse
        assert_size_stride_grouped((arg148_1, arg147_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_gelu_mean_native_layer_norm_13(buf147, buf119, buf121, arg47_1, arg48_1, arg143_1, arg144_1, arg145_1, arg146_1, buf46, buf47, buf151)
        del arg143_1
        del arg144_1
        del arg145_1
        del arg146_1
        del arg47_1
        del arg48_1
        buf122 = buf40; del buf40  # reuse
        # Topologically Sorted Source Nodes: [s_21, linear_21], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg148_1, buf121, reinterpret_tensor(arg147_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf122)
        del arg147_1
        del arg148_1
        buf123 = buf122; del buf122  # reuse
        assert_size_stride_grouped((arg150_1, arg149_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_9(buf123)
        buf124 = buf121; del buf121  # reuse
        # Topologically Sorted Source Nodes: [s_22, linear_22], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg150_1, buf123, reinterpret_tensor(arg149_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf124)
        del arg149_1
        del arg150_1
        buf125 = buf124; del buf124  # reuse
        buf126 = buf119; del buf119  # reuse
        assert_size_stride(arg151_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused_add_mul_relu_sigmoid_unsqueeze_11(buf125, buf126, buf115)
        del buf115
        # Topologically Sorted Source Nodes: [conv1d_19], Original ATen: [aten.convolution]
        buf127 = extern_kernels.convolution(buf126, arg151_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf127, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg151_1
        assert_size_stride_grouped((arg152_1, arg153_1, arg154_1, arg155_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf128 = buf127; del buf127  # reuse
        assert_size_stride(arg156_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_7(buf128, arg152_1, arg153_1, arg154_1, arg155_1)
        del arg152_1
        del arg153_1
        del arg154_1
        del arg155_1
        # Topologically Sorted Source Nodes: [batch_norm_19, h_32, conv1d_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf129 = extern_kernels.convolution(buf128, arg156_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf129, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg156_1
        del buf128
        assert_size_stride_grouped((arg157_1, arg158_1, arg159_1, arg160_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf130 = buf129; del buf129  # reuse
        buf131 = buf125; del buf125  # reuse
        buf132 = buf131; del buf131  # reuse
        assert_size_stride_grouped((arg162_1, arg161_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_8(buf130, buf132, arg157_1, arg158_1, arg159_1, arg160_1)
        del arg157_1
        del arg158_1
        del arg159_1
        del arg160_1
        buf133 = buf123; del buf123  # reuse
        # Topologically Sorted Source Nodes: [s_24, linear_23], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg162_1, buf132, reinterpret_tensor(arg161_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf133)
        del arg161_1
        del arg162_1
        buf134 = buf133; del buf133  # reuse
        assert_size_stride_grouped((arg164_1, arg163_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_9(buf134)
        buf135 = buf132; del buf132  # reuse
        # Topologically Sorted Source Nodes: [s_25, linear_24], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg164_1, buf134, reinterpret_tensor(arg163_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf135)
        del arg163_1
        del arg164_1
        del buf134
        buf136 = buf135; del buf135  # reuse
        buf137 = reinterpret_tensor(buf136, (1, 64, 1, 1), (64, 1, 64, 64), 0); del buf136  # reuse
        buf138 = buf137; del buf137  # reuse
        assert_size_stride_grouped((arg166_1, arg165_1), ((128, ), (128, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_12(buf138, buf130, buf126)
        del buf126
        del buf130
        buf139 = buf147; del buf147  # reuse
        # Topologically Sorted Source Nodes: [s_26, unsqueeze_8, h_34, add_8, input_41, input_42, input_43, input_44], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg166_1, reinterpret_tensor(buf138, (1, 64), (0, 1), 0), reinterpret_tensor(arg165_1, (64, 128), (1, 64), 0), alpha=1, beta=1, out=buf139)
        del arg165_1
        del arg166_1
        del buf138
        buf140 = buf47; del buf47  # reuse
        buf141 = buf46; del buf46  # reuse
        assert_size_stride_grouped((arg167_1, arg168_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf150 = buf139; del buf139  # reuse
        buf154 = reinterpret_tensor(buf155, (1, 128), (512, 1), 384)  # alias
        assert_size_stride(arg49_1, (96, 64, 5), (320, 5, 1), 'input')
        cpp_fused_gelu_native_layer_norm_14(buf150, arg167_1, arg168_1, buf140, buf141, buf154)
        del arg167_1
        del arg168_1
        # Topologically Sorted Source Nodes: [conv1d_5], Original ATen: [aten.convolution]
        buf49 = extern_kernels.convolution(buf7, arg49_1, stride=(1,), padding=(2,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf49, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg49_1
        assert_size_stride_grouped((arg50_1, arg51_1, arg52_1, arg53_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf50 = buf49; del buf49  # reuse
        assert_size_stride(arg54_1, (96, 96, 5), (480, 5, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_15(buf50, arg50_1, arg51_1, arg52_1, arg53_1)
        del arg50_1
        del arg51_1
        del arg52_1
        del arg53_1
        # Topologically Sorted Source Nodes: [batch_norm_5, h_8, conv1d_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf51 = extern_kernels.convolution(buf50, arg54_1, stride=(1,), padding=(2,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf51, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg54_1
        del buf50
        assert_size_stride_grouped((arg55_1, arg56_1, arg57_1, arg58_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf52 = buf51; del buf51  # reuse
        buf53 = empty_strided_cpu((1, 96), (96, 1), torch.float32)
        buf54 = buf53; del buf53  # reuse
        assert_size_stride_grouped((arg60_1, arg59_1), ((12, ), (12, 96)), ((1, ), (96, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_16(buf52, buf54, arg55_1, arg56_1, arg57_1, arg58_1)
        del arg55_1
        del arg56_1
        del arg57_1
        del arg58_1
        buf55 = empty_strided_cpu((1, 12), (12, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_6, linear_9], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg60_1, buf54, reinterpret_tensor(arg59_1, (96, 12), (1, 96), 0), alpha=1, beta=1, out=buf55)
        del arg59_1
        del arg60_1
        buf56 = buf55; del buf55  # reuse
        assert_size_stride_grouped((arg62_1, arg61_1), ((96, ), (96, 12)), ((1, ), (12, 1)), 'input')
        cpp_fused_relu_17(buf56)
        buf57 = buf54; del buf54  # reuse
        # Topologically Sorted Source Nodes: [s_7, linear_10], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg62_1, buf56, reinterpret_tensor(arg61_1, (12, 96), (1, 12), 0), alpha=1, beta=1, out=buf57)
        del arg61_1
        del arg62_1
        assert_size_stride(arg63_1, (96, 64, 1), (64, 1, 1), 'input')
        # Topologically Sorted Source Nodes: [input_21], Original ATen: [aten.convolution]
        buf59 = extern_kernels.convolution(buf7, arg63_1, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf59, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg63_1
        assert_size_stride_grouped((arg64_1, arg65_1, arg66_1, arg67_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf58 = buf57; del buf57  # reuse
        buf60 = buf52; del buf52  # reuse
        assert_size_stride(arg68_1, (96, 96, 5), (480, 5, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_add_mul_relu_sigmoid_unsqueeze_18(buf58, buf60, buf59, arg64_1, arg65_1, arg66_1, arg67_1)
        del arg64_1
        del arg65_1
        del arg66_1
        del arg67_1
        del buf59
        # Topologically Sorted Source Nodes: [conv1d_8], Original ATen: [aten.convolution]
        buf61 = extern_kernels.convolution(buf60, arg68_1, stride=(1,), padding=(4,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf61, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg68_1
        assert_size_stride_grouped((arg69_1, arg70_1, arg71_1, arg72_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf62 = buf61; del buf61  # reuse
        assert_size_stride(arg73_1, (96, 96, 5), (480, 5, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_15(buf62, arg69_1, arg70_1, arg71_1, arg72_1)
        del arg69_1
        del arg70_1
        del arg71_1
        del arg72_1
        # Topologically Sorted Source Nodes: [batch_norm_8, h_12, conv1d_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf63 = extern_kernels.convolution(buf62, arg73_1, stride=(1,), padding=(4,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf63, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg73_1
        del buf62
        assert_size_stride_grouped((arg74_1, arg75_1, arg76_1, arg77_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf64 = buf63; del buf63  # reuse
        buf65 = buf58; del buf58  # reuse
        buf66 = buf65; del buf65  # reuse
        assert_size_stride_grouped((arg79_1, arg78_1), ((12, ), (12, 96)), ((1, ), (96, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_16(buf64, buf66, arg74_1, arg75_1, arg76_1, arg77_1)
        del arg74_1
        del arg75_1
        del arg76_1
        del arg77_1
        buf67 = buf56; del buf56  # reuse
        # Topologically Sorted Source Nodes: [s_9, linear_11], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg79_1, buf66, reinterpret_tensor(arg78_1, (96, 12), (1, 96), 0), alpha=1, beta=1, out=buf67)
        del arg78_1
        del arg79_1
        buf68 = buf67; del buf67  # reuse
        assert_size_stride_grouped((arg81_1, arg80_1), ((96, ), (96, 12)), ((1, ), (12, 1)), 'input')
        cpp_fused_relu_17(buf68)
        buf69 = buf66; del buf66  # reuse
        # Topologically Sorted Source Nodes: [s_10, linear_12], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg81_1, buf68, reinterpret_tensor(arg80_1, (12, 96), (1, 12), 0), alpha=1, beta=1, out=buf69)
        del arg80_1
        del arg81_1
        del buf68
        buf70 = buf69; del buf69  # reuse
        buf71 = reinterpret_tensor(buf70, (1, 96, 1, 1), (96, 1, 96, 96), 0); del buf70  # reuse
        buf72 = buf71; del buf71  # reuse
        assert_size_stride_grouped((arg83_1, arg82_1), ((128, ), (128, 96)), ((1, ), (96, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_19(buf72, buf64, buf60)
        del buf60
        del buf64
        buf73 = buf150; del buf150  # reuse
        # Topologically Sorted Source Nodes: [s_11, unsqueeze_3, h_14, add_3, input_24, input_25, input_26, input_27], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg83_1, reinterpret_tensor(buf72, (1, 96), (0, 1), 0), reinterpret_tensor(arg82_1, (96, 128), (1, 96), 0), alpha=1, beta=1, out=buf73)
        del arg82_1
        del arg83_1
        del buf72
        buf74 = buf141; del buf141  # reuse
        buf75 = buf140; del buf140  # reuse
        assert_size_stride_grouped((arg84_1, arg85_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf148 = buf73; del buf73  # reuse
        buf152 = reinterpret_tensor(buf155, (1, 128), (512, 1), 128)  # alias
        assert_size_stride(arg86_1, (128, 64, 3), (192, 3, 1), 'input')
        cpp_fused_gelu_native_layer_norm_14(buf148, arg84_1, arg85_1, buf74, buf75, buf152)
        del arg84_1
        del arg85_1
        del buf74
        del buf75
        # Topologically Sorted Source Nodes: [conv1d_10], Original ATen: [aten.convolution]
        buf77 = extern_kernels.convolution(buf7, arg86_1, stride=(1,), padding=(1,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf77, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg86_1
        assert_size_stride_grouped((arg87_1, arg88_1, arg89_1, arg90_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf78 = buf77; del buf77  # reuse
        assert_size_stride(arg91_1, (128, 128, 3), (384, 3, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_20(buf78, arg87_1, arg88_1, arg89_1, arg90_1)
        del arg87_1
        del arg88_1
        del arg89_1
        del arg90_1
        # Topologically Sorted Source Nodes: [batch_norm_10, h_16, conv1d_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf79 = extern_kernels.convolution(buf78, arg91_1, stride=(1,), padding=(1,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf79, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg91_1
        del buf78
        assert_size_stride_grouped((arg92_1, arg93_1, arg94_1, arg95_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf80 = buf79; del buf79  # reuse
        buf81 = buf148; del buf148  # reuse
        buf82 = buf81; del buf81  # reuse
        assert_size_stride_grouped((arg97_1, arg96_1), ((16, ), (16, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_21(buf80, buf82, arg92_1, arg93_1, arg94_1, arg95_1)
        del arg92_1
        del arg93_1
        del arg94_1
        del arg95_1
        buf83 = empty_strided_cpu((1, 16), (16, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_12, linear_14], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg97_1, buf82, reinterpret_tensor(arg96_1, (128, 16), (1, 128), 0), alpha=1, beta=1, out=buf83)
        del arg96_1
        del arg97_1
        buf84 = buf83; del buf83  # reuse
        assert_size_stride_grouped((arg99_1, arg98_1), ((128, ), (128, 16)), ((1, ), (16, 1)), 'input')
        cpp_fused_relu_22(buf84)
        buf85 = buf82; del buf82  # reuse
        # Topologically Sorted Source Nodes: [s_13, linear_15], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg99_1, buf84, reinterpret_tensor(arg98_1, (16, 128), (1, 16), 0), alpha=1, beta=1, out=buf85)
        del arg98_1
        del arg99_1
        del buf84
        assert_size_stride(arg100_1, (128, 64, 1), (64, 1, 1), 'input')
        # Topologically Sorted Source Nodes: [input_30], Original ATen: [aten.convolution]
        buf87 = extern_kernels.convolution(buf7, arg100_1, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf87, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg100_1
        del buf7
        assert_size_stride_grouped((arg101_1, arg102_1, arg103_1, arg104_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf86 = buf85; del buf85  # reuse
        buf88 = buf80; del buf80  # reuse
        assert_size_stride(arg105_1, (128, 128, 3), (384, 3, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_add_mul_relu_sigmoid_unsqueeze_23(buf86, buf88, buf87, arg101_1, arg102_1, arg103_1, arg104_1)
        del arg101_1
        del arg102_1
        del arg103_1
        del arg104_1
        del buf87
        # Topologically Sorted Source Nodes: [conv1d_13], Original ATen: [aten.convolution]
        buf89 = extern_kernels.convolution(buf88, arg105_1, stride=(1,), padding=(2,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf89, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg105_1
        assert_size_stride_grouped((arg106_1, arg107_1, arg108_1, arg109_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf90 = buf89; del buf89  # reuse
        assert_size_stride(arg110_1, (128, 128, 3), (384, 3, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_20(buf90, arg106_1, arg107_1, arg108_1, arg109_1)
        del arg106_1
        del arg107_1
        del arg108_1
        del arg109_1
        # Topologically Sorted Source Nodes: [batch_norm_13, h_20, conv1d_14], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf91 = extern_kernels.convolution(buf90, arg110_1, stride=(1,), padding=(2,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf91, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg110_1
        del buf90
        assert_size_stride_grouped((arg111_1, arg112_1, arg113_1, arg114_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf92 = buf91; del buf91  # reuse
        buf93 = buf86; del buf86  # reuse
        buf94 = buf93; del buf93  # reuse
        assert_size_stride_grouped((arg116_1, arg115_1), ((16, ), (16, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_21(buf92, buf94, arg111_1, arg112_1, arg113_1, arg114_1)
        del arg111_1
        del arg112_1
        del arg113_1
        del arg114_1
        buf95 = empty_strided_cpu((1, 16), (16, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_15, linear_16], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg116_1, buf94, reinterpret_tensor(arg115_1, (128, 16), (1, 128), 0), alpha=1, beta=1, out=buf95)
        del arg115_1
        del arg116_1
        buf96 = buf95; del buf95  # reuse
        assert_size_stride_grouped((arg118_1, arg117_1), ((128, ), (128, 16)), ((1, ), (16, 1)), 'input')
        cpp_fused_relu_22(buf96)
        buf97 = buf94; del buf94  # reuse
        # Topologically Sorted Source Nodes: [s_16, linear_17], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg118_1, buf96, reinterpret_tensor(arg117_1, (16, 128), (1, 16), 0), alpha=1, beta=1, out=buf97)
        del arg117_1
        del arg118_1
        del buf96
        buf98 = buf97; del buf97  # reuse
        buf99 = reinterpret_tensor(buf98, (1, 128, 1, 1), (128, 1, 128, 128), 0); del buf98  # reuse
        buf100 = buf99; del buf99  # reuse
        assert_size_stride_grouped((arg120_1, arg119_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_24(buf100, buf92, buf88)
        del buf88
        del buf92
        buf101 = empty_strided_cpu((1, 128), (128, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_17, unsqueeze_5, h_22, add_5, input_33, input_34, input_35, input_36], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg120_1, reinterpret_tensor(buf100, (1, 128), (0, 1), 0), reinterpret_tensor(arg119_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf101)
        del arg119_1
        del arg120_1
        del buf100
        buf102 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        buf103 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        assert_size_stride_grouped((arg121_1, arg122_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf149 = buf101; del buf101  # reuse
        buf153 = reinterpret_tensor(buf155, (1, 128), (512, 1), 256)  # alias
        buf156 = reinterpret_tensor(buf158, (1, 128), (256, 1), 0)  # alias
        buf159 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        buf160 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        assert_size_stride_grouped((arg169_1, arg170_1), ((256, ), (256, )), ((1, ), (1, )), 'input')
        buf162 = empty_strided_cpu((1, 256), (256, 1), torch.float32)
        assert_size_stride_grouped((arg172_1, arg171_1), ((128, ), (128, 256)), ((1, ), (256, 1)), 'input')
        cpp_fused_bmm_cat_gelu_native_layer_norm_permute_stack_unsqueeze_view_25(buf149, arg121_1, arg122_1, buf145, buf155, buf158, arg169_1, arg170_1, buf102, buf103, buf153, buf156, buf159, buf160, buf162)
        del arg121_1
        del arg122_1
        del arg169_1
        del arg170_1
        del buf102
        del buf103
        del buf145
        del buf151
        del buf152
        del buf153
        del buf154
        del buf155
        del buf156
        del buf157
        del buf158
        del buf159
        del buf160
        buf163 = buf149; del buf149  # reuse
        # Topologically Sorted Source Nodes: [input_47, input_48], Original ATen: [aten.native_layer_norm, aten.t, aten.addmm]
        extern_kernels.addmm(arg172_1, buf162, reinterpret_tensor(arg171_1, (256, 128), (1, 256), 0), alpha=1, beta=1, out=buf163)
        del arg171_1
        del arg172_1
        del buf162
        buf164 = buf163; del buf163  # reuse
        assert_size_stride_grouped((arg174_1, arg173_1), ((10, ), (10, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused_gelu_26(buf164)
        buf165 = empty_strided_cpu((1, 10), (10, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_49, input_51], Original ATen: [aten.gelu, aten.t, aten.addmm]
        extern_kernels.addmm(arg174_1, buf164, reinterpret_tensor(arg173_1, (128, 10), (1, 128), 0), alpha=1, beta=1, out=buf165)
        del arg173_1
        del arg174_1
        return (buf165, buf18, buf21, buf144, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((1, 11, 400), (4400, 400, 1), device='cpu', dtype=torch.float32)
    arg1_1 = rand_strided((64, 11, 7), (77, 7, 1), device='cpu', dtype=torch.float32)
    arg2_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg3_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg4_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg5_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg6_1 = rand_strided((1, 382), (382, 1), device='cpu', dtype=torch.float32)
    arg7_1 = rand_strided((256, 382), (382, 1), device='cpu', dtype=torch.float32)
    arg8_1 = rand_strided((256, ), (1, ), device='cpu', dtype=torch.float32)
    arg9_1 = rand_strided((128, 256), (256, 1), device='cpu', dtype=torch.float32)
    arg10_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg11_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg12_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg13_1 = rand_strided((64, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg14_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg15_1 = rand_strided((4, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg16_1 = rand_strided((4, ), (1, ), device='cpu', dtype=torch.float32)
    arg17_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg18_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg19_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg20_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg21_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg22_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg23_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg24_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg25_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg26_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg27_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg28_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg29_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg30_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg31_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg32_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg33_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg34_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg35_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg36_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg37_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg38_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg39_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg40_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg41_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg42_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg43_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg44_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg45_1 = rand_strided((128, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg46_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg47_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg48_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg49_1 = rand_strided((96, 64, 5), (320, 5, 1), device='cpu', dtype=torch.float32)
    arg50_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg51_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg52_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg53_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg54_1 = rand_strided((96, 96, 5), (480, 5, 1), device='cpu', dtype=torch.float32)
    arg55_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg56_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg57_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg58_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg59_1 = rand_strided((12, 96), (96, 1), device='cpu', dtype=torch.float32)
    arg60_1 = rand_strided((12, ), (1, ), device='cpu', dtype=torch.float32)
    arg61_1 = rand_strided((96, 12), (12, 1), device='cpu', dtype=torch.float32)
    arg62_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg63_1 = rand_strided((96, 64, 1), (64, 1, 1), device='cpu', dtype=torch.float32)
    arg64_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg65_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg66_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg67_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg68_1 = rand_strided((96, 96, 5), (480, 5, 1), device='cpu', dtype=torch.float32)
    arg69_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg70_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg71_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg72_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg73_1 = rand_strided((96, 96, 5), (480, 5, 1), device='cpu', dtype=torch.float32)
    arg74_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg75_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg76_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg77_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg78_1 = rand_strided((12, 96), (96, 1), device='cpu', dtype=torch.float32)
    arg79_1 = rand_strided((12, ), (1, ), device='cpu', dtype=torch.float32)
    arg80_1 = rand_strided((96, 12), (12, 1), device='cpu', dtype=torch.float32)
    arg81_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg82_1 = rand_strided((128, 96), (96, 1), device='cpu', dtype=torch.float32)
    arg83_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg84_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg85_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg86_1 = rand_strided((128, 64, 3), (192, 3, 1), device='cpu', dtype=torch.float32)
    arg87_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg88_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg89_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg90_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg91_1 = rand_strided((128, 128, 3), (384, 3, 1), device='cpu', dtype=torch.float32)
    arg92_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg93_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg94_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg95_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg96_1 = rand_strided((16, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg97_1 = rand_strided((16, ), (1, ), device='cpu', dtype=torch.float32)
    arg98_1 = rand_strided((128, 16), (16, 1), device='cpu', dtype=torch.float32)
    arg99_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg100_1 = rand_strided((128, 64, 1), (64, 1, 1), device='cpu', dtype=torch.float32)
    arg101_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg102_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg103_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg104_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg105_1 = rand_strided((128, 128, 3), (384, 3, 1), device='cpu', dtype=torch.float32)
    arg106_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg107_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg108_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg109_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg110_1 = rand_strided((128, 128, 3), (384, 3, 1), device='cpu', dtype=torch.float32)
    arg111_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg112_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg113_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg114_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg115_1 = rand_strided((16, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg116_1 = rand_strided((16, ), (1, ), device='cpu', dtype=torch.float32)
    arg117_1 = rand_strided((128, 16), (16, 1), device='cpu', dtype=torch.float32)
    arg118_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg119_1 = rand_strided((128, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg120_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg121_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg122_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg123_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg124_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg125_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg126_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg127_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg128_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg129_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg130_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg131_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg132_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg133_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg134_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg135_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg136_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg137_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg138_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg139_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg140_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg141_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg142_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg143_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg144_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg145_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg146_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg147_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg148_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg149_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg150_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg151_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg152_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg153_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg154_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg155_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg156_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg157_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg158_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg159_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg160_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg161_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg162_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg163_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg164_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg165_1 = rand_strided((128, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg166_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg167_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg168_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg169_1 = rand_strided((256, ), (1, ), device='cpu', dtype=torch.float32)
    arg170_1 = rand_strided((256, ), (1, ), device='cpu', dtype=torch.float32)
    arg171_1 = rand_strided((128, 256), (256, 1), device='cpu', dtype=torch.float32)
    arg172_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg173_1 = rand_strided((10, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg174_1 = rand_strided((10, ), (1, ), device='cpu', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
