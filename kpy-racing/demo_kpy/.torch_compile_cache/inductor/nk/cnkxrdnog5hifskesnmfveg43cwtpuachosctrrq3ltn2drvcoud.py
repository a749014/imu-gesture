# AOT ID: ['8_inference']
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


cpp_fused_convolution_scatter_zeros_like_0 = async_compile.cpp_pybinding(['const float*', 'float*', 'float*', 'const int64_t'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(const float* in_ptr0,
                       float* out_ptr0,
                       float* out_ptr1,
                       const int64_t ks0)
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
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(11L); x0+=static_cast<int64_t>(8L))
            {
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(8L) && x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                        {
                            alignas(std::max(std::size_t(8), alignof(float))) float tmp0[8*8];
                            transpose_mxn<float,static_cast<int64_t>(8),static_cast<int64_t>(8),false>(in_ptr0 + static_cast<int64_t>(x0 + ks0*x1), static_cast<int64_t>(ks0), tmp0, static_cast<int64_t>(8));
                            for (long x0_inner = 0; x0_inner < static_cast<int64_t>(8); x0_inner++)
                            {
                                auto tmp1 = at::vec::Vectorized<float>::loadu(tmp0 + static_cast<int64_t>(8L*x0_inner), static_cast<int64_t>(8));
                                tmp1.store(out_ptr1 + static_cast<int64_t>(x1 + 400L*x0 + 400L*x0_inner));
                            }
                        }
                        if(C10_UNLIKELY(x0 >= static_cast<int64_t>(8L) && x0 < static_cast<int64_t>(11L) && x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                        {
                            alignas(std::max(std::size_t(8), alignof(float))) float tmp0[8*8];
                            transpose_mxn<float,static_cast<int64_t>(8),static_cast<int64_t>(3L),false>(in_ptr0 + static_cast<int64_t>(x0 + ks0*x1), static_cast<int64_t>(ks0), tmp0, static_cast<int64_t>(8));
                            for (long x0_inner = 0; x0_inner < static_cast<int64_t>(3L); x0_inner++)
                            {
                                auto tmp1 = at::vec::Vectorized<float>::loadu(tmp0 + static_cast<int64_t>(8L*x0_inner), static_cast<int64_t>(8));
                                tmp1.store(out_ptr1 + static_cast<int64_t>(x1 + 400L*x0 + 400L*x0_inner));
                            }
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


cpp_fused__native_batch_norm_legit_no_training_amax_mean_relu_1 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*', 'float*', 'float*', 'float*'], r'''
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


cpp_fused_gelu_2 = async_compile.cpp_pybinding(['float*'], r'''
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


cpp_fused__softmax_3 = async_compile.cpp_pybinding(['float*', 'float*', 'float*'], r'''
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


cpp_fused_clamp_min_div_scatter_sum_zeros_like_4 = async_compile.cpp_pybinding(['float*', 'const int64_t*', 'float*', 'float*'], r'''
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


cpp_fused__native_batch_norm_legit_no_training_relu_5 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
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


cpp_fused__native_batch_norm_legit_no_training_mean_6 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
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


cpp_fused_relu_7 = async_compile.cpp_pybinding(['float*'], r'''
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


cpp_fused__native_batch_norm_legit_no_training_add_mean_mul_relu_sigmoid_unsqueeze_8 = async_compile.cpp_pybinding(['float*', 'float*', 'float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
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


cpp_fused_add_mul_relu_sigmoid_unsqueeze_9 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*'], r'''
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


cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_10 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*'], r'''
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


cpp_fused__native_batch_norm_legit_no_training_gelu_mean_native_layer_norm_11 = async_compile.cpp_pybinding(['float*', 'float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'float*', 'float*', 'float*'], r'''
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


cpp_fused_gelu_native_layer_norm_12 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'float*', 'float*', 'float*'], r'''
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


cpp_fused__native_batch_norm_legit_no_training_relu_13 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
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


cpp_fused__native_batch_norm_legit_no_training_mean_14 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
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


cpp_fused_relu_15 = async_compile.cpp_pybinding(['float*'], r'''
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


cpp_fused__native_batch_norm_legit_no_training_add_mul_relu_sigmoid_unsqueeze_16 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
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


cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_17 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*'], r'''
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


cpp_fused__native_batch_norm_legit_no_training_relu_18 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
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


cpp_fused__native_batch_norm_legit_no_training_mean_19 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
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


cpp_fused_relu_20 = async_compile.cpp_pybinding(['float*'], r'''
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


cpp_fused__native_batch_norm_legit_no_training_add_mul_relu_sigmoid_unsqueeze_21 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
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


cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_22 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*'], r'''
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


cpp_fused_bmm_gelu_native_layer_norm_permute_stack_unsqueeze_view_23 = async_compile.cpp_pybinding(['float*', 'float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'float*', 'float*', 'float*', 'float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       float* in_out_ptr1,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3,
                       const float* in_ptr4,
                       const float* in_ptr5,
                       const float* in_ptr6,
                       float* out_ptr0,
                       float* out_ptr1,
                       float* out_ptr2,
                       float* out_ptr4,
                       float* out_ptr5)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    auto in_ptr0 = in_out_ptr0;
    auto out_ptr3 = in_out_ptr1;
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
                        tmp_acc0_vec = welford_combine(tmp_acc0_vec, tmp18, &welford_helper0);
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
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(8L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(128L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(out_ptr3 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp1 = out_ptr4[static_cast<int64_t>(0L)];
                    auto tmp4 = out_ptr5[static_cast<int64_t>(0L)];
                    auto tmp12 = at::vec::Vectorized<float>::loadu(in_ptr5 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
                    auto tmp14 = at::vec::Vectorized<float>::loadu(in_ptr6 + static_cast<int64_t>(x0), static_cast<int64_t>(8));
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
                    tmp15.store(in_out_ptr1 + static_cast<int64_t>(x0));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


cpp_fused_gelu_24 = async_compile.cpp_pybinding(['float*'], r'''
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1 = args
        args.clear()
        s59 = arg0_1
        buf140 = empty_strided_cpu((1, 4), (4, 1), torch.float32)
        assert_size_stride(arg1_1, (1, 11, 400), (0, 1, s59), 'input')
        buf0 = empty_strided_cpu((1, 11, 400), (4400, 400, 1), torch.float32)
        assert_size_stride(arg2_1, (64, 11, 7), (77, 7, 1), 'input')
        cpp_fused_convolution_scatter_zeros_like_0(arg1_1, buf140, buf0, s59)
        del arg1_1
        # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
        buf1 = extern_kernels.convolution(buf0, arg2_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf1, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg2_1
        del buf0
        assert_size_stride_grouped((arg3_1, arg4_1, arg5_1, arg6_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf2 = buf1; del buf1  # reuse
        buf3 = empty_strided_cpu((1, 64), (64, 1), torch.float32)
        buf6 = empty_strided_cpu((1, 128), (128, 1), torch.float32)
        buf4 = reinterpret_tensor(buf6, (1, 64), (128, 1), 64)  # alias
        buf5 = reinterpret_tensor(buf6, (1, 64), (128, 1), 0)  # alias
        assert_size_stride_grouped((arg8_1, arg7_1), ((64, ), (64, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_amax_mean_relu_1(buf2, arg3_1, arg4_1, arg5_1, arg6_1, buf3, buf4, buf5)
        del arg3_1
        del arg4_1
        del arg5_1
        del arg6_1
        del buf4
        del buf5
        buf7 = buf3; del buf3  # reuse
        # Topologically Sorted Source Nodes: [input_4], Original ATen: [aten.t, aten.addmm]
        extern_kernels.addmm(arg8_1, buf6, reinterpret_tensor(arg7_1, (128, 64), (1, 128), 0), alpha=1, beta=1, out=buf7)
        del arg7_1
        del arg8_1
        buf8 = buf7; del buf7  # reuse
        assert_size_stride_grouped((arg10_1, arg9_1), ((4, ), (4, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused_gelu_2(buf8)
        buf9 = empty_strided_cpu((1, 4), (4, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_5, input_7], Original ATen: [aten.gelu, aten.t, aten.addmm]
        extern_kernels.addmm(arg10_1, buf8, reinterpret_tensor(arg9_1, (64, 4), (1, 64), 0), alpha=1, beta=1, out=buf9)
        del arg10_1
        del arg9_1
        buf10 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        buf11 = buf9; del buf9  # reuse
        buf12 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        buf13 = buf11; del buf11  # reuse
        cpp_fused__softmax_3(buf13, buf10, buf12)
        # Topologically Sorted Source Nodes: [topk], Original ATen: [aten.topk]
        buf14 = torch.ops.aten.topk.default(buf13, 2, -1, True, True)
        buf15 = buf14[0]
        assert_tensor_metadata(buf15, (1, 2), (2, 1), torch.float32, 'torch.ops.aten.topk.default')
        assert_alignment(buf15, 16, 'torch.ops.aten.topk.default')
        buf16 = buf14[1]
        assert_tensor_metadata(buf16, (1, 2), (2, 1), torch.int64, 'torch.ops.aten.topk.default')
        assert_alignment(buf16, 16, 'torch.ops.aten.topk.default')
        del buf14
        buf138 = buf12; del buf12  # reuse
        buf139 = buf15; del buf15  # reuse
        assert_size_stride(arg11_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused_clamp_min_div_scatter_sum_zeros_like_4(buf139, buf16, buf138, buf140)
        # Topologically Sorted Source Nodes: [conv1d_1], Original ATen: [aten.convolution]
        buf17 = extern_kernels.convolution(buf2, arg11_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf17, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg11_1
        assert_size_stride_grouped((arg12_1, arg13_1, arg14_1, arg15_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf18 = buf17; del buf17  # reuse
        assert_size_stride(arg16_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_5(buf18, arg12_1, arg13_1, arg14_1, arg15_1)
        del arg12_1
        del arg13_1
        del arg14_1
        del arg15_1
        # Topologically Sorted Source Nodes: [batch_norm_1, h, conv1d_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf19 = extern_kernels.convolution(buf18, arg16_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf19, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg16_1
        del buf18
        assert_size_stride(arg117_1, (64, 64, 9), (576, 9, 1), 'input')
        # Topologically Sorted Source Nodes: [conv1d_15], Original ATen: [aten.convolution]
        buf100 = extern_kernels.convolution(buf2, arg117_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf100, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg117_1
        assert_size_stride_grouped((arg118_1, arg119_1, arg120_1, arg121_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf101 = buf100; del buf100  # reuse
        assert_size_stride(arg122_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_5(buf101, arg118_1, arg119_1, arg120_1, arg121_1)
        del arg118_1
        del arg119_1
        del arg120_1
        del arg121_1
        # Topologically Sorted Source Nodes: [batch_norm_15, h_24, conv1d_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf102 = extern_kernels.convolution(buf101, arg122_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf102, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg122_1
        del buf101
        assert_size_stride_grouped((arg17_1, arg18_1, arg19_1, arg20_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf20 = buf19; del buf19  # reuse
        buf21 = buf8; del buf8  # reuse
        buf22 = buf21; del buf21  # reuse
        assert_size_stride_grouped((arg22_1, arg21_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_6(buf20, buf22, arg17_1, arg18_1, arg19_1, arg20_1)
        del arg17_1
        del arg18_1
        del arg19_1
        del arg20_1
        buf23 = empty_strided_cpu((1, 8), (8, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s, linear_2], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg22_1, buf22, reinterpret_tensor(arg21_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf23)
        del arg21_1
        del arg22_1
        buf24 = buf23; del buf23  # reuse
        assert_size_stride_grouped((arg24_1, arg23_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_7(buf24)
        buf25 = buf22; del buf22  # reuse
        # Topologically Sorted Source Nodes: [s_1, linear_3], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg24_1, buf24, reinterpret_tensor(arg23_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf25)
        del arg23_1
        del arg24_1
        buf26 = buf25; del buf25  # reuse
        buf27 = buf20; del buf20  # reuse
        assert_size_stride_grouped((arg123_1, arg124_1, arg125_1, arg126_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf103 = buf102; del buf102  # reuse
        buf104 = empty_strided_cpu((1, 64), (64, 1), torch.float32)
        buf105 = buf104; del buf104  # reuse
        assert_size_stride_grouped((arg128_1, arg127_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_add_mean_mul_relu_sigmoid_unsqueeze_8(buf26, buf27, buf103, buf105, buf2, arg123_1, arg124_1, arg125_1, arg126_1)
        del arg123_1
        del arg124_1
        del arg125_1
        del arg126_1
        del buf26
        buf106 = buf24; del buf24  # reuse
        # Topologically Sorted Source Nodes: [s_18, linear_17], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg128_1, buf105, reinterpret_tensor(arg127_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf106)
        del arg127_1
        del arg128_1
        buf107 = buf106; del buf106  # reuse
        assert_size_stride_grouped((arg130_1, arg129_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_7(buf107)
        buf108 = buf105; del buf105  # reuse
        # Topologically Sorted Source Nodes: [s_19, linear_18], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg130_1, buf107, reinterpret_tensor(arg129_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf108)
        del arg129_1
        del arg130_1
        buf109 = buf108; del buf108  # reuse
        buf110 = buf103; del buf103  # reuse
        assert_size_stride(arg25_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused_add_mul_relu_sigmoid_unsqueeze_9(buf109, buf110, buf2)
        # Topologically Sorted Source Nodes: [conv1d_3], Original ATen: [aten.convolution]
        buf28 = extern_kernels.convolution(buf27, arg25_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf28, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg25_1
        assert_size_stride_grouped((arg26_1, arg27_1, arg28_1, arg29_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf29 = buf28; del buf28  # reuse
        assert_size_stride(arg30_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_5(buf29, arg26_1, arg27_1, arg28_1, arg29_1)
        del arg26_1
        del arg27_1
        del arg28_1
        del arg29_1
        # Topologically Sorted Source Nodes: [batch_norm_3, h_4, conv1d_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf30 = extern_kernels.convolution(buf29, arg30_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf30, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg30_1
        del buf29
        assert_size_stride(arg131_1, (64, 64, 9), (576, 9, 1), 'input')
        # Topologically Sorted Source Nodes: [conv1d_17], Original ATen: [aten.convolution]
        buf111 = extern_kernels.convolution(buf110, arg131_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf111, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg131_1
        assert_size_stride_grouped((arg132_1, arg133_1, arg134_1, arg135_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf112 = buf111; del buf111  # reuse
        assert_size_stride(arg136_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_5(buf112, arg132_1, arg133_1, arg134_1, arg135_1)
        del arg132_1
        del arg133_1
        del arg134_1
        del arg135_1
        # Topologically Sorted Source Nodes: [batch_norm_17, h_28, conv1d_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf113 = extern_kernels.convolution(buf112, arg136_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf113, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg136_1
        del buf112
        assert_size_stride_grouped((arg31_1, arg32_1, arg33_1, arg34_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf31 = buf30; del buf30  # reuse
        buf32 = buf109; del buf109  # reuse
        buf33 = buf32; del buf32  # reuse
        assert_size_stride_grouped((arg36_1, arg35_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_6(buf31, buf33, arg31_1, arg32_1, arg33_1, arg34_1)
        del arg31_1
        del arg32_1
        del arg33_1
        del arg34_1
        buf34 = buf107; del buf107  # reuse
        # Topologically Sorted Source Nodes: [s_3, linear_4], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg36_1, buf33, reinterpret_tensor(arg35_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf34)
        del arg35_1
        del arg36_1
        buf35 = buf34; del buf34  # reuse
        assert_size_stride_grouped((arg38_1, arg37_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_7(buf35)
        buf36 = buf33; del buf33  # reuse
        # Topologically Sorted Source Nodes: [s_4, linear_5], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg38_1, buf35, reinterpret_tensor(arg37_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf36)
        del arg37_1
        del arg38_1
        buf37 = buf36; del buf36  # reuse
        buf38 = reinterpret_tensor(buf37, (1, 64, 1, 1), (64, 1, 64, 64), 0); del buf37  # reuse
        buf39 = buf38; del buf38  # reuse
        assert_size_stride_grouped((arg40_1, arg39_1), ((128, ), (128, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_10(buf39, buf31, buf27)
        del buf27
        del buf31
        buf40 = buf6; del buf6  # reuse
        # Topologically Sorted Source Nodes: [s_5, unsqueeze_1, h_6, add_1, input_9, input_10, input_11, input_12], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf39, (1, 64), (0, 1), 0), reinterpret_tensor(arg39_1, (64, 128), (1, 64), 0), alpha=1, beta=1, out=buf40)
        del arg39_1
        del arg40_1
        buf41 = buf138; del buf138  # reuse
        buf42 = buf10; del buf10  # reuse
        assert_size_stride_grouped((arg41_1, arg42_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf142 = buf40; del buf40  # reuse
        buf150 = empty_strided_cpu((1, 512), (512, 1), torch.float32)
        buf146 = reinterpret_tensor(buf150, (1, 128), (512, 1), 0)  # alias
        assert_size_stride_grouped((arg137_1, arg138_1, arg139_1, arg140_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf114 = buf113; del buf113  # reuse
        buf115 = reinterpret_tensor(buf39, (1, 64), (64, 1), 0); del buf39  # reuse
        buf116 = buf115; del buf115  # reuse
        assert_size_stride_grouped((arg142_1, arg141_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_gelu_mean_native_layer_norm_11(buf142, buf114, buf116, arg41_1, arg42_1, arg137_1, arg138_1, arg139_1, arg140_1, buf41, buf42, buf146)
        del arg137_1
        del arg138_1
        del arg139_1
        del arg140_1
        del arg41_1
        del arg42_1
        buf117 = buf35; del buf35  # reuse
        # Topologically Sorted Source Nodes: [s_21, linear_19], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg142_1, buf116, reinterpret_tensor(arg141_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf117)
        del arg141_1
        del arg142_1
        buf118 = buf117; del buf117  # reuse
        assert_size_stride_grouped((arg144_1, arg143_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_7(buf118)
        buf119 = buf116; del buf116  # reuse
        # Topologically Sorted Source Nodes: [s_22, linear_20], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg144_1, buf118, reinterpret_tensor(arg143_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf119)
        del arg143_1
        del arg144_1
        buf120 = buf119; del buf119  # reuse
        buf121 = buf114; del buf114  # reuse
        assert_size_stride(arg145_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused_add_mul_relu_sigmoid_unsqueeze_9(buf120, buf121, buf110)
        del buf110
        # Topologically Sorted Source Nodes: [conv1d_19], Original ATen: [aten.convolution]
        buf122 = extern_kernels.convolution(buf121, arg145_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf122, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg145_1
        assert_size_stride_grouped((arg146_1, arg147_1, arg148_1, arg149_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf123 = buf122; del buf122  # reuse
        assert_size_stride(arg150_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_5(buf123, arg146_1, arg147_1, arg148_1, arg149_1)
        del arg146_1
        del arg147_1
        del arg148_1
        del arg149_1
        # Topologically Sorted Source Nodes: [batch_norm_19, h_32, conv1d_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf124 = extern_kernels.convolution(buf123, arg150_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf124, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg150_1
        del buf123
        assert_size_stride_grouped((arg151_1, arg152_1, arg153_1, arg154_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf125 = buf124; del buf124  # reuse
        buf126 = buf120; del buf120  # reuse
        buf127 = buf126; del buf126  # reuse
        assert_size_stride_grouped((arg156_1, arg155_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_6(buf125, buf127, arg151_1, arg152_1, arg153_1, arg154_1)
        del arg151_1
        del arg152_1
        del arg153_1
        del arg154_1
        buf128 = buf118; del buf118  # reuse
        # Topologically Sorted Source Nodes: [s_24, linear_21], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg156_1, buf127, reinterpret_tensor(arg155_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf128)
        del arg155_1
        del arg156_1
        buf129 = buf128; del buf128  # reuse
        assert_size_stride_grouped((arg158_1, arg157_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_7(buf129)
        buf130 = buf127; del buf127  # reuse
        # Topologically Sorted Source Nodes: [s_25, linear_22], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg158_1, buf129, reinterpret_tensor(arg157_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf130)
        del arg157_1
        del arg158_1
        del buf129
        buf131 = buf130; del buf130  # reuse
        buf132 = reinterpret_tensor(buf131, (1, 64, 1, 1), (64, 1, 64, 64), 0); del buf131  # reuse
        buf133 = buf132; del buf132  # reuse
        assert_size_stride_grouped((arg160_1, arg159_1), ((128, ), (128, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_10(buf133, buf125, buf121)
        del buf121
        del buf125
        buf134 = buf142; del buf142  # reuse
        # Topologically Sorted Source Nodes: [s_26, unsqueeze_8, h_34, add_8, input_35, input_36, input_37, input_38], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg160_1, reinterpret_tensor(buf133, (1, 64), (0, 1), 0), reinterpret_tensor(arg159_1, (64, 128), (1, 64), 0), alpha=1, beta=1, out=buf134)
        del arg159_1
        del arg160_1
        del buf133
        buf135 = buf42; del buf42  # reuse
        buf136 = buf41; del buf41  # reuse
        assert_size_stride_grouped((arg161_1, arg162_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf145 = buf134; del buf134  # reuse
        buf149 = reinterpret_tensor(buf150, (1, 128), (512, 1), 384)  # alias
        assert_size_stride(arg43_1, (96, 64, 5), (320, 5, 1), 'input')
        cpp_fused_gelu_native_layer_norm_12(buf145, arg161_1, arg162_1, buf135, buf136, buf149)
        del arg161_1
        del arg162_1
        # Topologically Sorted Source Nodes: [conv1d_5], Original ATen: [aten.convolution]
        buf44 = extern_kernels.convolution(buf2, arg43_1, stride=(1,), padding=(2,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf44, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg43_1
        assert_size_stride_grouped((arg44_1, arg45_1, arg46_1, arg47_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf45 = buf44; del buf44  # reuse
        assert_size_stride(arg48_1, (96, 96, 5), (480, 5, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_13(buf45, arg44_1, arg45_1, arg46_1, arg47_1)
        del arg44_1
        del arg45_1
        del arg46_1
        del arg47_1
        # Topologically Sorted Source Nodes: [batch_norm_5, h_8, conv1d_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf46 = extern_kernels.convolution(buf45, arg48_1, stride=(1,), padding=(2,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf46, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg48_1
        del buf45
        assert_size_stride_grouped((arg49_1, arg50_1, arg51_1, arg52_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf47 = buf46; del buf46  # reuse
        buf48 = empty_strided_cpu((1, 96), (96, 1), torch.float32)
        buf49 = buf48; del buf48  # reuse
        assert_size_stride_grouped((arg54_1, arg53_1), ((12, ), (12, 96)), ((1, ), (96, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_14(buf47, buf49, arg49_1, arg50_1, arg51_1, arg52_1)
        del arg49_1
        del arg50_1
        del arg51_1
        del arg52_1
        buf50 = empty_strided_cpu((1, 12), (12, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_6, linear_7], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg54_1, buf49, reinterpret_tensor(arg53_1, (96, 12), (1, 96), 0), alpha=1, beta=1, out=buf50)
        del arg53_1
        del arg54_1
        buf51 = buf50; del buf50  # reuse
        assert_size_stride_grouped((arg56_1, arg55_1), ((96, ), (96, 12)), ((1, ), (12, 1)), 'input')
        cpp_fused_relu_15(buf51)
        buf52 = buf49; del buf49  # reuse
        # Topologically Sorted Source Nodes: [s_7, linear_8], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg56_1, buf51, reinterpret_tensor(arg55_1, (12, 96), (1, 12), 0), alpha=1, beta=1, out=buf52)
        del arg55_1
        del arg56_1
        assert_size_stride(arg57_1, (96, 64, 1), (64, 1, 1), 'input')
        # Topologically Sorted Source Nodes: [input_15], Original ATen: [aten.convolution]
        buf54 = extern_kernels.convolution(buf2, arg57_1, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf54, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg57_1
        assert_size_stride_grouped((arg58_1, arg59_1, arg60_1, arg61_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf53 = buf52; del buf52  # reuse
        buf55 = buf47; del buf47  # reuse
        assert_size_stride(arg62_1, (96, 96, 5), (480, 5, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_add_mul_relu_sigmoid_unsqueeze_16(buf53, buf55, buf54, arg58_1, arg59_1, arg60_1, arg61_1)
        del arg58_1
        del arg59_1
        del arg60_1
        del arg61_1
        del buf54
        # Topologically Sorted Source Nodes: [conv1d_8], Original ATen: [aten.convolution]
        buf56 = extern_kernels.convolution(buf55, arg62_1, stride=(1,), padding=(4,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf56, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg62_1
        assert_size_stride_grouped((arg63_1, arg64_1, arg65_1, arg66_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf57 = buf56; del buf56  # reuse
        assert_size_stride(arg67_1, (96, 96, 5), (480, 5, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_13(buf57, arg63_1, arg64_1, arg65_1, arg66_1)
        del arg63_1
        del arg64_1
        del arg65_1
        del arg66_1
        # Topologically Sorted Source Nodes: [batch_norm_8, h_12, conv1d_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf58 = extern_kernels.convolution(buf57, arg67_1, stride=(1,), padding=(4,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf58, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg67_1
        del buf57
        assert_size_stride_grouped((arg68_1, arg69_1, arg70_1, arg71_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf59 = buf58; del buf58  # reuse
        buf60 = buf53; del buf53  # reuse
        buf61 = buf60; del buf60  # reuse
        assert_size_stride_grouped((arg73_1, arg72_1), ((12, ), (12, 96)), ((1, ), (96, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_14(buf59, buf61, arg68_1, arg69_1, arg70_1, arg71_1)
        del arg68_1
        del arg69_1
        del arg70_1
        del arg71_1
        buf62 = buf51; del buf51  # reuse
        # Topologically Sorted Source Nodes: [s_9, linear_9], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg73_1, buf61, reinterpret_tensor(arg72_1, (96, 12), (1, 96), 0), alpha=1, beta=1, out=buf62)
        del arg72_1
        del arg73_1
        buf63 = buf62; del buf62  # reuse
        assert_size_stride_grouped((arg75_1, arg74_1), ((96, ), (96, 12)), ((1, ), (12, 1)), 'input')
        cpp_fused_relu_15(buf63)
        buf64 = buf61; del buf61  # reuse
        # Topologically Sorted Source Nodes: [s_10, linear_10], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg75_1, buf63, reinterpret_tensor(arg74_1, (12, 96), (1, 12), 0), alpha=1, beta=1, out=buf64)
        del arg74_1
        del arg75_1
        del buf63
        buf65 = buf64; del buf64  # reuse
        buf66 = reinterpret_tensor(buf65, (1, 96, 1, 1), (96, 1, 96, 96), 0); del buf65  # reuse
        buf67 = buf66; del buf66  # reuse
        assert_size_stride_grouped((arg77_1, arg76_1), ((128, ), (128, 96)), ((1, ), (96, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_17(buf67, buf59, buf55)
        del buf55
        del buf59
        buf68 = buf145; del buf145  # reuse
        # Topologically Sorted Source Nodes: [s_11, unsqueeze_3, h_14, add_3, input_18, input_19, input_20, input_21], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg77_1, reinterpret_tensor(buf67, (1, 96), (0, 1), 0), reinterpret_tensor(arg76_1, (96, 128), (1, 96), 0), alpha=1, beta=1, out=buf68)
        del arg76_1
        del arg77_1
        del buf67
        buf69 = buf136; del buf136  # reuse
        buf70 = buf135; del buf135  # reuse
        assert_size_stride_grouped((arg78_1, arg79_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf143 = buf68; del buf68  # reuse
        buf147 = reinterpret_tensor(buf150, (1, 128), (512, 1), 128)  # alias
        assert_size_stride(arg80_1, (128, 64, 3), (192, 3, 1), 'input')
        cpp_fused_gelu_native_layer_norm_12(buf143, arg78_1, arg79_1, buf69, buf70, buf147)
        del arg78_1
        del arg79_1
        del buf69
        del buf70
        # Topologically Sorted Source Nodes: [conv1d_10], Original ATen: [aten.convolution]
        buf72 = extern_kernels.convolution(buf2, arg80_1, stride=(1,), padding=(1,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf72, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg80_1
        assert_size_stride_grouped((arg81_1, arg82_1, arg83_1, arg84_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf73 = buf72; del buf72  # reuse
        assert_size_stride(arg85_1, (128, 128, 3), (384, 3, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_18(buf73, arg81_1, arg82_1, arg83_1, arg84_1)
        del arg81_1
        del arg82_1
        del arg83_1
        del arg84_1
        # Topologically Sorted Source Nodes: [batch_norm_10, h_16, conv1d_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf74 = extern_kernels.convolution(buf73, arg85_1, stride=(1,), padding=(1,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf74, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg85_1
        del buf73
        assert_size_stride_grouped((arg86_1, arg87_1, arg88_1, arg89_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf75 = buf74; del buf74  # reuse
        buf76 = buf143; del buf143  # reuse
        buf77 = buf76; del buf76  # reuse
        assert_size_stride_grouped((arg91_1, arg90_1), ((16, ), (16, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_19(buf75, buf77, arg86_1, arg87_1, arg88_1, arg89_1)
        del arg86_1
        del arg87_1
        del arg88_1
        del arg89_1
        buf78 = empty_strided_cpu((1, 16), (16, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_12, linear_12], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg91_1, buf77, reinterpret_tensor(arg90_1, (128, 16), (1, 128), 0), alpha=1, beta=1, out=buf78)
        del arg90_1
        del arg91_1
        buf79 = buf78; del buf78  # reuse
        assert_size_stride_grouped((arg93_1, arg92_1), ((128, ), (128, 16)), ((1, ), (16, 1)), 'input')
        cpp_fused_relu_20(buf79)
        buf80 = buf77; del buf77  # reuse
        # Topologically Sorted Source Nodes: [s_13, linear_13], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg93_1, buf79, reinterpret_tensor(arg92_1, (16, 128), (1, 16), 0), alpha=1, beta=1, out=buf80)
        del arg92_1
        del arg93_1
        del buf79
        assert_size_stride(arg94_1, (128, 64, 1), (64, 1, 1), 'input')
        # Topologically Sorted Source Nodes: [input_24], Original ATen: [aten.convolution]
        buf82 = extern_kernels.convolution(buf2, arg94_1, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf82, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg94_1
        del buf2
        assert_size_stride_grouped((arg95_1, arg96_1, arg97_1, arg98_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf81 = buf80; del buf80  # reuse
        buf83 = buf75; del buf75  # reuse
        assert_size_stride(arg99_1, (128, 128, 3), (384, 3, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_add_mul_relu_sigmoid_unsqueeze_21(buf81, buf83, buf82, arg95_1, arg96_1, arg97_1, arg98_1)
        del arg95_1
        del arg96_1
        del arg97_1
        del arg98_1
        del buf82
        # Topologically Sorted Source Nodes: [conv1d_13], Original ATen: [aten.convolution]
        buf84 = extern_kernels.convolution(buf83, arg99_1, stride=(1,), padding=(2,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf84, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg99_1
        assert_size_stride_grouped((arg100_1, arg101_1, arg102_1, arg103_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf85 = buf84; del buf84  # reuse
        assert_size_stride(arg104_1, (128, 128, 3), (384, 3, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_18(buf85, arg100_1, arg101_1, arg102_1, arg103_1)
        del arg100_1
        del arg101_1
        del arg102_1
        del arg103_1
        # Topologically Sorted Source Nodes: [batch_norm_13, h_20, conv1d_14], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf86 = extern_kernels.convolution(buf85, arg104_1, stride=(1,), padding=(2,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf86, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg104_1
        del buf85
        assert_size_stride_grouped((arg105_1, arg106_1, arg107_1, arg108_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf87 = buf86; del buf86  # reuse
        buf88 = buf81; del buf81  # reuse
        buf89 = buf88; del buf88  # reuse
        assert_size_stride_grouped((arg110_1, arg109_1), ((16, ), (16, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_19(buf87, buf89, arg105_1, arg106_1, arg107_1, arg108_1)
        del arg105_1
        del arg106_1
        del arg107_1
        del arg108_1
        buf90 = empty_strided_cpu((1, 16), (16, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_15, linear_14], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg110_1, buf89, reinterpret_tensor(arg109_1, (128, 16), (1, 128), 0), alpha=1, beta=1, out=buf90)
        del arg109_1
        del arg110_1
        buf91 = buf90; del buf90  # reuse
        assert_size_stride_grouped((arg112_1, arg111_1), ((128, ), (128, 16)), ((1, ), (16, 1)), 'input')
        cpp_fused_relu_20(buf91)
        buf92 = buf89; del buf89  # reuse
        # Topologically Sorted Source Nodes: [s_16, linear_15], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg112_1, buf91, reinterpret_tensor(arg111_1, (16, 128), (1, 16), 0), alpha=1, beta=1, out=buf92)
        del arg111_1
        del arg112_1
        del buf91
        buf93 = buf92; del buf92  # reuse
        buf94 = reinterpret_tensor(buf93, (1, 128, 1, 1), (128, 1, 128, 128), 0); del buf93  # reuse
        buf95 = buf94; del buf94  # reuse
        assert_size_stride_grouped((arg114_1, arg113_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_22(buf95, buf87, buf83)
        del buf83
        del buf87
        buf96 = empty_strided_cpu((1, 128), (128, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_17, unsqueeze_5, h_22, add_5, input_27, input_28, input_29, input_30], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg114_1, reinterpret_tensor(buf95, (1, 128), (0, 1), 0), reinterpret_tensor(arg113_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf96)
        del arg113_1
        del arg114_1
        buf97 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        buf98 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        assert_size_stride_grouped((arg115_1, arg116_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf144 = buf96; del buf96  # reuse
        buf148 = reinterpret_tensor(buf150, (1, 128), (512, 1), 256)  # alias
        buf151 = reinterpret_tensor(buf95, (1, 1, 128), (128, 128, 1), 0); del buf95  # reuse
        buf152 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        buf153 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        assert_size_stride_grouped((arg163_1, arg164_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf155 = reinterpret_tensor(buf151, (1, 128), (128, 1), 0); del buf151  # reuse
        assert_size_stride_grouped((arg166_1, arg165_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused_bmm_gelu_native_layer_norm_permute_stack_unsqueeze_view_23(buf144, buf155, arg115_1, arg116_1, buf140, buf150, arg163_1, arg164_1, buf97, buf98, buf148, buf152, buf153)
        del arg115_1
        del arg116_1
        del arg163_1
        del arg164_1
        del buf140
        del buf146
        del buf147
        del buf148
        del buf149
        del buf150
        del buf152
        del buf153
        del buf97
        del buf98
        buf156 = buf144; del buf144  # reuse
        # Topologically Sorted Source Nodes: [fused, stacked, input_41, input_42], Original ATen: [aten.unsqueeze, aten.permute, aten.view, aten.stack, aten.bmm, aten.native_layer_norm, aten.t, aten.addmm]
        extern_kernels.addmm(arg166_1, buf155, reinterpret_tensor(arg165_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf156)
        del arg165_1
        del arg166_1
        del buf155
        buf157 = buf156; del buf156  # reuse
        assert_size_stride_grouped((arg168_1, arg167_1), ((10, ), (10, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused_gelu_24(buf157)
        buf158 = empty_strided_cpu((1, 10), (10, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_43, input_45], Original ATen: [aten.gelu, aten.t, aten.addmm]
        extern_kernels.addmm(arg168_1, buf157, reinterpret_tensor(arg167_1, (128, 10), (1, 128), 0), alpha=1, beta=1, out=buf158)
        del arg167_1
        del arg168_1
        return (buf158, buf13, buf16, buf139, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = 11
    arg1_1 = rand_strided((1, 11, 400), (0, 1, 11), device='cpu', dtype=torch.float32)
    arg2_1 = rand_strided((64, 11, 7), (77, 7, 1), device='cpu', dtype=torch.float32)
    arg3_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg4_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg5_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg6_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg7_1 = rand_strided((64, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg8_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg9_1 = rand_strided((4, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg10_1 = rand_strided((4, ), (1, ), device='cpu', dtype=torch.float32)
    arg11_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg12_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg13_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg14_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg15_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg16_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg17_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg18_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg19_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg20_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg21_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg22_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg23_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg24_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg25_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg26_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg27_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg28_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg29_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg30_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg31_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg32_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg33_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg34_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg35_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg36_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg37_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg38_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg39_1 = rand_strided((128, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg40_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg41_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg42_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg43_1 = rand_strided((96, 64, 5), (320, 5, 1), device='cpu', dtype=torch.float32)
    arg44_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg45_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg46_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg47_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg48_1 = rand_strided((96, 96, 5), (480, 5, 1), device='cpu', dtype=torch.float32)
    arg49_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg50_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg51_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg52_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg53_1 = rand_strided((12, 96), (96, 1), device='cpu', dtype=torch.float32)
    arg54_1 = rand_strided((12, ), (1, ), device='cpu', dtype=torch.float32)
    arg55_1 = rand_strided((96, 12), (12, 1), device='cpu', dtype=torch.float32)
    arg56_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg57_1 = rand_strided((96, 64, 1), (64, 1, 1), device='cpu', dtype=torch.float32)
    arg58_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg59_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg60_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg61_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg62_1 = rand_strided((96, 96, 5), (480, 5, 1), device='cpu', dtype=torch.float32)
    arg63_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg64_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg65_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg66_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg67_1 = rand_strided((96, 96, 5), (480, 5, 1), device='cpu', dtype=torch.float32)
    arg68_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg69_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg70_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg71_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg72_1 = rand_strided((12, 96), (96, 1), device='cpu', dtype=torch.float32)
    arg73_1 = rand_strided((12, ), (1, ), device='cpu', dtype=torch.float32)
    arg74_1 = rand_strided((96, 12), (12, 1), device='cpu', dtype=torch.float32)
    arg75_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg76_1 = rand_strided((128, 96), (96, 1), device='cpu', dtype=torch.float32)
    arg77_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg78_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg79_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg80_1 = rand_strided((128, 64, 3), (192, 3, 1), device='cpu', dtype=torch.float32)
    arg81_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg82_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg83_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg84_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg85_1 = rand_strided((128, 128, 3), (384, 3, 1), device='cpu', dtype=torch.float32)
    arg86_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg87_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg88_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg89_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg90_1 = rand_strided((16, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg91_1 = rand_strided((16, ), (1, ), device='cpu', dtype=torch.float32)
    arg92_1 = rand_strided((128, 16), (16, 1), device='cpu', dtype=torch.float32)
    arg93_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg94_1 = rand_strided((128, 64, 1), (64, 1, 1), device='cpu', dtype=torch.float32)
    arg95_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg96_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg97_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg98_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg99_1 = rand_strided((128, 128, 3), (384, 3, 1), device='cpu', dtype=torch.float32)
    arg100_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg101_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg102_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg103_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg104_1 = rand_strided((128, 128, 3), (384, 3, 1), device='cpu', dtype=torch.float32)
    arg105_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg106_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg107_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg108_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg109_1 = rand_strided((16, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg110_1 = rand_strided((16, ), (1, ), device='cpu', dtype=torch.float32)
    arg111_1 = rand_strided((128, 16), (16, 1), device='cpu', dtype=torch.float32)
    arg112_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg113_1 = rand_strided((128, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg114_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg115_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg116_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg117_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg118_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg119_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg120_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg121_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg122_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg123_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg124_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg125_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg126_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg127_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg128_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg129_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg130_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg131_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg132_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg133_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg134_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg135_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg136_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg137_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg138_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg139_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg140_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg141_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg142_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg143_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg144_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg145_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg146_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg147_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg148_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg149_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg150_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg151_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg152_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg153_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg154_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg155_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg156_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg157_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg158_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg159_1 = rand_strided((128, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg160_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg161_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg162_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg163_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg164_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg165_1 = rand_strided((128, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg166_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg167_1 = rand_strided((10, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg168_1 = rand_strided((10, ), (1, ), device='cpu', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
