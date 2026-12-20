# AOT ID: ['2_inference']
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1 = args
        args.clear()
        buf139 = empty_strided_cpu((1, 4), (4, 1), torch.float32)
        assert_size_stride_grouped((arg0_1, arg1_1), ((1, 11, 400), (64, 11, 7)), ((4400, 400, 1), (77, 7, 1)), 'input')
        cpp_fused_scatter_zeros_like_0(buf139)
        # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
        buf0 = extern_kernels.convolution(arg0_1, arg1_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf0, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg0_1
        del arg1_1
        assert_size_stride_grouped((arg2_1, arg3_1, arg4_1, arg5_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf1 = buf0; del buf0  # reuse
        buf2 = empty_strided_cpu((1, 64), (64, 1), torch.float32)
        buf5 = empty_strided_cpu((1, 128), (128, 1), torch.float32)
        buf3 = reinterpret_tensor(buf5, (1, 64), (128, 1), 64)  # alias
        buf4 = reinterpret_tensor(buf5, (1, 64), (128, 1), 0)  # alias
        assert_size_stride_grouped((arg7_1, arg6_1), ((64, ), (64, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_amax_mean_relu_1(buf1, arg2_1, arg3_1, arg4_1, arg5_1, buf2, buf3, buf4)
        del arg2_1
        del arg3_1
        del arg4_1
        del arg5_1
        del buf3
        del buf4
        buf6 = buf2; del buf2  # reuse
        # Topologically Sorted Source Nodes: [input_4], Original ATen: [aten.t, aten.addmm]
        extern_kernels.addmm(arg7_1, buf5, reinterpret_tensor(arg6_1, (128, 64), (1, 128), 0), alpha=1, beta=1, out=buf6)
        del arg6_1
        del arg7_1
        buf7 = buf6; del buf6  # reuse
        assert_size_stride_grouped((arg9_1, arg8_1), ((4, ), (4, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused_gelu_2(buf7)
        buf8 = empty_strided_cpu((1, 4), (4, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_5, input_7], Original ATen: [aten.gelu, aten.t, aten.addmm]
        extern_kernels.addmm(arg9_1, buf7, reinterpret_tensor(arg8_1, (64, 4), (1, 64), 0), alpha=1, beta=1, out=buf8)
        del arg8_1
        del arg9_1
        buf9 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        buf10 = buf8; del buf8  # reuse
        buf11 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        buf12 = buf10; del buf10  # reuse
        cpp_fused__softmax_3(buf12, buf9, buf11)
        # Topologically Sorted Source Nodes: [topk], Original ATen: [aten.topk]
        buf13 = torch.ops.aten.topk.default(buf12, 2, -1, True, True)
        buf14 = buf13[0]
        assert_tensor_metadata(buf14, (1, 2), (2, 1), torch.float32, 'torch.ops.aten.topk.default')
        assert_alignment(buf14, 16, 'torch.ops.aten.topk.default')
        buf15 = buf13[1]
        assert_tensor_metadata(buf15, (1, 2), (2, 1), torch.int64, 'torch.ops.aten.topk.default')
        assert_alignment(buf15, 16, 'torch.ops.aten.topk.default')
        del buf13
        buf137 = buf9; del buf9  # reuse
        buf138 = buf14; del buf14  # reuse
        assert_size_stride(arg10_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused_clamp_min_div_scatter_sum_zeros_like_4(buf138, buf15, buf137, buf139)
        # Topologically Sorted Source Nodes: [conv1d_1], Original ATen: [aten.convolution]
        buf16 = extern_kernels.convolution(buf1, arg10_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf16, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg10_1
        assert_size_stride_grouped((arg11_1, arg12_1, arg13_1, arg14_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf17 = buf16; del buf16  # reuse
        assert_size_stride(arg15_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_5(buf17, arg11_1, arg12_1, arg13_1, arg14_1)
        del arg11_1
        del arg12_1
        del arg13_1
        del arg14_1
        # Topologically Sorted Source Nodes: [batch_norm_1, h, conv1d_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf18 = extern_kernels.convolution(buf17, arg15_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf18, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg15_1
        del buf17
        assert_size_stride(arg116_1, (64, 64, 9), (576, 9, 1), 'input')
        # Topologically Sorted Source Nodes: [conv1d_15], Original ATen: [aten.convolution]
        buf99 = extern_kernels.convolution(buf1, arg116_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf99, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg116_1
        assert_size_stride_grouped((arg117_1, arg118_1, arg119_1, arg120_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf100 = buf99; del buf99  # reuse
        assert_size_stride(arg121_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_5(buf100, arg117_1, arg118_1, arg119_1, arg120_1)
        del arg117_1
        del arg118_1
        del arg119_1
        del arg120_1
        # Topologically Sorted Source Nodes: [batch_norm_15, h_24, conv1d_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf101 = extern_kernels.convolution(buf100, arg121_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf101, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg121_1
        del buf100
        assert_size_stride_grouped((arg16_1, arg17_1, arg18_1, arg19_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf19 = buf18; del buf18  # reuse
        buf20 = buf7; del buf7  # reuse
        buf21 = buf20; del buf20  # reuse
        assert_size_stride_grouped((arg21_1, arg20_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_6(buf19, buf21, arg16_1, arg17_1, arg18_1, arg19_1)
        del arg16_1
        del arg17_1
        del arg18_1
        del arg19_1
        buf22 = empty_strided_cpu((1, 8), (8, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s, linear_2], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg21_1, buf21, reinterpret_tensor(arg20_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf22)
        del arg20_1
        del arg21_1
        buf23 = buf22; del buf22  # reuse
        assert_size_stride_grouped((arg23_1, arg22_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_7(buf23)
        buf24 = buf21; del buf21  # reuse
        # Topologically Sorted Source Nodes: [s_1, linear_3], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg23_1, buf23, reinterpret_tensor(arg22_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf24)
        del arg22_1
        del arg23_1
        buf25 = buf24; del buf24  # reuse
        buf26 = buf19; del buf19  # reuse
        assert_size_stride_grouped((arg122_1, arg123_1, arg124_1, arg125_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf102 = buf101; del buf101  # reuse
        buf103 = empty_strided_cpu((1, 64), (64, 1), torch.float32)
        buf104 = buf103; del buf103  # reuse
        assert_size_stride_grouped((arg127_1, arg126_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_add_mean_mul_relu_sigmoid_unsqueeze_8(buf25, buf26, buf102, buf104, buf1, arg122_1, arg123_1, arg124_1, arg125_1)
        del arg122_1
        del arg123_1
        del arg124_1
        del arg125_1
        del buf25
        buf105 = buf23; del buf23  # reuse
        # Topologically Sorted Source Nodes: [s_18, linear_17], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg127_1, buf104, reinterpret_tensor(arg126_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf105)
        del arg126_1
        del arg127_1
        buf106 = buf105; del buf105  # reuse
        assert_size_stride_grouped((arg129_1, arg128_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_7(buf106)
        buf107 = buf104; del buf104  # reuse
        # Topologically Sorted Source Nodes: [s_19, linear_18], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg129_1, buf106, reinterpret_tensor(arg128_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf107)
        del arg128_1
        del arg129_1
        buf108 = buf107; del buf107  # reuse
        buf109 = buf102; del buf102  # reuse
        assert_size_stride(arg24_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused_add_mul_relu_sigmoid_unsqueeze_9(buf108, buf109, buf1)
        # Topologically Sorted Source Nodes: [conv1d_3], Original ATen: [aten.convolution]
        buf27 = extern_kernels.convolution(buf26, arg24_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf27, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg24_1
        assert_size_stride_grouped((arg25_1, arg26_1, arg27_1, arg28_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf28 = buf27; del buf27  # reuse
        assert_size_stride(arg29_1, (64, 64, 7), (448, 7, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_5(buf28, arg25_1, arg26_1, arg27_1, arg28_1)
        del arg25_1
        del arg26_1
        del arg27_1
        del arg28_1
        # Topologically Sorted Source Nodes: [batch_norm_3, h_4, conv1d_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf29 = extern_kernels.convolution(buf28, arg29_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf29, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg29_1
        del buf28
        assert_size_stride(arg130_1, (64, 64, 9), (576, 9, 1), 'input')
        # Topologically Sorted Source Nodes: [conv1d_17], Original ATen: [aten.convolution]
        buf110 = extern_kernels.convolution(buf109, arg130_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf110, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg130_1
        assert_size_stride_grouped((arg131_1, arg132_1, arg133_1, arg134_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf111 = buf110; del buf110  # reuse
        assert_size_stride(arg135_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_5(buf111, arg131_1, arg132_1, arg133_1, arg134_1)
        del arg131_1
        del arg132_1
        del arg133_1
        del arg134_1
        # Topologically Sorted Source Nodes: [batch_norm_17, h_28, conv1d_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf112 = extern_kernels.convolution(buf111, arg135_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf112, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg135_1
        del buf111
        assert_size_stride_grouped((arg30_1, arg31_1, arg32_1, arg33_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf30 = buf29; del buf29  # reuse
        buf31 = buf108; del buf108  # reuse
        buf32 = buf31; del buf31  # reuse
        assert_size_stride_grouped((arg35_1, arg34_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_6(buf30, buf32, arg30_1, arg31_1, arg32_1, arg33_1)
        del arg30_1
        del arg31_1
        del arg32_1
        del arg33_1
        buf33 = buf106; del buf106  # reuse
        # Topologically Sorted Source Nodes: [s_3, linear_4], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg35_1, buf32, reinterpret_tensor(arg34_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf33)
        del arg34_1
        del arg35_1
        buf34 = buf33; del buf33  # reuse
        assert_size_stride_grouped((arg37_1, arg36_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_7(buf34)
        buf35 = buf32; del buf32  # reuse
        # Topologically Sorted Source Nodes: [s_4, linear_5], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg37_1, buf34, reinterpret_tensor(arg36_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf35)
        del arg36_1
        del arg37_1
        buf36 = buf35; del buf35  # reuse
        buf37 = reinterpret_tensor(buf36, (1, 64, 1, 1), (64, 1, 64, 64), 0); del buf36  # reuse
        buf38 = buf37; del buf37  # reuse
        assert_size_stride_grouped((arg39_1, arg38_1), ((128, ), (128, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_10(buf38, buf30, buf26)
        del buf26
        del buf30
        buf39 = buf5; del buf5  # reuse
        # Topologically Sorted Source Nodes: [s_5, unsqueeze_1, h_6, add_1, input_9, input_10, input_11, input_12], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg39_1, reinterpret_tensor(buf38, (1, 64), (0, 1), 0), reinterpret_tensor(arg38_1, (64, 128), (1, 64), 0), alpha=1, beta=1, out=buf39)
        del arg38_1
        del arg39_1
        buf40 = buf137; del buf137  # reuse
        buf41 = buf11; del buf11  # reuse
        assert_size_stride_grouped((arg40_1, arg41_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf141 = buf39; del buf39  # reuse
        buf149 = empty_strided_cpu((1, 512), (512, 1), torch.float32)
        buf145 = reinterpret_tensor(buf149, (1, 128), (512, 1), 0)  # alias
        assert_size_stride_grouped((arg136_1, arg137_1, arg138_1, arg139_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf113 = buf112; del buf112  # reuse
        buf114 = reinterpret_tensor(buf38, (1, 64), (64, 1), 0); del buf38  # reuse
        buf115 = buf114; del buf114  # reuse
        assert_size_stride_grouped((arg141_1, arg140_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_gelu_mean_native_layer_norm_11(buf141, buf113, buf115, arg40_1, arg41_1, arg136_1, arg137_1, arg138_1, arg139_1, buf40, buf41, buf145)
        del arg136_1
        del arg137_1
        del arg138_1
        del arg139_1
        del arg40_1
        del arg41_1
        buf116 = buf34; del buf34  # reuse
        # Topologically Sorted Source Nodes: [s_21, linear_19], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg141_1, buf115, reinterpret_tensor(arg140_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf116)
        del arg140_1
        del arg141_1
        buf117 = buf116; del buf116  # reuse
        assert_size_stride_grouped((arg143_1, arg142_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_7(buf117)
        buf118 = buf115; del buf115  # reuse
        # Topologically Sorted Source Nodes: [s_22, linear_20], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg143_1, buf117, reinterpret_tensor(arg142_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf118)
        del arg142_1
        del arg143_1
        buf119 = buf118; del buf118  # reuse
        buf120 = buf113; del buf113  # reuse
        assert_size_stride(arg144_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused_add_mul_relu_sigmoid_unsqueeze_9(buf119, buf120, buf109)
        del buf109
        # Topologically Sorted Source Nodes: [conv1d_19], Original ATen: [aten.convolution]
        buf121 = extern_kernels.convolution(buf120, arg144_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf121, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg144_1
        assert_size_stride_grouped((arg145_1, arg146_1, arg147_1, arg148_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf122 = buf121; del buf121  # reuse
        assert_size_stride(arg149_1, (64, 64, 9), (576, 9, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_5(buf122, arg145_1, arg146_1, arg147_1, arg148_1)
        del arg145_1
        del arg146_1
        del arg147_1
        del arg148_1
        # Topologically Sorted Source Nodes: [batch_norm_19, h_32, conv1d_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf123 = extern_kernels.convolution(buf122, arg149_1, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf123, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg149_1
        del buf122
        assert_size_stride_grouped((arg150_1, arg151_1, arg152_1, arg153_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf124 = buf123; del buf123  # reuse
        buf125 = buf119; del buf119  # reuse
        buf126 = buf125; del buf125  # reuse
        assert_size_stride_grouped((arg155_1, arg154_1), ((8, ), (8, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_6(buf124, buf126, arg150_1, arg151_1, arg152_1, arg153_1)
        del arg150_1
        del arg151_1
        del arg152_1
        del arg153_1
        buf127 = buf117; del buf117  # reuse
        # Topologically Sorted Source Nodes: [s_24, linear_21], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg155_1, buf126, reinterpret_tensor(arg154_1, (64, 8), (1, 64), 0), alpha=1, beta=1, out=buf127)
        del arg154_1
        del arg155_1
        buf128 = buf127; del buf127  # reuse
        assert_size_stride_grouped((arg157_1, arg156_1), ((64, ), (64, 8)), ((1, ), (8, 1)), 'input')
        cpp_fused_relu_7(buf128)
        buf129 = buf126; del buf126  # reuse
        # Topologically Sorted Source Nodes: [s_25, linear_22], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg157_1, buf128, reinterpret_tensor(arg156_1, (8, 64), (1, 8), 0), alpha=1, beta=1, out=buf129)
        del arg156_1
        del arg157_1
        del buf128
        buf130 = buf129; del buf129  # reuse
        buf131 = reinterpret_tensor(buf130, (1, 64, 1, 1), (64, 1, 64, 64), 0); del buf130  # reuse
        buf132 = buf131; del buf131  # reuse
        assert_size_stride_grouped((arg159_1, arg158_1), ((128, ), (128, 64)), ((1, ), (64, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_10(buf132, buf124, buf120)
        del buf120
        del buf124
        buf133 = buf141; del buf141  # reuse
        # Topologically Sorted Source Nodes: [s_26, unsqueeze_8, h_34, add_8, input_35, input_36, input_37, input_38], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg159_1, reinterpret_tensor(buf132, (1, 64), (0, 1), 0), reinterpret_tensor(arg158_1, (64, 128), (1, 64), 0), alpha=1, beta=1, out=buf133)
        del arg158_1
        del arg159_1
        del buf132
        buf134 = buf41; del buf41  # reuse
        buf135 = buf40; del buf40  # reuse
        assert_size_stride_grouped((arg160_1, arg161_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf144 = buf133; del buf133  # reuse
        buf148 = reinterpret_tensor(buf149, (1, 128), (512, 1), 384)  # alias
        assert_size_stride(arg42_1, (96, 64, 5), (320, 5, 1), 'input')
        cpp_fused_gelu_native_layer_norm_12(buf144, arg160_1, arg161_1, buf134, buf135, buf148)
        del arg160_1
        del arg161_1
        # Topologically Sorted Source Nodes: [conv1d_5], Original ATen: [aten.convolution]
        buf43 = extern_kernels.convolution(buf1, arg42_1, stride=(1,), padding=(2,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf43, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg42_1
        assert_size_stride_grouped((arg43_1, arg44_1, arg45_1, arg46_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf44 = buf43; del buf43  # reuse
        assert_size_stride(arg47_1, (96, 96, 5), (480, 5, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_13(buf44, arg43_1, arg44_1, arg45_1, arg46_1)
        del arg43_1
        del arg44_1
        del arg45_1
        del arg46_1
        # Topologically Sorted Source Nodes: [batch_norm_5, h_8, conv1d_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf45 = extern_kernels.convolution(buf44, arg47_1, stride=(1,), padding=(2,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf45, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg47_1
        del buf44
        assert_size_stride_grouped((arg48_1, arg49_1, arg50_1, arg51_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf46 = buf45; del buf45  # reuse
        buf47 = empty_strided_cpu((1, 96), (96, 1), torch.float32)
        buf48 = buf47; del buf47  # reuse
        assert_size_stride_grouped((arg53_1, arg52_1), ((12, ), (12, 96)), ((1, ), (96, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_14(buf46, buf48, arg48_1, arg49_1, arg50_1, arg51_1)
        del arg48_1
        del arg49_1
        del arg50_1
        del arg51_1
        buf49 = empty_strided_cpu((1, 12), (12, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_6, linear_7], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg53_1, buf48, reinterpret_tensor(arg52_1, (96, 12), (1, 96), 0), alpha=1, beta=1, out=buf49)
        del arg52_1
        del arg53_1
        buf50 = buf49; del buf49  # reuse
        assert_size_stride_grouped((arg55_1, arg54_1), ((96, ), (96, 12)), ((1, ), (12, 1)), 'input')
        cpp_fused_relu_15(buf50)
        buf51 = buf48; del buf48  # reuse
        # Topologically Sorted Source Nodes: [s_7, linear_8], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg55_1, buf50, reinterpret_tensor(arg54_1, (12, 96), (1, 12), 0), alpha=1, beta=1, out=buf51)
        del arg54_1
        del arg55_1
        assert_size_stride(arg56_1, (96, 64, 1), (64, 1, 1), 'input')
        # Topologically Sorted Source Nodes: [input_15], Original ATen: [aten.convolution]
        buf53 = extern_kernels.convolution(buf1, arg56_1, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf53, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg56_1
        assert_size_stride_grouped((arg57_1, arg58_1, arg59_1, arg60_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf52 = buf51; del buf51  # reuse
        buf54 = buf46; del buf46  # reuse
        assert_size_stride(arg61_1, (96, 96, 5), (480, 5, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_add_mul_relu_sigmoid_unsqueeze_16(buf52, buf54, buf53, arg57_1, arg58_1, arg59_1, arg60_1)
        del arg57_1
        del arg58_1
        del arg59_1
        del arg60_1
        del buf53
        # Topologically Sorted Source Nodes: [conv1d_8], Original ATen: [aten.convolution]
        buf55 = extern_kernels.convolution(buf54, arg61_1, stride=(1,), padding=(4,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf55, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg61_1
        assert_size_stride_grouped((arg62_1, arg63_1, arg64_1, arg65_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf56 = buf55; del buf55  # reuse
        assert_size_stride(arg66_1, (96, 96, 5), (480, 5, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_13(buf56, arg62_1, arg63_1, arg64_1, arg65_1)
        del arg62_1
        del arg63_1
        del arg64_1
        del arg65_1
        # Topologically Sorted Source Nodes: [batch_norm_8, h_12, conv1d_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf57 = extern_kernels.convolution(buf56, arg66_1, stride=(1,), padding=(4,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf57, (1, 96, 400), (38400, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg66_1
        del buf56
        assert_size_stride_grouped((arg67_1, arg68_1, arg69_1, arg70_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf58 = buf57; del buf57  # reuse
        buf59 = buf52; del buf52  # reuse
        buf60 = buf59; del buf59  # reuse
        assert_size_stride_grouped((arg72_1, arg71_1), ((12, ), (12, 96)), ((1, ), (96, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_14(buf58, buf60, arg67_1, arg68_1, arg69_1, arg70_1)
        del arg67_1
        del arg68_1
        del arg69_1
        del arg70_1
        buf61 = buf50; del buf50  # reuse
        # Topologically Sorted Source Nodes: [s_9, linear_9], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg72_1, buf60, reinterpret_tensor(arg71_1, (96, 12), (1, 96), 0), alpha=1, beta=1, out=buf61)
        del arg71_1
        del arg72_1
        buf62 = buf61; del buf61  # reuse
        assert_size_stride_grouped((arg74_1, arg73_1), ((96, ), (96, 12)), ((1, ), (12, 1)), 'input')
        cpp_fused_relu_15(buf62)
        buf63 = buf60; del buf60  # reuse
        # Topologically Sorted Source Nodes: [s_10, linear_10], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg74_1, buf62, reinterpret_tensor(arg73_1, (12, 96), (1, 12), 0), alpha=1, beta=1, out=buf63)
        del arg73_1
        del arg74_1
        del buf62
        buf64 = buf63; del buf63  # reuse
        buf65 = reinterpret_tensor(buf64, (1, 96, 1, 1), (96, 1, 96, 96), 0); del buf64  # reuse
        buf66 = buf65; del buf65  # reuse
        assert_size_stride_grouped((arg76_1, arg75_1), ((128, ), (128, 96)), ((1, ), (96, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_17(buf66, buf58, buf54)
        del buf54
        del buf58
        buf67 = buf144; del buf144  # reuse
        # Topologically Sorted Source Nodes: [s_11, unsqueeze_3, h_14, add_3, input_18, input_19, input_20, input_21], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg76_1, reinterpret_tensor(buf66, (1, 96), (0, 1), 0), reinterpret_tensor(arg75_1, (96, 128), (1, 96), 0), alpha=1, beta=1, out=buf67)
        del arg75_1
        del arg76_1
        del buf66
        buf68 = buf135; del buf135  # reuse
        buf69 = buf134; del buf134  # reuse
        assert_size_stride_grouped((arg77_1, arg78_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf142 = buf67; del buf67  # reuse
        buf146 = reinterpret_tensor(buf149, (1, 128), (512, 1), 128)  # alias
        assert_size_stride(arg79_1, (128, 64, 3), (192, 3, 1), 'input')
        cpp_fused_gelu_native_layer_norm_12(buf142, arg77_1, arg78_1, buf68, buf69, buf146)
        del arg77_1
        del arg78_1
        del buf68
        del buf69
        # Topologically Sorted Source Nodes: [conv1d_10], Original ATen: [aten.convolution]
        buf71 = extern_kernels.convolution(buf1, arg79_1, stride=(1,), padding=(1,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf71, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg79_1
        assert_size_stride_grouped((arg80_1, arg81_1, arg82_1, arg83_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf72 = buf71; del buf71  # reuse
        assert_size_stride(arg84_1, (128, 128, 3), (384, 3, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_18(buf72, arg80_1, arg81_1, arg82_1, arg83_1)
        del arg80_1
        del arg81_1
        del arg82_1
        del arg83_1
        # Topologically Sorted Source Nodes: [batch_norm_10, h_16, conv1d_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf73 = extern_kernels.convolution(buf72, arg84_1, stride=(1,), padding=(1,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf73, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg84_1
        del buf72
        assert_size_stride_grouped((arg85_1, arg86_1, arg87_1, arg88_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf74 = buf73; del buf73  # reuse
        buf75 = buf142; del buf142  # reuse
        buf76 = buf75; del buf75  # reuse
        assert_size_stride_grouped((arg90_1, arg89_1), ((16, ), (16, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_19(buf74, buf76, arg85_1, arg86_1, arg87_1, arg88_1)
        del arg85_1
        del arg86_1
        del arg87_1
        del arg88_1
        buf77 = empty_strided_cpu((1, 16), (16, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_12, linear_12], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg90_1, buf76, reinterpret_tensor(arg89_1, (128, 16), (1, 128), 0), alpha=1, beta=1, out=buf77)
        del arg89_1
        del arg90_1
        buf78 = buf77; del buf77  # reuse
        assert_size_stride_grouped((arg92_1, arg91_1), ((128, ), (128, 16)), ((1, ), (16, 1)), 'input')
        cpp_fused_relu_20(buf78)
        buf79 = buf76; del buf76  # reuse
        # Topologically Sorted Source Nodes: [s_13, linear_13], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg92_1, buf78, reinterpret_tensor(arg91_1, (16, 128), (1, 16), 0), alpha=1, beta=1, out=buf79)
        del arg91_1
        del arg92_1
        del buf78
        assert_size_stride(arg93_1, (128, 64, 1), (64, 1, 1), 'input')
        # Topologically Sorted Source Nodes: [input_24], Original ATen: [aten.convolution]
        buf81 = extern_kernels.convolution(buf1, arg93_1, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf81, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg93_1
        del buf1
        assert_size_stride_grouped((arg94_1, arg95_1, arg96_1, arg97_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf80 = buf79; del buf79  # reuse
        buf82 = buf74; del buf74  # reuse
        assert_size_stride(arg98_1, (128, 128, 3), (384, 3, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_add_mul_relu_sigmoid_unsqueeze_21(buf80, buf82, buf81, arg94_1, arg95_1, arg96_1, arg97_1)
        del arg94_1
        del arg95_1
        del arg96_1
        del arg97_1
        del buf81
        # Topologically Sorted Source Nodes: [conv1d_13], Original ATen: [aten.convolution]
        buf83 = extern_kernels.convolution(buf82, arg98_1, stride=(1,), padding=(2,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf83, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg98_1
        assert_size_stride_grouped((arg99_1, arg100_1, arg101_1, arg102_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf84 = buf83; del buf83  # reuse
        assert_size_stride(arg103_1, (128, 128, 3), (384, 3, 1), 'input')
        cpp_fused__native_batch_norm_legit_no_training_relu_18(buf84, arg99_1, arg100_1, arg101_1, arg102_1)
        del arg100_1
        del arg101_1
        del arg102_1
        del arg99_1
        # Topologically Sorted Source Nodes: [batch_norm_13, h_20, conv1d_14], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        buf85 = extern_kernels.convolution(buf84, arg103_1, stride=(1,), padding=(2,), dilation=(2,), transposed=False, output_padding=(0,), groups=1, bias=None)
        assert_tensor_metadata(buf85, (1, 128, 400), (51200, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg103_1
        del buf84
        assert_size_stride_grouped((arg104_1, arg105_1, arg106_1, arg107_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf86 = buf85; del buf85  # reuse
        buf87 = buf80; del buf80  # reuse
        buf88 = buf87; del buf87  # reuse
        assert_size_stride_grouped((arg109_1, arg108_1), ((16, ), (16, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused__native_batch_norm_legit_no_training_mean_19(buf86, buf88, arg104_1, arg105_1, arg106_1, arg107_1)
        del arg104_1
        del arg105_1
        del arg106_1
        del arg107_1
        buf89 = empty_strided_cpu((1, 16), (16, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_15, linear_14], Original ATen: [aten.mean, aten.t, aten.addmm]
        extern_kernels.addmm(arg109_1, buf88, reinterpret_tensor(arg108_1, (128, 16), (1, 128), 0), alpha=1, beta=1, out=buf89)
        del arg108_1
        del arg109_1
        buf90 = buf89; del buf89  # reuse
        assert_size_stride_grouped((arg111_1, arg110_1), ((128, ), (128, 16)), ((1, ), (16, 1)), 'input')
        cpp_fused_relu_20(buf90)
        buf91 = buf88; del buf88  # reuse
        # Topologically Sorted Source Nodes: [s_16, linear_15], Original ATen: [aten.relu, aten.t, aten.addmm]
        extern_kernels.addmm(arg111_1, buf90, reinterpret_tensor(arg110_1, (16, 128), (1, 16), 0), alpha=1, beta=1, out=buf91)
        del arg110_1
        del arg111_1
        del buf90
        buf92 = buf91; del buf91  # reuse
        buf93 = reinterpret_tensor(buf92, (1, 128, 1, 1), (128, 1, 128, 128), 0); del buf92  # reuse
        buf94 = buf93; del buf93  # reuse
        assert_size_stride_grouped((arg113_1, arg112_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused_add_mean_mul_relu_sigmoid_unsqueeze_22(buf94, buf86, buf82)
        del buf82
        del buf86
        buf95 = empty_strided_cpu((1, 128), (128, 1), torch.float32)
        # Topologically Sorted Source Nodes: [s_17, unsqueeze_5, h_22, add_5, input_27, input_28, input_29, input_30], Original ATen: [aten.sigmoid, aten.unsqueeze, aten.mul, aten.add, aten.relu, aten.mean, aten.squeeze, aten.view, aten.t, aten.addmm]
        extern_kernels.addmm(arg113_1, reinterpret_tensor(buf94, (1, 128), (0, 1), 0), reinterpret_tensor(arg112_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf95)
        del arg112_1
        del arg113_1
        buf96 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        buf97 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        assert_size_stride_grouped((arg114_1, arg115_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf143 = buf95; del buf95  # reuse
        buf147 = reinterpret_tensor(buf149, (1, 128), (512, 1), 256)  # alias
        buf150 = reinterpret_tensor(buf94, (1, 1, 128), (128, 128, 1), 0); del buf94  # reuse
        buf151 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        buf152 = empty_strided_cpu((1, 1), (1, 1), torch.float32)
        assert_size_stride_grouped((arg162_1, arg163_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
        buf154 = reinterpret_tensor(buf150, (1, 128), (128, 1), 0); del buf150  # reuse
        assert_size_stride_grouped((arg165_1, arg164_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused_bmm_gelu_native_layer_norm_permute_stack_unsqueeze_view_23(buf143, buf154, arg114_1, arg115_1, buf139, buf149, arg162_1, arg163_1, buf96, buf97, buf147, buf151, buf152)
        del arg114_1
        del arg115_1
        del arg162_1
        del arg163_1
        del buf139
        del buf145
        del buf146
        del buf147
        del buf148
        del buf149
        del buf151
        del buf152
        del buf96
        del buf97
        buf155 = buf143; del buf143  # reuse
        # Topologically Sorted Source Nodes: [fused, stacked, input_41, input_42], Original ATen: [aten.unsqueeze, aten.permute, aten.view, aten.stack, aten.bmm, aten.native_layer_norm, aten.t, aten.addmm]
        extern_kernels.addmm(arg165_1, buf154, reinterpret_tensor(arg164_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf155)
        del arg164_1
        del arg165_1
        del buf154
        buf156 = buf155; del buf155  # reuse
        assert_size_stride_grouped((arg167_1, arg166_1), ((10, ), (10, 128)), ((1, ), (128, 1)), 'input')
        cpp_fused_gelu_24(buf156)
        buf157 = empty_strided_cpu((1, 10), (10, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_43, input_45], Original ATen: [aten.gelu, aten.t, aten.addmm]
        extern_kernels.addmm(arg167_1, buf156, reinterpret_tensor(arg166_1, (128, 10), (1, 128), 0), alpha=1, beta=1, out=buf157)
        del arg166_1
        del arg167_1
        return (buf157, buf12, buf15, buf138, )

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
    arg6_1 = rand_strided((64, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg7_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg8_1 = rand_strided((4, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg9_1 = rand_strided((4, ), (1, ), device='cpu', dtype=torch.float32)
    arg10_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg11_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg12_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg13_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg14_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg15_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg16_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg17_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg18_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg19_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg20_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg21_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg22_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg23_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg24_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg25_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg26_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg27_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg28_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg29_1 = rand_strided((64, 64, 7), (448, 7, 1), device='cpu', dtype=torch.float32)
    arg30_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg31_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg32_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg33_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg34_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg35_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg36_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg37_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg38_1 = rand_strided((128, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg39_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg40_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg41_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg42_1 = rand_strided((96, 64, 5), (320, 5, 1), device='cpu', dtype=torch.float32)
    arg43_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg44_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg45_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg46_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg47_1 = rand_strided((96, 96, 5), (480, 5, 1), device='cpu', dtype=torch.float32)
    arg48_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg49_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg50_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg51_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg52_1 = rand_strided((12, 96), (96, 1), device='cpu', dtype=torch.float32)
    arg53_1 = rand_strided((12, ), (1, ), device='cpu', dtype=torch.float32)
    arg54_1 = rand_strided((96, 12), (12, 1), device='cpu', dtype=torch.float32)
    arg55_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg56_1 = rand_strided((96, 64, 1), (64, 1, 1), device='cpu', dtype=torch.float32)
    arg57_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg58_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg59_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg60_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg61_1 = rand_strided((96, 96, 5), (480, 5, 1), device='cpu', dtype=torch.float32)
    arg62_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg63_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg64_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg65_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg66_1 = rand_strided((96, 96, 5), (480, 5, 1), device='cpu', dtype=torch.float32)
    arg67_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg68_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg69_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg70_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg71_1 = rand_strided((12, 96), (96, 1), device='cpu', dtype=torch.float32)
    arg72_1 = rand_strided((12, ), (1, ), device='cpu', dtype=torch.float32)
    arg73_1 = rand_strided((96, 12), (12, 1), device='cpu', dtype=torch.float32)
    arg74_1 = rand_strided((96, ), (1, ), device='cpu', dtype=torch.float32)
    arg75_1 = rand_strided((128, 96), (96, 1), device='cpu', dtype=torch.float32)
    arg76_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg77_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg78_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg79_1 = rand_strided((128, 64, 3), (192, 3, 1), device='cpu', dtype=torch.float32)
    arg80_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg81_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg82_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg83_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg84_1 = rand_strided((128, 128, 3), (384, 3, 1), device='cpu', dtype=torch.float32)
    arg85_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg86_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg87_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg88_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg89_1 = rand_strided((16, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg90_1 = rand_strided((16, ), (1, ), device='cpu', dtype=torch.float32)
    arg91_1 = rand_strided((128, 16), (16, 1), device='cpu', dtype=torch.float32)
    arg92_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg93_1 = rand_strided((128, 64, 1), (64, 1, 1), device='cpu', dtype=torch.float32)
    arg94_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg95_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg96_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg97_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg98_1 = rand_strided((128, 128, 3), (384, 3, 1), device='cpu', dtype=torch.float32)
    arg99_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg100_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg101_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg102_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg103_1 = rand_strided((128, 128, 3), (384, 3, 1), device='cpu', dtype=torch.float32)
    arg104_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg105_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg106_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg107_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg108_1 = rand_strided((16, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg109_1 = rand_strided((16, ), (1, ), device='cpu', dtype=torch.float32)
    arg110_1 = rand_strided((128, 16), (16, 1), device='cpu', dtype=torch.float32)
    arg111_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg112_1 = rand_strided((128, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg113_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg114_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg115_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg116_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg117_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg118_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg119_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg120_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg121_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg122_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg123_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg124_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg125_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg126_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg127_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg128_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg129_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg130_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg131_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg132_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg133_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg134_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg135_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg136_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg137_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg138_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg139_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg140_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg141_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg142_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg143_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg144_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg145_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg146_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg147_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg148_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg149_1 = rand_strided((64, 64, 9), (576, 9, 1), device='cpu', dtype=torch.float32)
    arg150_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg151_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg152_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg153_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg154_1 = rand_strided((8, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg155_1 = rand_strided((8, ), (1, ), device='cpu', dtype=torch.float32)
    arg156_1 = rand_strided((64, 8), (8, 1), device='cpu', dtype=torch.float32)
    arg157_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg158_1 = rand_strided((128, 64), (64, 1), device='cpu', dtype=torch.float32)
    arg159_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg160_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg161_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg162_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg163_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg164_1 = rand_strided((128, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg165_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg166_1 = rand_strided((10, 128), (128, 1), device='cpu', dtype=torch.float32)
    arg167_1 = rand_strided((10, ), (1, ), device='cpu', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
