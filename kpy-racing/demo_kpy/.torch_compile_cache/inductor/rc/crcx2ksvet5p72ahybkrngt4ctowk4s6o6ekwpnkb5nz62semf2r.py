# AOT ID: ['7_inference']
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


cpp_fused_convolution_0 = async_compile.cpp_pybinding(['const float*', 'float*', 'const int64_t'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(const float* in_ptr0,
                       float* out_ptr0,
                       const int64_t ks0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(20L); x0+=static_cast<int64_t>(8L))
            {
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(400L); x1+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(16L) && x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                        {
                            alignas(std::max(std::size_t(8), alignof(float))) float tmp0[8*8];
                            transpose_mxn<float,static_cast<int64_t>(8),static_cast<int64_t>(8),false>(in_ptr0 + static_cast<int64_t>(x0 + ks0*x1), static_cast<int64_t>(ks0), tmp0, static_cast<int64_t>(8));
                            for (long x0_inner = 0; x0_inner < static_cast<int64_t>(8); x0_inner++)
                            {
                                auto tmp1 = at::vec::Vectorized<float>::loadu(tmp0 + static_cast<int64_t>(8L*x0_inner), static_cast<int64_t>(8));
                                tmp1.store(out_ptr0 + static_cast<int64_t>(x1 + 400L*x0 + 400L*x0_inner));
                            }
                        }
                        if(C10_UNLIKELY(x0 >= static_cast<int64_t>(16L) && x0 < static_cast<int64_t>(20L) && x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(400L)))
                        {
                            alignas(std::max(std::size_t(8), alignof(float))) float tmp0[8*8];
                            transpose_mxn<float,static_cast<int64_t>(8),static_cast<int64_t>(4L),false>(in_ptr0 + static_cast<int64_t>(x0 + ks0*x1), static_cast<int64_t>(ks0), tmp0, static_cast<int64_t>(8));
                            for (long x0_inner = 0; x0_inner < static_cast<int64_t>(4L); x0_inner++)
                            {
                                auto tmp1 = at::vec::Vectorized<float>::loadu(tmp0 + static_cast<int64_t>(8L*x0_inner), static_cast<int64_t>(8));
                                tmp1.store(out_ptr0 + static_cast<int64_t>(x1 + 400L*x0 + 400L*x0_inner));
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


cpp_fused__native_batch_norm_legit_no_training_gelu_1 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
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
                            tmp26.store(in_out_ptr0 + static_cast<int64_t>(x1 + 400L*x0));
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


cpp_fused__native_batch_norm_legit_no_training_add_gelu_2 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3,
                       const float* in_ptr4)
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
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(200L); x1+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(200L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x1 + 200L*x0), static_cast<int64_t>(8));
                            auto tmp1 = in_ptr0[static_cast<int64_t>(x0)];
                            auto tmp4 = in_ptr1[static_cast<int64_t>(x0)];
                            auto tmp10 = in_ptr2[static_cast<int64_t>(x0)];
                            auto tmp13 = in_ptr3[static_cast<int64_t>(x0)];
                            auto tmp27 = at::vec::Vectorized<float>::loadu(in_ptr4 + static_cast<int64_t>(x1 + 200L*x0), static_cast<int64_t>(8));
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
                            auto tmp28 = tmp26 + tmp27;
                            tmp28.store(in_out_ptr0 + static_cast<int64_t>(x1 + 200L*x0));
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


cpp_fused__native_batch_norm_legit_no_training__to_copy_add_avg_pool2d_bitwise_not_gelu_gt_max_pool2d_with_indices_squeeze_unsqueeze_3 = async_compile.cpp_pybinding(['float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const bool*', 'float*', 'bool*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0,
                       const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3,
                       const float* in_ptr4,
                       const bool* in_ptr5,
                       float* out_ptr0,
                       bool* out_ptr1)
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
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(200L); x1+=static_cast<int64_t>(8L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(200L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<int64_t>(x1 + 200L*x0), static_cast<int64_t>(8));
                            auto tmp1 = in_ptr0[static_cast<int64_t>(x0)];
                            auto tmp4 = in_ptr1[static_cast<int64_t>(x0)];
                            auto tmp10 = in_ptr2[static_cast<int64_t>(x0)];
                            auto tmp13 = in_ptr3[static_cast<int64_t>(x0)];
                            auto tmp27 = at::vec::Vectorized<float>::loadu(in_ptr4 + static_cast<int64_t>(x1 + 200L*x0), static_cast<int64_t>(8));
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
                            auto tmp28 = tmp26 + tmp27;
                            tmp28.store(in_out_ptr0 + static_cast<int64_t>(x1 + 200L*x0));
                        }
                    }
                }
            }
        }
        {
            #pragma omp for
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(6400L); x0+=static_cast<int64_t>(1L))
            {
                {
                    {
                        auto tmp0 = in_out_ptr0[static_cast<int64_t>(4L*x0)];
                        auto tmp1 = in_out_ptr0[static_cast<int64_t>(1L + 4L*x0)];
                        auto tmp3 = in_out_ptr0[static_cast<int64_t>(2L + 4L*x0)];
                        auto tmp5 = in_out_ptr0[static_cast<int64_t>(3L + 4L*x0)];
                        auto tmp2 = float(tmp0 + tmp1);
                        auto tmp4 = float(tmp2 + tmp3);
                        auto tmp6 = float(tmp4 + tmp5);
                        auto tmp7 = static_cast<float>(4.0);
                        auto tmp8 = tmp6 / tmp7;
                        out_ptr0[static_cast<int64_t>(x0)] = tmp8;
                    }
                }
            }
        }
        #pragma omp single
        {
            {
                #pragma GCC ivdep
                for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(50L); x0+=static_cast<int64_t>(1L))
                {
                    {
                        {
                            auto tmp0 = in_ptr5[static_cast<int64_t>(8L*x0)];
                            auto tmp3 = in_ptr5[static_cast<int64_t>(1L + 8L*x0)];
                            auto tmp7 = in_ptr5[static_cast<int64_t>(2L + 8L*x0)];
                            auto tmp11 = in_ptr5[static_cast<int64_t>(3L + 8L*x0)];
                            auto tmp15 = in_ptr5[static_cast<int64_t>(4L + 8L*x0)];
                            auto tmp19 = in_ptr5[static_cast<int64_t>(5L + 8L*x0)];
                            auto tmp23 = in_ptr5[static_cast<int64_t>(6L + 8L*x0)];
                            auto tmp27 = in_ptr5[static_cast<int64_t>(7L + 8L*x0)];
                            auto tmp1 = !tmp0;
                            auto tmp2 = c10::convert<float>(tmp1);
                            auto tmp4 = !tmp3;
                            auto tmp5 = c10::convert<float>(tmp4);
                            auto tmp6 = max_propagate_nan(tmp2, tmp5);
                            auto tmp8 = !tmp7;
                            auto tmp9 = c10::convert<float>(tmp8);
                            auto tmp10 = max_propagate_nan(tmp6, tmp9);
                            auto tmp12 = !tmp11;
                            auto tmp13 = c10::convert<float>(tmp12);
                            auto tmp14 = max_propagate_nan(tmp10, tmp13);
                            auto tmp16 = !tmp15;
                            auto tmp17 = c10::convert<float>(tmp16);
                            auto tmp18 = max_propagate_nan(tmp14, tmp17);
                            auto tmp20 = !tmp19;
                            auto tmp21 = c10::convert<float>(tmp20);
                            auto tmp22 = max_propagate_nan(tmp18, tmp21);
                            auto tmp24 = !tmp23;
                            auto tmp25 = c10::convert<float>(tmp24);
                            auto tmp26 = max_propagate_nan(tmp22, tmp25);
                            auto tmp28 = !tmp27;
                            auto tmp29 = c10::convert<float>(tmp28);
                            auto tmp30 = max_propagate_nan(tmp26, tmp29);
                            auto tmp31 = static_cast<float>(0.5);
                            auto tmp32 = tmp30 > tmp31;
                            out_ptr1[static_cast<int64_t>(x0)] = tmp32;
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1 = args
        args.clear()
        s59 = arg2_1
        assert_size_stride(arg3_1, (1, 20, 400), (1, 1, s59), 'input')
        buf0 = empty_strided_cpu((1, 20, 400), (8000, 400, 1), torch.float32)
        assert_size_stride_grouped((arg0_1, arg1_1), ((64, 20, 5), (64, )), ((100, 5, 1), (1, )), 'input')
        cpp_fused_convolution_0(arg3_1, buf0, s59)
        del arg3_1
        # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
        buf1 = extern_kernels.convolution(buf0, arg0_1, arg1_1, stride=(1,), padding=(2,), dilation=(1,), transposed=False, output_padding=(0,), groups=1)
        assert_tensor_metadata(buf1, (1, 64, 400), (25600, 400, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg0_1
        del arg1_1
        del buf0
        assert_size_stride_grouped((arg4_1, arg5_1, arg6_1, arg7_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf2 = buf1; del buf1  # reuse
        buf3 = buf2; del buf2  # reuse
        assert_size_stride_grouped((arg8_1, arg9_1), ((128, 64, 5), (128, )), ((320, 5, 1), (1, )), 'input')
        cpp_fused__native_batch_norm_legit_no_training_gelu_1(buf3, arg4_1, arg5_1, arg6_1, arg7_1)
        del arg4_1
        del arg5_1
        del arg6_1
        del arg7_1
        # Topologically Sorted Source Nodes: [input_3, conv1d_1], Original ATen: [aten.gelu, aten.convolution]
        buf4 = extern_kernels.convolution(buf3, arg8_1, arg9_1, stride=(2,), padding=(2,), dilation=(1,), transposed=False, output_padding=(0,), groups=1)
        assert_tensor_metadata(buf4, (1, 128, 200), (25600, 200, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg8_1
        del arg9_1
        assert_size_stride_grouped((arg14_1, arg15_1), ((128, 64, 1), (128, )), ((64, 1, 1), (1, )), 'input')
        # Topologically Sorted Source Nodes: [residual], Original ATen: [aten.convolution]
        buf6 = extern_kernels.convolution(buf3, arg14_1, arg15_1, stride=(2,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1)
        assert_tensor_metadata(buf6, (1, 128, 200), (25600, 200, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg14_1
        del arg15_1
        del buf3
        assert_size_stride_grouped((arg10_1, arg11_1, arg12_1, arg13_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf5 = buf4; del buf4  # reuse
        buf7 = buf5; del buf5  # reuse
        assert_size_stride_grouped((arg16_1, arg17_1), ((128, 128, 5), (128, )), ((640, 5, 1), (1, )), 'input')
        cpp_fused__native_batch_norm_legit_no_training_add_gelu_2(buf7, arg10_1, arg11_1, arg12_1, arg13_1, buf6)
        del arg10_1
        del arg11_1
        del arg12_1
        del arg13_1
        del buf6
        # Topologically Sorted Source Nodes: [conv1d_3], Original ATen: [aten.convolution]
        buf8 = extern_kernels.convolution(buf7, arg16_1, arg17_1, stride=(1,), padding=(4,), dilation=(2,), transposed=False, output_padding=(0,), groups=1)
        assert_tensor_metadata(buf8, (1, 128, 200), (25600, 200, 1), torch.float32, 'torch.ops.aten.convolution.default')
        del arg16_1
        del arg17_1
        assert_size_stride_grouped((arg18_1, arg19_1, arg20_1, arg21_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
        buf9 = buf8; del buf8  # reuse
        buf10 = buf9; del buf9  # reuse
        buf11 = empty_strided_cpu((1, 128, 1, 50), (6400, 50, 50, 1), torch.float32)
        assert_size_stride(arg22_1, (1, 400), (400, 1), 'input')
        buf12 = empty_strided_cpu((1, 50), (50, 1), torch.bool)
        cpp_fused__native_batch_norm_legit_no_training__to_copy_add_avg_pool2d_bitwise_not_gelu_gt_max_pool2d_with_indices_squeeze_unsqueeze_3(buf10, arg18_1, arg19_1, arg20_1, arg21_1, buf7, arg22_1, buf11, buf12)
        del arg18_1
        del arg19_1
        del arg20_1
        del arg21_1
        del arg22_1
        return (reinterpret_tensor(buf11, (1, 50, 128), (6400, 1, 50), 0), buf12, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((64, 20, 5), (100, 5, 1), device='cpu', dtype=torch.float32)
    arg1_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg2_1 = 20
    arg3_1 = rand_strided((1, 20, 400), (1, 1, 20), device='cpu', dtype=torch.float32)
    arg4_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg5_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg6_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg7_1 = rand_strided((64, ), (1, ), device='cpu', dtype=torch.float32)
    arg8_1 = rand_strided((128, 64, 5), (320, 5, 1), device='cpu', dtype=torch.float32)
    arg9_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg10_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg11_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg12_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg13_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg14_1 = rand_strided((128, 64, 1), (64, 1, 1), device='cpu', dtype=torch.float32)
    arg15_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg16_1 = rand_strided((128, 128, 5), (640, 5, 1), device='cpu', dtype=torch.float32)
    arg17_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg18_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg19_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg20_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg21_1 = rand_strided((128, ), (1, ), device='cpu', dtype=torch.float32)
    arg22_1 = rand_strided((1, 400), (400, 1), device='cpu', dtype=torch.bool)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
