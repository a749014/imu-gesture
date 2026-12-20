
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

// Python bindings to call kernel():
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <sstream>
#include <cstdlib>
#include <cerrno>

// This is defined in guards.cpp so we don't need to import PyTorch headers that are slooow.
// We manually link it below to workaround issues with fbcode build.
static void* (*_torchinductor_pyobject_tensor_data_ptr)(PyObject* obj);

template <typename T> static inline T parse_arg(PyObject* const* args, size_t n) {
    static_assert(std::is_pointer_v<T>, "arg type must be pointer or long");
    return static_cast<T>(_torchinductor_pyobject_tensor_data_ptr(args[n]));
}
template <> inline int64_t parse_arg<int64_t>(PyObject* const* args, size_t n) {
    auto result = PyLong_AsSsize_t(args[n]);
    if(result == -1 && PyErr_Occurred()) [[unlikely]]
        throw std::runtime_error("expected int arg");
    return result;
}
template <> inline uintptr_t parse_arg<uintptr_t>(PyObject* const* args, size_t n) {
    auto result = PyLong_AsVoidPtr(args[n]);
    if(result == reinterpret_cast<void*>(-1) && PyErr_Occurred()) [[unlikely]]
        throw std::runtime_error("expected int arg");
    return reinterpret_cast<uintptr_t>(result);
}
template <> inline float parse_arg<float>(PyObject* const* args, size_t n) {
    auto result = PyFloat_AsDouble(args[n]);
    if(result == -1.0 && PyErr_Occurred()) [[unlikely]]
        throw std::runtime_error("expected float arg");
    return static_cast<float>(result);
}



static PyObject* kernel_py(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    try {
        if(nargs != 9) [[unlikely]]
            throw std::runtime_error("requires 9 args");
        kernel(parse_arg<float*>(args, 0), parse_arg<float*>(args, 1), parse_arg<float*>(args, 2), parse_arg<float*>(args, 3), parse_arg<float*>(args, 4), parse_arg<float*>(args, 5), parse_arg<bool*>(args, 6), parse_arg<float*>(args, 7), parse_arg<bool*>(args, 8)); Py_RETURN_NONE;
    } catch(std::exception const& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    } catch(...) {
        PyErr_SetString(PyExc_RuntimeError, "unhandled error");
        return nullptr;
    }
}

static PyMethodDef py_methods[] = {
    {
        "kernel",
        reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(kernel_py)),
        METH_FASTCALL,
        ""
    },
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef py_module =
    {PyModuleDef_HEAD_INIT, "kernel", NULL, -1, py_methods};

PyMODINIT_FUNC PyInit_kernel(void) {
    const char* str_addr = std::getenv("_TORCHINDUCTOR_PYOBJECT_TENSOR_DATA_PTR");
    if(!str_addr) {
        PyErr_SetString(PyExc_RuntimeError, "_TORCHINDUCTOR_PYOBJECT_TENSOR_DATA_PTR must be set");
        return nullptr;
    }

    char* endptr = nullptr;
    errno = 0;
    uintptr_t addr = std::strtoull(str_addr, &endptr, 10);
    if(errno != 0 || endptr == str_addr || addr == 0) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to parse _TORCHINDUCTOR_PYOBJECT_TENSOR_DATA_PTR");
        return nullptr;
    }
    _torchinductor_pyobject_tensor_data_ptr =
        reinterpret_cast<decltype(_torchinductor_pyobject_tensor_data_ptr)>(addr);
    PyObject* module = PyModule_Create(&py_module);
    if (module == NULL) {
        return NULL;
    }
    #ifdef Py_GIL_DISABLED
        PyUnstable_Module_SetGIL(module, Py_MOD_GIL_NOT_USED);
    #endif
    return module;
}
