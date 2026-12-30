// Copyright (c) 2026 PoCL developers
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

/*
  __pocl_exit_work_group() ends a work-item early, while others would go on to a
  barrier. Every kernel fails in work-item `bad`, after recording that. The calls
  have to preserve this, and not affect the other work-group.
*/

#include "pocl_opencl.h"

#include <stdio.h>

#define GLOBAL_SIZE 16
#define LOCAL_SIZE 8

static const char *Source =
    "void __pocl_exit_work_group(void);\n"
    "#define FAIL_IF(cond) \\\n"
    "  if (cond) { *err = i; __pocl_exit_work_group(); return; }\n"
    "#define ARGS global int *out, global int *err, int bad, int flag\n"
    "#define INIT int i = get_global_id(0), l = get_local_id(0); local int s[8];\n"
    "#define EXCHANGE \\\n"
    "  s[l] = i; barrier(CLK_LOCAL_MEM_FENCE); out[i] = s[7 - l] + 100;\n"

    "kernel void before_barrier(ARGS) { INIT FAIL_IF(i == bad) EXCHANGE }\n"

    "kernel void after_barrier(ARGS) { INIT EXCHANGE FAIL_IF(i == bad) }\n"

    "kernel void no_barrier(ARGS) {\n"
    "  INIT FAIL_IF(i == bad) out[i] = (i ^ 7) + 100;\n"
    "}\n"

    "kernel void in_loop(ARGS) {\n"
    "  INIT\n"
    "  for (int k = 0; k < 4; k++) { FAIL_IF(k == 2 && i == bad) EXCHANGE\n"
    "    barrier(CLK_LOCAL_MEM_FENCE); }\n"
    "}\n"

    // the failing work-item doesn't tell which barrier the others go to
    "kernel void several_barriers(ARGS) {\n"
    "  INIT\n"
    "  switch (i == bad ? 0 : flag) {\n"
    "  case 0: *err = i; __pocl_exit_work_group(); return;\n"
    "  case 1: { EXCHANGE break; }\n"
    "  case 2: { barrier(CLK_LOCAL_MEM_FENCE); EXCHANGE break; }\n"
    "  }\n"
    "}\n"

    // no work-item returns normally
    "kernel void always(ARGS) {\n"
    "  INIT FAIL_IF(i == bad) EXCHANGE\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (l == 7) __pocl_exit_work_group();\n"
    "  __pocl_exit_work_group(); __pocl_exit_work_group();\n"
    "}\n"

    // the code after the check relies on it
    "kernel void checked_pointer(ARGS) {\n"
    "  INIT\n"
    "  global int *p = i == bad ? 0 : out + i;\n"
    "  if (!p) { *err = i; __pocl_exit_work_group(); return; }\n"
    "  *p = 1; EXCHANGE\n"
    "}\n"

    // the only way out of the loop; work-items other than `bad` never get there
    "kernel void endless(ARGS) {\n"
    "  INIT\n"
    "  for (int k = 0;; k++) {\n"
    "    FAIL_IF(i == (bad < 0 ? 0 : bad) && k == 3)\n"
    "    if (k > 3) { out[i] = -1; }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "}\n";

// a call that is in the way of the work-item handling until it is inlined
static const char *Callee =
    "void __pocl_exit_work_group(void);\n"
    "__attribute__((noinline)) int check(int i, global int *err, int bad) {\n"
    "  if (i == bad) { *err = i; __pocl_exit_work_group(); }\n"
    "  return i;\n"
    "}\n"
    "kernel void in_callee(global int *out, global int *err, int bad,\n"
    "                      int flag) {\n"
    "  int i = get_global_id(0), l = get_local_id(0); local int s[8];\n"
    "  s[l] = check(i, err, bad); barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  out[i] = s[7 - l] + 100;\n"
    "}\n"
    // the caller must not continue, without barriers either
    "kernel void in_callee_no_barrier(global int *out, global int *err,\n"
    "                                 int bad, int flag) {\n"
    "  int i = get_global_id(0);\n"
    "  int c = check(i, err, bad);\n"
    "  if (i == bad) *err = -2;\n"
    "  out[i] = (c ^ 7) + 100;\n"
    "}\n";

static int
run (cl_context Context, cl_device_id Device, cl_command_queue Queue,
     cl_program Program, const char *Name, cl_int Bad, cl_int Flag)
{
  cl_int Err;
  int NumFailures = 0;
  cl_int Out[GLOBAL_SIZE] = { 0 }, Reported = -1;
  const size_t GlobalSize = GLOBAL_SIZE, LocalSize = LOCAL_SIZE;

  cl_kernel Kernel = clCreateKernel (Program, Name, &Err);
  TEST_ASSERT (Err == CL_SUCCESS);
  cl_mem OutBuf = clCreateBuffer (Context, CL_MEM_COPY_HOST_PTR, sizeof (Out),
                                  Out, &Err);
  TEST_ASSERT (Err == CL_SUCCESS);
  cl_mem ErrBuf = clCreateBuffer (Context, CL_MEM_COPY_HOST_PTR,
                                  sizeof (Reported), &Reported, &Err);
  TEST_ASSERT (Err == CL_SUCCESS);
  CHECK_CL_ERROR (clSetKernelArg (Kernel, 0, sizeof (OutBuf), &OutBuf));
  CHECK_CL_ERROR (clSetKernelArg (Kernel, 1, sizeof (ErrBuf), &ErrBuf));
  CHECK_CL_ERROR (clSetKernelArg (Kernel, 2, sizeof (Bad), &Bad));
  CHECK_CL_ERROR (clSetKernelArg (Kernel, 3, sizeof (Flag), &Flag));
  CHECK_CL_ERROR (clEnqueueNDRangeKernel (Queue, Kernel, 1, NULL, &GlobalSize,
                                          &LocalSize, 0, NULL, NULL));
  CHECK_CL_ERROR (clEnqueueReadBuffer (Queue, OutBuf, CL_TRUE, 0, sizeof (Out),
                                       Out, 0, NULL, NULL));
  CHECK_CL_ERROR (clEnqueueReadBuffer (Queue, ErrBuf, CL_TRUE, 0,
                                       sizeof (Reported), &Reported, 0, NULL,
                                       NULL));

  if (Reported != Bad)
    {
      printf ("FAIL: %s, bad %d, flag %d: reported %d\n", Name, Bad, Flag,
              Reported);
      ++NumFailures;
    }
  for (int I = 0; I < GLOBAL_SIZE; ++I)
    if ((Bad < 0 || I / LOCAL_SIZE != Bad / LOCAL_SIZE)
        && Out[I] != (I ^ 7) + 100)
      {
        printf ("FAIL: %s, bad %d, flag %d: out[%d] is %d\n", Name, Bad, Flag,
                I, Out[I]);
        ++NumFailures;
      }

  CHECK_CL_ERROR (clReleaseMemObject (OutBuf));
  CHECK_CL_ERROR (clReleaseMemObject (ErrBuf));
  CHECK_CL_ERROR (clReleaseKernel (Kernel));
  return NumFailures;
}

int
main (void)
{
  cl_platform_id Platform = NULL;
  cl_context Context = NULL;
  cl_device_id Device = NULL;
  cl_command_queue Queue = NULL;
  cl_int Err;
  int NumFailures = 0;
  const char *Names[] = { "before_barrier",   "after_barrier", "no_barrier",
                          "in_loop",          "several_barriers", "always",
                          "checked_pointer",  "in_callee",
                          "in_callee_no_barrier" };
  const cl_int BadItems[] = { -1, 0, 5, 7, 8, 13 };

  CHECK_CL_ERROR (poclu_get_any_device2 (&Context, &Device, &Queue, &Platform));

  cl_program Programs[2];
  for (int I = 0; I < 2; ++I)
    {
      Programs[I] = clCreateProgramWithSource (Context, 1, I ? &Callee : &Source,
                                               NULL, &Err);
      TEST_ASSERT (Err == CL_SUCCESS);
      CHECK_CL_ERROR (clBuildProgram (Programs[I], 1, &Device, NULL, NULL, NULL));
    }

  const int NumNames = sizeof (Names) / sizeof (*Names);
  for (int N = 0; N < NumNames; ++N)
    for (size_t B = 0; B < sizeof (BadItems) / sizeof (*BadItems); ++B)
      for (cl_int Flag = 1; Flag <= 2; ++Flag)
        NumFailures += run (Context, Device, Queue, Programs[N >= NumNames - 2],
                            Names[N], BadItems[B], Flag);

  // with a single work-group, as others would never end
  {
    cl_int Out[LOCAL_SIZE] = { 0 }, Reported = -1, Bad = 5;
    const size_t Size = LOCAL_SIZE;
    cl_kernel Kernel = clCreateKernel (Programs[0], "endless", &Err);
    TEST_ASSERT (Err == CL_SUCCESS);
    cl_mem OutBuf = clCreateBuffer (Context, CL_MEM_COPY_HOST_PTR, sizeof (Out),
                                    Out, &Err);
    TEST_ASSERT (Err == CL_SUCCESS);
    cl_mem ErrBuf = clCreateBuffer (Context, CL_MEM_COPY_HOST_PTR,
                                    sizeof (Reported), &Reported, &Err);
    TEST_ASSERT (Err == CL_SUCCESS);
    CHECK_CL_ERROR (clSetKernelArg (Kernel, 0, sizeof (OutBuf), &OutBuf));
    CHECK_CL_ERROR (clSetKernelArg (Kernel, 1, sizeof (ErrBuf), &ErrBuf));
    CHECK_CL_ERROR (clSetKernelArg (Kernel, 2, sizeof (Bad), &Bad));
    CHECK_CL_ERROR (clSetKernelArg (Kernel, 3, sizeof (Bad), &Bad));
    CHECK_CL_ERROR (clEnqueueNDRangeKernel (Queue, Kernel, 1, NULL, &Size,
                                            &Size, 0, NULL, NULL));
    CHECK_CL_ERROR (clEnqueueReadBuffer (Queue, ErrBuf, CL_TRUE, 0,
                                         sizeof (Reported), &Reported, 0, NULL,
                                         NULL));
    if (Reported != Bad)
      {
        printf ("FAIL: endless: reported %d\n", Reported);
        ++NumFailures;
      }
    CHECK_CL_ERROR (clReleaseMemObject (OutBuf));
    CHECK_CL_ERROR (clReleaseMemObject (ErrBuf));
    CHECK_CL_ERROR (clReleaseKernel (Kernel));
  }

  CHECK_CL_ERROR (clReleaseProgram (Programs[0]));
  CHECK_CL_ERROR (clReleaseProgram (Programs[1]));
  CHECK_CL_ERROR (clReleaseCommandQueue (Queue));
  CHECK_CL_ERROR (clReleaseContext (Context));
  CHECK_CL_ERROR (clUnloadPlatformCompiler (Platform));

  if (NumFailures)
    return EXIT_FAILURE;
  printf ("OK\n");
  return EXIT_SUCCESS;
}
