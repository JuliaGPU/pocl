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
  A work-item-varying branch after a barrier, of which one arm rejoins the other
  one within code that is also reached from another region:

      if (flag == 1) {
        barrier();
        if (i < n) out[i] = 1;
      } else if (i < n)
        out[i] = flag;

  The stores are merged into a shared tail, which BarrierTailReplication copies
  for the region after the barrier. It copied the join after the store twice, as
  the arms enter the tail at different blocks. The region then had two exits, so
  that WorkitemLoops made all work-items follow the first one: those with i >= n
  executed the store as well.

  nested_barriers enters the tail through two copies of the same block: the one
  after the first barrier, and the one after the second barrier.
*/

#include "pocl_opencl.h"

#include <stdio.h>

#define GLOBAL_SIZE 16
#define LOCAL_SIZE 8

static const char *Source =
    "kernel void guarded_store(global int *out, int flag, int n) {\n"
    "  int i = get_global_id(0);\n"
    "  if (flag == 1) {\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    if (i < n) out[i] = 1;\n"
    "  } else if (flag == 2) {\n"
    "    if (i < n) out[i] = 2;\n"
    "  } else {\n"
    "    if (i < n) out[i] = 3;\n"
    "  }\n"
    "}\n"
    // the same, with another region after the shared tail
    "kernel void guarded_store_barrier(global int *out, int flag, int n) {\n"
    "  int i = get_global_id(0);\n"
    "  local int tmp[8];\n"
    "  if (flag == 1) {\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    if (i < n) out[i] = 1;\n"
    "  } else if (flag == 2) {\n"
    "    if (i < n) out[i] = 2;\n"
    "  } else {\n"
    "    if (i < n) out[i] = 3;\n"
    "  }\n"
    "  tmp[get_local_id(0)] = i;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (tmp[7 - get_local_id(0)] < 0) out[i] = -1;\n"
    "}\n"
    "kernel void nested_barriers(global int *out, int flag, int n) {\n"
    "  int i = get_global_id(0);\n"
    "  if (flag != 3) {\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    if (flag == 1) goto join;\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    if (i < n) goto store;\n"
    "  join:\n"
    "    out[i] += 2;\n"
    "    goto end;\n"
    "  }\n"
    "  if (i >= n) goto end;\n"
    "store:\n"
    "  out[i] += 100;\n"
    "end:\n"
    "  out[i] += 5;\n"
    "}\n";

static cl_int
expected (int Nested, cl_int Flag, int I, int N)
{
  if (!Nested)
    return I < N ? Flag : 0;
  switch (Flag)
    {
    case 1:
      return 7;
    case 2:
      return I < N ? 105 : 7;
    default:
      return I < N ? 105 : 5;
    }
}

static int
run (cl_context Context, cl_device_id Device, cl_command_queue Queue,
     cl_program Program, const char *Name, int Nested)
{
  cl_int Err;
  int NumFailures = 0;
  cl_kernel Kernel = clCreateKernel (Program, Name, &Err);
  TEST_ASSERT (Err == CL_SUCCESS);

  for (cl_int Flag = 1; Flag <= 3; ++Flag)
    {
      cl_int Out[GLOBAL_SIZE] = { 0 };
      const cl_int N = 13;
      const size_t GlobalSize = GLOBAL_SIZE, LocalSize = LOCAL_SIZE;
      cl_mem Buffer = clCreateBuffer (Context, CL_MEM_COPY_HOST_PTR,
                                      sizeof (Out), Out, &Err);
      TEST_ASSERT (Err == CL_SUCCESS);
      CHECK_CL_ERROR (clSetKernelArg (Kernel, 0, sizeof (Buffer), &Buffer));
      CHECK_CL_ERROR (clSetKernelArg (Kernel, 1, sizeof (Flag), &Flag));
      CHECK_CL_ERROR (clSetKernelArg (Kernel, 2, sizeof (N), &N));
      CHECK_CL_ERROR (clEnqueueNDRangeKernel (Queue, Kernel, 1, NULL,
                                              &GlobalSize, &LocalSize, 0, NULL,
                                              NULL));
      CHECK_CL_ERROR (clEnqueueReadBuffer (Queue, Buffer, CL_TRUE, 0,
                                           sizeof (Out), Out, 0, NULL, NULL));
      for (int I = 0; I < GLOBAL_SIZE; ++I)
        {
          const cl_int Expected = expected (Nested, Flag, I, N);
          if (Out[I] != Expected)
            {
              printf ("FAIL: %s, flag %d: out[%d] is %d, expected %d\n", Name,
                      Flag, I, Out[I], Expected);
              ++NumFailures;
            }
        }
      CHECK_CL_ERROR (clReleaseMemObject (Buffer));
    }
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

  CHECK_CL_ERROR (poclu_get_any_device2 (&Context, &Device, &Queue, &Platform));

  cl_program Program
      = clCreateProgramWithSource (Context, 1, &Source, NULL, &Err);
  TEST_ASSERT (Err == CL_SUCCESS);
  CHECK_CL_ERROR (clBuildProgram (Program, 1, &Device, NULL, NULL, NULL));

  int NumFailures
      = run (Context, Device, Queue, Program, "guarded_store", 0)
        + run (Context, Device, Queue, Program, "guarded_store_barrier", 0)
        + run (Context, Device, Queue, Program, "nested_barriers", 1);

  CHECK_CL_ERROR (clReleaseProgram (Program));
  CHECK_CL_ERROR (clReleaseCommandQueue (Queue));
  CHECK_CL_ERROR (clReleaseContext (Context));
  CHECK_CL_ERROR (clUnloadPlatformCompiler (Platform));

  if (NumFailures)
    return EXIT_FAILURE;
  printf ("OK\n");
  return EXIT_SUCCESS;
}
