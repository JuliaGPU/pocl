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
  Implicit barriers in blocks that only some work-items get to, or not equally
  often. That is valid as long as no work-item gets to an explicit barrier there.

  ImplicitConditionalBarriers added a barrier at the end of the block that
  branches to a conditional barrier, and LoopBarriers in the block that exits a
  loop. All work-items went through those, and executed the code before them.
*/

#include "pocl_opencl.h"

#include <stdio.h>

#define GLOBAL_SIZE 16
#define LOCAL_SIZE 8

static const char *Source =
    "kernel void test_kernel(global int *out, int p) {\n"
    "  int i = get_global_id(0);\n"
    "  if (p == 2 && (i & 1)) goto end;\n"
    "  out[i] += 2;\n"
    "  if (p == 1) {\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    out[i] += 1;\n"
    "  }\n"
    "end:;\n"
    "}\n"
    // the block is executed by all work-items, but not equally often
    "kernel void test_loop(global int *out, int p) {\n"
    "  int i = get_global_id(0);\n"
    "  for (int k = 0;; ++k) {\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    if (p == 2 && (i & 1) && k < 2) continue;\n"
    "    out[i] += 1;\n"
    "    if (p == 1) { out[i] += 2; barrier(CLK_LOCAL_MEM_FENCE); }\n"
    "    if (k == 2) break;\n"
    "  }\n"
    "}\n"
    // the same for the block that exits the loop, which LoopBarriers handles
    "kernel void test_exiting(global int *out, int p) {\n"
    "  int i = get_global_id(0);\n"
    "  for (int k = 0;; ++k) {\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    if (p == 2 && (i & 1) && k < 2) continue;\n"
    "    out[i] += p == 1 ? 3 : 1;\n"
    "    if (k == 2) break;\n"
    "  }\n"
    "}\n";

int
main (void)
{
  cl_platform_id Platform = NULL;
  cl_context Context = NULL;
  cl_device_id Device = NULL;
  cl_command_queue Queue = NULL;
  cl_int Err;
  int NumFailures = 0;

  CHECK_CL_ERROR (poclu_get_any_device2 (&Context, &Device, &Queue, &Platform));

  cl_program Program
      = clCreateProgramWithSource (Context, 1, &Source, NULL, &Err);
  TEST_ASSERT (Err == CL_SUCCESS);
  CHECK_CL_ERROR (clBuildProgram (Program, 1, &Device, NULL, NULL, NULL));

  const char *Names[] = { "test_kernel", "test_loop", "test_exiting" };
  for (cl_int Test = 0; Test < 9; ++Test)
    {
      const int Loop = Test / 3;
      const cl_int P = Test % 3;
      cl_kernel Kernel
          = clCreateKernel (Program, Names[Loop], &Err);
      TEST_ASSERT (Err == CL_SUCCESS);
      cl_int Out[GLOBAL_SIZE] = { 0 };
      const size_t GlobalSize = GLOBAL_SIZE, LocalSize = LOCAL_SIZE;
      cl_mem Buffer = clCreateBuffer (Context, CL_MEM_COPY_HOST_PTR,
                                      sizeof (Out), Out, &Err);
      TEST_ASSERT (Err == CL_SUCCESS);
      CHECK_CL_ERROR (clSetKernelArg (Kernel, 0, sizeof (Buffer), &Buffer));
      CHECK_CL_ERROR (clSetKernelArg (Kernel, 1, sizeof (P), &P));
      CHECK_CL_ERROR (clEnqueueNDRangeKernel (Queue, Kernel, 1, NULL,
                                              &GlobalSize, &LocalSize, 0, NULL,
                                              NULL));
      CHECK_CL_ERROR (clEnqueueReadBuffer (Queue, Buffer, CL_TRUE, 0,
                                           sizeof (Out), Out, 0, NULL, NULL));
      for (int I = 0; I < GLOBAL_SIZE; ++I)
        {
          const int Skips = P == 2 && (I & 1);
          const cl_int Expected = Loop ? (P == 1 ? 9 : Skips ? 1 : 3)
                                       : (P == 1 ? 3 : Skips ? 0 : 2);
          if (Out[I] != Expected)
            {
              printf ("FAIL: %s, p %d: out[%d] is %d, expected %d\n",
                      Names[Loop],
                      P, I, Out[I], Expected);
              ++NumFailures;
            }
        }
      CHECK_CL_ERROR (clReleaseMemObject (Buffer));
      CHECK_CL_ERROR (clReleaseKernel (Kernel));
    }

  CHECK_CL_ERROR (clReleaseProgram (Program));
  CHECK_CL_ERROR (clReleaseCommandQueue (Queue));
  CHECK_CL_ERROR (clReleaseContext (Context));
  CHECK_CL_ERROR (clUnloadPlatformCompiler (Platform));

  if (NumFailures)
    return EXIT_FAILURE;
  printf ("OK\n");
  return EXIT_SUCCESS;
}
