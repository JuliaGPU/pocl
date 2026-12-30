// Handling of __pocl_exit_work_group(), which ends the calling work-item early.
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

#ifndef POCL_EXIT_WORK_GROUP_H
#define POCL_EXIT_WORK_GROUP_H

#include "config.h"

#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>

#define EXIT_WORK_GROUP_FUNCTION_NAME "__pocl_exit_work_group"

namespace pocl {

inline bool isWorkGroupExit(const llvm::Instruction *I) {
  auto *Call = llvm::dyn_cast<llvm::CallInst>(I);
  const llvm::Function *Callee = Call ? Call->getCalledFunction() : nullptr;
  return Callee && Callee->getName() == EXIT_WORK_GROUP_FUNCTION_NAME;
}

// Before the generic optimizations: in kernels without
// barriers, return from the work-item at the exits.
class ReturnFromWorkGroupExits
#if LLVM_MAJOR >= 23
    : public llvm::RequiredPassInfoMixin<ReturnFromWorkGroupExits> {
#else
    : public llvm::PassInfoMixin<ReturnFromWorkGroupExits> {
#endif
public:
  static void registerWithPB(llvm::PassBuilder &B);
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &AM);
#if LLVM_MAJOR < 23
  static bool isRequired() { return true; }
#endif
};

// Before the work-item handling: let the code that ends in an exit rejoin the
// rest of the kernel, so that it doesn't appear to bypass barriers.
class PrepareWorkGroupExits
#if LLVM_MAJOR >= 23
    : public llvm::RequiredPassInfoMixin<PrepareWorkGroupExits> {
#else
    : public llvm::PassInfoMixin<PrepareWorkGroupExits> {
#endif
public:
  static void registerWithPB(llvm::PassBuilder &B);
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &AM);
#if LLVM_MAJOR < 23
  static bool isRequired() { return true; }
#endif
};

// After the work-item handling: return from the work-group function instead.
class LowerWorkGroupExits
#if LLVM_MAJOR >= 23
    : public llvm::RequiredPassInfoMixin<LowerWorkGroupExits> {
#else
    : public llvm::PassInfoMixin<LowerWorkGroupExits> {
#endif
public:
  static void registerWithPB(llvm::PassBuilder &B);
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &AM);
#if LLVM_MAJOR < 23
  static bool isRequired() { return true; }
#endif
};

} // namespace pocl

#endif
