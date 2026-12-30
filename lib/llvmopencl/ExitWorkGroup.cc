// Handling of __pocl_exit_work_group(), which ends the calling work-item early.
//
// A work-item that returns while others go on to a barrier is undefined
// behavior, which the work-item loops use: they take the work-items to follow
// the first one, and mark the diverging branches unreachable. Languages that end
// a failing work-item early (e.g. Julia's exceptions) call this function there
// instead, before returning. The side effects of the work-item up to the call are
// preserved. Whether the rest of the work-group still executes is unspecified;
// other work-groups aren't affected.
//
// In a kernel without barriers, only the calling work-item returns
// (ReturnFromWorkGroupExits). Otherwise the call ends the
// work-group. It can't be turned into a return before the work-item handling,
// which has to know how the work-items get to every barrier.
// PrepareWorkGroupExits therefore makes the code that leads to the call an
// ordinary conditional that rejoins the kernel afterwards. This has to happen
// after the generic optimizations, as those could tell from the code after the
// join that it isn't supposed to get there. LowerWorkGroupExits then returns at
// the call, from within the work-item loops.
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

#include "CompilerWarnings.h"
IGNORE_COMPILER_WARNING("-Wmaybe-uninitialized")
#include <llvm/ADT/Twine.h>
POP_COMPILER_DIAGS
IGNORE_COMPILER_WARNING("-Wunused-parameter")
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/ValueMapper.h>

#include "Barrier.h"
#include "ExitWorkGroup.h"
#include "LLVMUtils.h"
#include "VariableUniformityAnalysis.h"
#include "WorkitemHandlerChooser.h"
POP_COMPILER_DIAGS

namespace pocl {

using namespace llvm;

using BBSet = SmallPtrSet<BasicBlock *, 16>;

// The first call in every block; code after it doesn't execute.
static SmallVector<CallInst *, 8> findExits(Function &F) {
  SmallVector<CallInst *, 8> Exits;
  for (BasicBlock &BB : F)
    for (Instruction &I : BB)
      if (isWorkGroupExit(&I)) {
        Exits.push_back(cast<CallInst>(&I));
        break;
      }
  return Exits;
}

// Remove everything after the call, including the terminator.
static void truncateAfter(CallInst *Exit) {
  BasicBlock *BB = Exit->getParent();
  for (BasicBlock *Succ : successors(BB))
    Succ->removePredecessor(BB);
  while (&BB->back() != Exit) {
    Instruction &Last = BB->back();
    if (!Last.use_empty())
      Last.replaceAllUsesWith(PoisonValue::get(Last.getType()));
    Last.eraseFromParent();
  }
}

static bool lowerWorkGroupExits(Function &F) {
  SmallVector<CallInst *, 8> Exits = findExits(F);
  for (CallInst *Exit : Exits) {
    truncateAfter(Exit);
    IRBuilder<>(Exit->getParent()).CreateRetVoid();
    Exit->eraseFromParent();
  }
  if (!Exits.empty())
    EliminateUnreachableBlocks(F);
  return !Exits.empty();
}

static bool prepareWorkGroupExits(Function &F) {
  if (findExits(F).empty())
    return false;
  if (!hasWorkgroupBarriers(F))
    return lowerWorkGroupExits(F);

  // Let all exits lead to one block, so that they don't look like alternative
  // ends of the kernel where there is nothing to rejoin.
  LLVMContext &Ctx = F.getContext();
  BasicBlock *ExitBB = BasicBlock::Create(Ctx, "work_group_exit", &F);
  IRBuilder<>(ExitBB).CreateRetVoid();
  for (CallInst *Exit : findExits(F)) {
    truncateAfter(Exit);
    IRBuilder<>(Exit->getParent()).CreateBr(ExitBB);
  }
  EliminateUnreachableBlocks(F);

  // The blocks from which a work-item can still get to a barrier or a normal
  // return. The others only lead to an exit.
  BBSet Live;
  SmallVector<BasicBlock *, 16> WorkList;
  for (BasicBlock &BB : F)
    if ((isa<ReturnInst>(BB.getTerminator()) && &BB != ExitBB) ||
        Barrier::hasBarrier(&BB)) {
      Live.insert(&BB);
      WorkList.push_back(&BB);
    }
  while (!WorkList.empty())
    for (BasicBlock *Pred : predecessors(WorkList.pop_back_val()))
      if (Live.insert(Pred).second)
        WorkList.push_back(Pred);

  // Give every branch between them its own copy of the code that leads to the
  // exit, and continue at the live successors of the branch. The copies can't be
  // shared, as values used there only have to be available at that branch.
  SmallVector<std::pair<BasicBlock *, BasicBlock *>, 8> Edges;
  for (BasicBlock &BB : F) {
    if (!Live.count(&BB))
      continue;
    BBSet Seen;
    if (any_of(successors(&BB), [&](BasicBlock *S) { return Live.count(S); }))
      for (BasicBlock *Succ : successors(&BB))
        if (!Live.count(Succ) && Seen.insert(Succ).second)
          Edges.push_back({&BB, Succ});
  }
  // A kernel that can only end in an exit still needs a way to return, which the
  // work-item handling relies on.
  const bool HasReturn = any_of(F, [&](BasicBlock &BB) {
    return isa<ReturnInst>(BB.getTerminator()) && &BB != ExitBB;
  });
  Type *I32Ty = Type::getInt32Ty(Ctx);
  for (auto [From, Entry] : Edges) {
    SmallSetVector<BasicBlock *, 4> LiveSuccs; // to rejoin at
    for (BasicBlock *Succ : successors(From))
      if (Live.count(Succ))
        LiveSuccs.insert(Succ);
    if (!HasReturn)
      LiveSuccs.insert(ExitBB);

    SmallVector<BasicBlock *, 8> Region = {Entry};
    BBSet InRegion = {Entry, ExitBB};
    for (unsigned I = 0; I < Region.size(); ++I)
      for (BasicBlock *Succ : successors(Region[I]))
        if (InRegion.insert(Succ).second)
          Region.push_back(Succ);

    ValueToValueMapTy VMap;
    SmallVector<BasicBlock *, 8> Clones;
    for (BasicBlock *BB : Region) {
      BasicBlock *Clone = CloneBasicBlock(BB, VMap, ".exit", &F);
      VMap[BB] = Clone;
      Clones.push_back(Clone);
    }
    remapInstructionsInBlocks(Clones, VMap);

    Instruction *TI = From->getTerminator();
    for (unsigned I = 0; I < TI->getNumSuccessors(); ++I)
      if (TI->getSuccessor(I) == Entry)
        TI->setSuccessor(I, cast<BasicBlock>(VMap[Entry]));
    // the original block is no longer a successor of the branch
    for (PHINode &Phi : Entry->phis())
      while (Phi.getBasicBlockIndex(From) >= 0)
        Phi.removeIncomingValue(From, /*DeletePHIIfEmpty=*/false);

    for (BasicBlock *Clone : Clones) {
      // only keep the incoming values of the edges that were copied
      BBSet Preds(pred_begin(Clone), pred_end(Clone));
      for (PHINode &Phi : Clone->phis())
        for (unsigned J = Phi.getNumIncomingValues(); J-- > 0;)
          if (!Preds.count(Phi.getIncomingBlock(J)))
            Phi.removeIncomingValue(J, /*DeletePHIIfEmpty=*/false);

      if (!is_contained(successors(Clone), ExitBB))
        continue;
      Clone->getTerminator()->eraseFromParent();
      IRBuilder<> Builder(Clone);
      // The branch can choose between barriers. The calling work-item doesn't
      // tell which one the others go to, so join all of them.
      if (LiveSuccs.size() == 1)
        Builder.CreateBr(LiveSuccs[0]);
      else {
        Value *Any = Builder.CreateFreeze(PoisonValue::get(I32Ty));
        SwitchInst *Switch =
            Builder.CreateSwitch(Any, LiveSuccs[0], LiveSuccs.size() - 1);
        for (unsigned I = 1; I < LiveSuccs.size(); ++I)
          Switch->addCase(ConstantInt::get(cast<IntegerType>(I32Ty), I),
                          LiveSuccs[I]);
      }
      Builder.SetInsertPoint(Clone->getTerminator());
      for (BasicBlock *Succ : LiveSuccs)
        for (PHINode &Phi : Succ->phis())
          Phi.addIncoming(
              Builder.CreateFreeze(PoisonValue::get(Phi.getType())), Clone);
    }
  }

  EliminateUnreachableBlocks(F);
  return true;
}

PreservedAnalyses ReturnFromWorkGroupExits::run(Function &F,
                                          FunctionAnalysisManager &AM) {
  PreservedAnalyses PAChanged = PreservedAnalyses::none();
  PAChanged.preserve<WorkitemHandlerChooser>();
  if (!isKernelToProcess(F) || hasWorkgroupBarriers(F))
    return PreservedAnalyses::all();
  return lowerWorkGroupExits(F) ? PAChanged : PreservedAnalyses::all();
}

PreservedAnalyses PrepareWorkGroupExits::run(Function &F,
                                             FunctionAnalysisManager &AM) {
  PreservedAnalyses PAChanged = PreservedAnalyses::none();
  PAChanged.preserve<WorkitemHandlerChooser>();
  if (!isKernelToProcess(F))
    return PreservedAnalyses::all();
  return prepareWorkGroupExits(F) ? PAChanged : PreservedAnalyses::all();
}

PreservedAnalyses LowerWorkGroupExits::run(Function &F,
                                           FunctionAnalysisManager &AM) {
  PreservedAnalyses PAChanged = PreservedAnalyses::none();
  PAChanged.preserve<VariableUniformityAnalysis>();
  PAChanged.preserve<WorkitemHandlerChooser>();
  if (!isKernelToProcess(F))
    return PreservedAnalyses::all();
  return lowerWorkGroupExits(F) ? PAChanged : PreservedAnalyses::all();
}

#define PASS_NAME "return-from-work-group-exits"
#define PASS_CLASS pocl::ReturnFromWorkGroupExits
#define PASS_DESC "return at the work-group exits of kernels without barriers"
REGISTER_NEW_FPASS(PASS_NAME, PASS_CLASS, PASS_DESC);
#undef PASS_NAME
#undef PASS_CLASS
#undef PASS_DESC
#define PASS_NAME "prepare-work-group-exits"
#define PASS_CLASS pocl::PrepareWorkGroupExits
#define PASS_DESC "let the code before a work-group exit rejoin the kernel"
REGISTER_NEW_FPASS(PASS_NAME, PASS_CLASS, PASS_DESC);
#undef PASS_NAME
#undef PASS_CLASS
#undef PASS_DESC
#define PASS_NAME "lower-work-group-exits"
#define PASS_CLASS pocl::LowerWorkGroupExits
#define PASS_DESC "return from the work-group function at work-group exits"
REGISTER_NEW_FPASS(PASS_NAME, PASS_CLASS, PASS_DESC);

} // namespace pocl
