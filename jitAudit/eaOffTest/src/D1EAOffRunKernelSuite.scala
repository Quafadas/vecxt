package vecxt.jit

/** [[RunKernelAllocSuite]] with escape analysis off. [[D1EAOffSuite]] says what that adds, and has the canary that
  * shows the flag reached the JVM.
  */
class D1EAOffRunKernelSuite extends RunKernelAllocSuite("D1-EAOff")
