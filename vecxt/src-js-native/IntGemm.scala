package vecxt

/** The integer matrix product kernel behind `IntMatrix.matmulInPlace!`. The JVM has a SIMD one under the same name. */
private[vecxt] object IntGemm:
  export IntGemmLoops.apply
end IntGemm
