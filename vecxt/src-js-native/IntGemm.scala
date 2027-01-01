package vecxt

/** The integer matrix product kernel behind `IntMatrix.matmulInPlace!`: `C += alpha * A * B`. JS and Native use the
  * plain loops of [[IntGemmLoops]] for every size. The JVM has a SIMD kernel under the same name, which gives the same
  * answers.
  */
private[vecxt] object IntGemm:
  export IntGemmLoops.apply
end IntGemm
