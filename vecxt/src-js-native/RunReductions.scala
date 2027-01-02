package vecxt

/** Reductions of one run of an `NDArray` (see [[NDArrayRuns]]). JS and Native have no SIMD here. */
private[vecxt] object RunReductions:
  /** Whether adjacent elements are reduced with SIMD. Callers use it to choose how to split the work. */
  final val HasSimd = false
  export StridedReductions.*
end RunReductions
