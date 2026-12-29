package vecxt

/** Reductions of one run of an `NDArray` (see [[NDArrayRuns]]). JS and Native have no SIMD here. */
private[vecxt] object RunReductions:
  final val HasSimd = false
  export StridedReductions.*
end RunReductions
