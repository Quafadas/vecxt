package vecxt.benchmark

/** The four element-wise kernels `Chain04Benchmark` chains, written twice with identical bodies: once as plain `def`s,
  * once as `inline def`s. The only difference between [[ChainKernelsPlain]] and [[ChainKernelsInline]] is the `inline`
  * keyword, so the benchmark isolates the inlining policy from everything else.
  *
  * JS and Native have no Vector API, so these are the dimension-checked while loops vecxt uses on those platforms. The
  * JVM version of this file (`src-jvm/chainKernels.scala`) uses the Vector API. This file is duplicated in `src-js` and
  * `src-native`; keep the two copies identical.
  */
private[benchmark] object ChainKernelsPlain:

  def mul(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val out = new Array[Double](n)
    var i = 0
    while i < n do
      out(i) = a(i) * b(i)
      i += 1
    end while
    out
  end mul

  def add(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val out = new Array[Double](n)
    var i = 0
    while i < n do
      out(i) = a(i) + b(i)
      i += 1
    end while
    out
  end add

  def sub(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val out = new Array[Double](n)
    var i = 0
    while i < n do
      out(i) = a(i) - b(i)
      i += 1
    end while
    out
  end sub

  def sum(a: Array[Double]): Double =
    val n = a.length
    var s = 0.0
    var i = 0
    while i < n do
      s += a(i)
      i += 1
    end while
    s
  end sum
end ChainKernelsPlain

/** Identical to [[ChainKernelsPlain]] except that every method is `inline`: the old universal-`inline` convention. */
private[benchmark] object ChainKernelsInline:

  inline def mul(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val out = new Array[Double](n)
    var i = 0
    while i < n do
      out(i) = a(i) * b(i)
      i += 1
    end while
    out
  end mul

  inline def add(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val out = new Array[Double](n)
    var i = 0
    while i < n do
      out(i) = a(i) + b(i)
      i += 1
    end while
    out
  end add

  inline def sub(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val out = new Array[Double](n)
    var i = 0
    while i < n do
      out(i) = a(i) - b(i)
      i += 1
    end while
    out
  end sub

  inline def sum(a: Array[Double]): Double =
    val n = a.length
    var s = 0.0
    var i = 0
    while i < n do
      s += a(i)
      i += 1
    end while
    s
  end sum
end ChainKernelsInline
