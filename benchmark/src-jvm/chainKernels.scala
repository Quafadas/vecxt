package vecxt.benchmark

import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.VectorOperators

/** The four element-wise kernels `Chain04Benchmark` chains, written twice with identical bodies: once as plain `def`s,
  * once as `inline def`s. The only difference between [[ChainKernelsPlain]] and [[ChainKernelsInline]] is the `inline`
  * keyword, so the benchmark isolates the inlining policy from everything else.
  *
  * The bodies follow the shape of vecxt's JVM kernels before and after the de-inlining work: a dimension check, a
  * Vector API loop to `loopBound`, then a scalar tail. Each leaf is roughly 110 bytes of bytecode, which is the
  * per-operation figure the inlining policy page measures.
  *
  * vecxt itself is not used here because its `+` and `-` forward to BLAS `daxpy`; the library's real cost is measured
  * separately by the `chain04_vecxt` benchmark.
  */
private[benchmark] object ChainKernelsPlain:
  private val spd = DoubleVector.SPECIES_PREFERRED
  private val spdl = spd.length()

  def mul(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val bound = spd.loopBound(n)
    val out = new Array[Double](n)
    var i = 0
    while i < bound do
      DoubleVector.fromArray(spd, a, i).mul(DoubleVector.fromArray(spd, b, i)).intoArray(out, i)
      i += spdl
    end while
    while i < n do
      out(i) = a(i) * b(i)
      i += 1
    end while
    out
  end mul

  def add(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val bound = spd.loopBound(n)
    val out = new Array[Double](n)
    var i = 0
    while i < bound do
      DoubleVector.fromArray(spd, a, i).add(DoubleVector.fromArray(spd, b, i)).intoArray(out, i)
      i += spdl
    end while
    while i < n do
      out(i) = a(i) + b(i)
      i += 1
    end while
    out
  end add

  def sub(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val bound = spd.loopBound(n)
    val out = new Array[Double](n)
    var i = 0
    while i < bound do
      DoubleVector.fromArray(spd, a, i).sub(DoubleVector.fromArray(spd, b, i)).intoArray(out, i)
      i += spdl
    end while
    while i < n do
      out(i) = a(i) - b(i)
      i += 1
    end while
    out
  end sub

  def sum(a: Array[Double]): Double =
    val n = a.length
    val bound = spd.loopBound(n)
    var acc = DoubleVector.zero(spd)
    var i = 0
    while i < bound do
      acc = acc.add(DoubleVector.fromArray(spd, a, i))
      i += spdl
    end while
    var s = acc.reduceLanes(VectorOperators.ADD)
    while i < n do
      s += a(i)
      i += 1
    end while
    s
  end sum
end ChainKernelsPlain

/** Identical to [[ChainKernelsPlain]] except that every method is `inline`: the old universal-`inline` convention. */
private[benchmark] object ChainKernelsInline:
  val spd = DoubleVector.SPECIES_PREFERRED
  val spdl = spd.length()

  inline def mul(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val bound = spd.loopBound(n)
    val out = new Array[Double](n)
    var i = 0
    while i < bound do
      DoubleVector.fromArray(spd, a, i).mul(DoubleVector.fromArray(spd, b, i)).intoArray(out, i)
      i += spdl
    end while
    while i < n do
      out(i) = a(i) * b(i)
      i += 1
    end while
    out
  end mul

  inline def add(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val bound = spd.loopBound(n)
    val out = new Array[Double](n)
    var i = 0
    while i < bound do
      DoubleVector.fromArray(spd, a, i).add(DoubleVector.fromArray(spd, b, i)).intoArray(out, i)
      i += spdl
    end while
    while i < n do
      out(i) = a(i) + b(i)
      i += 1
    end while
    out
  end add

  inline def sub(a: Array[Double], b: Array[Double]): Array[Double] =
    ChainDimCheck(a, b)
    val n = a.length
    val bound = spd.loopBound(n)
    val out = new Array[Double](n)
    var i = 0
    while i < bound do
      DoubleVector.fromArray(spd, a, i).sub(DoubleVector.fromArray(spd, b, i)).intoArray(out, i)
      i += spdl
    end while
    while i < n do
      out(i) = a(i) - b(i)
      i += 1
    end while
    out
  end sub

  inline def sum(a: Array[Double]): Double =
    val n = a.length
    val bound = spd.loopBound(n)
    var acc = DoubleVector.zero(spd)
    var i = 0
    while i < bound do
      acc = acc.add(DoubleVector.fromArray(spd, a, i))
      i += spdl
    end while
    var s = acc.reduceLanes(VectorOperators.ADD)
    while i < n do
      s += a(i)
      i += 1
    end while
    s
  end sum
end ChainKernelsInline
