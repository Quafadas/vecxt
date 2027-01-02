package vecxt

import vecxt.annotations.HotPath

/** Plain-loop integer matrix product: `C += alpha * A * B`, with `C` dense column-major. JS and Native use it for every
  * product; the JVM uses it for those too small to repay packing.
  *
  * Works one column of `C` at a time. That column of `B` is copied into a contiguous buffer, so `B`'s layout costs one
  * read per element and not one per inner-loop step. Any strides and offset are accepted for `A` and `B`, but `C` must
  * not share storage with either. The caller checks dimensions.
  */
private[vecxt] object IntGemmLoops:

  /** `C += alpha * A * B`. It adds to `C`, so the caller clears or scales `C` first.
    *
    * Overflow wraps modulo 2^32. It allocates one array of length `inner`.
    *
    * @param rows
    *   the rows of `A` and of `C`, which is also the leading dimension of `C`
    * @param cols
    *   the columns of `B` and of `C`
    * @param inner
    *   the columns of `A`, equal to the rows of `B`
    */
  @HotPath
  def apply(
      rows: Int,
      cols: Int,
      inner: Int,
      alpha: Int,
      a: Array[Int],
      aOffset: Int,
      aRowStride: Int,
      aColStride: Int,
      b: Array[Int],
      bOffset: Int,
      bRowStride: Int,
      bColStride: Int,
      c: Array[Int],
      cOffset: Int
  ): Unit =
    val bj = new Array[Int](inner)
    var j = 0
    while j < cols do
      // Integer arithmetic modulo 2^32 is associative, so scaling here gives the same answer as scaling the sum.
      var k = 0
      while k < inner do
        bj(k) = alpha * b(bOffset + k * bRowStride + j * bColStride)
        k += 1
      end while
      val cj = cOffset + j * rows
      if aRowStride == 1 then addColumns(rows, inner, a, aOffset, aColStride, bj, c, cj)
      else addDots(rows, inner, a, aOffset, aRowStride, aColStride, bj, c, cj)
      end if
      j += 1
    end while
  end apply

  /** `c(cj + i) += sum_k a(i, k) * x(k)` for contiguous columns of `a`, four columns per pass. */
  @HotPath
  private def addColumns(
      rows: Int,
      inner: Int,
      a: Array[Int],
      aOffset: Int,
      aColStride: Int,
      x: Array[Int],
      c: Array[Int],
      cj: Int
  ): Unit =
    var k = 0
    while k + 4 <= inner do
      val x0 = x(k)
      val x1 = x(k + 1)
      val x2 = x(k + 2)
      val x3 = x(k + 3)
      val p0 = aOffset + k * aColStride
      val p1 = p0 + aColStride
      val p2 = p1 + aColStride
      val p3 = p2 + aColStride
      var i = 0
      while i < rows do
        c(cj + i) += a(p0 + i) * x0 + a(p1 + i) * x1 + a(p2 + i) * x2 + a(p3 + i) * x3
        i += 1
      end while
      k += 4
    end while
    while k < inner do
      val xk = x(k)
      val p = aOffset + k * aColStride
      var i = 0
      while i < rows do
        c(cj + i) += a(p + i) * xk
        i += 1
      end while
      k += 1
    end while
  end addColumns

  /** The same update as `addColumns` for any strides of `a`: one dot product per row, four rows per pass. */
  private def addDots(
      rows: Int,
      inner: Int,
      a: Array[Int],
      aOffset: Int,
      aRowStride: Int,
      aColStride: Int,
      x: Array[Int],
      c: Array[Int],
      cj: Int
  ): Unit =
    var i = 0
    while i + 4 <= rows do
      var p0 = aOffset + i * aRowStride
      var p1 = p0 + aRowStride
      var p2 = p1 + aRowStride
      var p3 = p2 + aRowStride
      var s0, s1, s2, s3 = 0
      var k = 0
      while k < inner do
        val xk = x(k)
        s0 += a(p0) * xk
        s1 += a(p1) * xk
        s2 += a(p2) * xk
        s3 += a(p3) * xk
        p0 += aColStride
        p1 += aColStride
        p2 += aColStride
        p3 += aColStride
        k += 1
      end while
      c(cj + i) += s0
      c(cj + i + 1) += s1
      c(cj + i + 2) += s2
      c(cj + i + 3) += s3
      i += 4
    end while
    while i < rows do
      var p = aOffset + i * aRowStride
      var s = 0
      var k = 0
      while k < inner do
        s += a(p) * x(k)
        p += aColStride
        k += 1
      end while
      c(cj + i) += s
      i += 1
    end while
  end addDots
end IntGemmLoops
