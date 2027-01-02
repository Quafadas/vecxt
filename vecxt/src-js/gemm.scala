package vecxt

/** Plain-loop matrix product kernels for JS: `C = alpha * A * B + beta * C`, with `C` dense column-major. See
  * [[JsGemv]] for why JS does not call `@stdlib/blas`.
  *
  * Works one column of `C` at a time. That column of `B` is copied into a contiguous buffer, so `B`'s layout costs one
  * read per element and not one per inner-loop step.
  *
  * As in BLAS, `beta == 0` overwrites `C` without reading it, `alpha == 0` does not read `A` or `B`, and `C` must not
  * share storage with either. The caller checks dimensions.
  *
  * Any strides give the right answer, but a loop is only fast if the rows or the columns of `A` are contiguous, so
  * `matmulInPlace!` copies any other `A` first.
  */
private[vecxt] object JsGemm:

  /** `C = alpha * A * B + beta * C`.
    *
    * Overwrites `C`, which starts at `cOffset` and has `rows` contiguous elements per column. `A` and `B` are read
    * through their offsets and strides, which may be zero or negative. Nothing here is checked. It allocates one array
    * of length `inner`.
    *
    * @param rows
    *   the rows of `A` and of `C`, which is also the leading dimension of `C`
    * @param cols
    *   the columns of `B` and of `C`
    * @param inner
    *   the columns of `A`, equal to the rows of `B`
    */
  def apply(
      rows: Int,
      cols: Int,
      inner: Int,
      alpha: Double,
      a: Array[Double],
      aOffset: Int,
      aRowStride: Int,
      aColStride: Int,
      b: Array[Double],
      bOffset: Int,
      bRowStride: Int,
      bColStride: Int,
      beta: Double,
      c: Array[Double],
      cOffset: Int
  ): Unit =
    val bj = new Array[Double](inner)
    var j = 0
    while j < cols do
      val cj = cOffset + j * rows
      var i = 0
      if beta == 0.0 then
        while i < rows do
          c(cj + i) = 0.0
          i += 1
        end while
      else if beta != 1.0 then
        while i < rows do
          c(cj + i) = beta * c(cj + i)
          i += 1
        end while
      end if

      if alpha != 0.0 && inner > 0 then
        var k = 0
        while k < inner do
          bj(k) = b(bOffset + k * bRowStride + j * bColStride)
          k += 1
        end while
        if aRowStride == 1 then addColumns(rows, inner, alpha, a, aOffset, aColStride, bj, c, cj)
        else addDots(rows, inner, alpha, a, aOffset, aRowStride, aColStride, bj, c, cj)
        end if
      end if
      j += 1
    end while
  end apply

  /** `c(cj + i) += alpha * sum_k a(i, k) * x(k)` for contiguous columns of `a`, four columns per pass. */
  private def addColumns(
      rows: Int,
      inner: Int,
      alpha: Double,
      a: Array[Double],
      aOffset: Int,
      aColStride: Int,
      x: Array[Double],
      c: Array[Double],
      cj: Int
  ): Unit =
    var k = 0
    while k + 4 <= inner do
      val x0 = alpha * x(k)
      val x1 = alpha * x(k + 1)
      val x2 = alpha * x(k + 2)
      val x3 = alpha * x(k + 3)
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
      val xk = alpha * x(k)
      val p = aOffset + k * aColStride
      var i = 0
      while i < rows do
        c(cj + i) += a(p + i) * xk
        i += 1
      end while
      k += 1
    end while
  end addColumns

  /** The same update as `addColumns` for any strides of `a`, and meant for contiguous rows: one dot product per row,
    * four rows per pass.
    */
  private def addDots(
      rows: Int,
      inner: Int,
      alpha: Double,
      a: Array[Double],
      aOffset: Int,
      aRowStride: Int,
      aColStride: Int,
      x: Array[Double],
      c: Array[Double],
      cj: Int
  ): Unit =
    var i = 0
    while i + 4 <= rows do
      var p0 = aOffset + i * aRowStride
      var p1 = p0 + aRowStride
      var p2 = p1 + aRowStride
      var p3 = p2 + aRowStride
      var s0, s1, s2, s3 = 0.0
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
      c(cj + i) += alpha * s0
      c(cj + i + 1) += alpha * s1
      c(cj + i + 2) += alpha * s2
      c(cj + i + 3) += alpha * s3
      i += 4
    end while
    while i < rows do
      var p = aOffset + i * aRowStride
      var s = 0.0
      var k = 0
      while k < inner do
        s += a(p) * x(k)
        p += aColStride
        k += 1
      end while
      c(cj + i) += alpha * s
      i += 1
    end while
  end addDots
end JsGemm

/** `Float` twin of [[JsGemm]], with the same preconditions and the same treatment of zero `alpha` and `beta`. */
private[vecxt] object JsGemmF:

  /** The `Float` form of the kernel in [[JsGemm]], with the same rules. Every intermediate sum is rounded to `Float`.
    *
    * @param rows
    *   the rows of `A` and of `C`, which is also the leading dimension of `C`
    * @param cols
    *   the columns of `B` and of `C`
    * @param inner
    *   the columns of `A`, equal to the rows of `B`
    */
  def apply(
      rows: Int,
      cols: Int,
      inner: Int,
      alpha: Float,
      a: Array[Float],
      aOffset: Int,
      aRowStride: Int,
      aColStride: Int,
      b: Array[Float],
      bOffset: Int,
      bRowStride: Int,
      bColStride: Int,
      beta: Float,
      c: Array[Float],
      cOffset: Int
  ): Unit =
    val bj = new Array[Float](inner)
    var j = 0
    while j < cols do
      val cj = cOffset + j * rows
      var i = 0
      if beta == 0.0f then
        while i < rows do
          c(cj + i) = 0.0f
          i += 1
        end while
      else if beta != 1.0f then
        while i < rows do
          c(cj + i) = beta * c(cj + i)
          i += 1
        end while
      end if

      if alpha != 0.0f && inner > 0 then
        var k = 0
        while k < inner do
          bj(k) = b(bOffset + k * bRowStride + j * bColStride)
          k += 1
        end while
        if aRowStride == 1 then addColumns(rows, inner, alpha, a, aOffset, aColStride, bj, c, cj)
        else addDots(rows, inner, alpha, a, aOffset, aRowStride, aColStride, bj, c, cj)
        end if
      end if
      j += 1
    end while
  end apply

  /** `c(cj + i) += alpha * sum_k a(i, k) * x(k)` for contiguous columns of `a`, four columns per pass. */
  private def addColumns(
      rows: Int,
      inner: Int,
      alpha: Float,
      a: Array[Float],
      aOffset: Int,
      aColStride: Int,
      x: Array[Float],
      c: Array[Float],
      cj: Int
  ): Unit =
    var k = 0
    while k + 4 <= inner do
      val x0 = alpha * x(k)
      val x1 = alpha * x(k + 1)
      val x2 = alpha * x(k + 2)
      val x3 = alpha * x(k + 3)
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
      val xk = alpha * x(k)
      val p = aOffset + k * aColStride
      var i = 0
      while i < rows do
        c(cj + i) += a(p + i) * xk
        i += 1
      end while
      k += 1
    end while
  end addColumns

  /** The same update as `addColumns` for any strides of `a`, and meant for contiguous rows: one dot product per row,
    * four rows per pass.
    */
  private def addDots(
      rows: Int,
      inner: Int,
      alpha: Float,
      a: Array[Float],
      aOffset: Int,
      aRowStride: Int,
      aColStride: Int,
      x: Array[Float],
      c: Array[Float],
      cj: Int
  ): Unit =
    var i = 0
    while i + 4 <= rows do
      var p0 = aOffset + i * aRowStride
      var p1 = p0 + aRowStride
      var p2 = p1 + aRowStride
      var p3 = p2 + aRowStride
      var s0, s1, s2, s3 = 0.0f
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
      c(cj + i) += alpha * s0
      c(cj + i + 1) += alpha * s1
      c(cj + i + 2) += alpha * s2
      c(cj + i + 3) += alpha * s3
      i += 4
    end while
    while i < rows do
      var p = aOffset + i * aRowStride
      var s = 0.0f
      var k = 0
      while k < inner do
        s += a(p) * x(k)
        p += aColStride
        k += 1
      end while
      c(cj + i) += alpha * s
      i += 1
    end while
  end addDots
end JsGemmF
