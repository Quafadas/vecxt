package vecxt

/** Plain-loop matrix-vector kernels for JS: `y = alpha * A * x + beta * y`.
  *
  * JS has no BLAS worth calling: the `@stdlib/blas` shims are themselves JS loops, and reaching them means copying the
  * whole matrix from a Scala `Array` into a typed array first, which costs more than the product.
  *
  * `A` is given by its offset and strides, so every [[vecxt.matrix.Layout]] works, including offset views and broadcast
  * (zero-stride) operands. The caller checks dimensions.
  *
  * As in BLAS, `beta == 0` overwrites `y` without reading it, `alpha == 0` does not read `A` or `x`, and `y` must not
  * share storage with `A` or `x`.
  */
private[vecxt] object JsGemv:

  /** `y = alpha * A * x + beta * y`, with `A` of shape `rows x cols`.
    *
    * Reads `cols` elements of `x` and overwrites `rows` elements of `y`. Nothing here is checked, and nothing is
    * allocated.
    *
    * @param offset
    *   the position in `a` of `A(0, 0)`
    * @param rowStride
    *   the distance in `a` from one row to the next, which may be zero or negative
    * @param colStride
    *   the same, from one column to the next. At 1, each row is one dot product; otherwise columns are added one at a
    *   time.
    */
  def apply(
      rows: Int,
      cols: Int,
      alpha: Double,
      a: Array[Double],
      offset: Int,
      rowStride: Int,
      colStride: Int,
      x: Array[Double],
      beta: Double,
      y: Array[Double]
  ): Unit =
    var i = 0
    if beta == 0.0 then
      while i < rows do
        y(i) = 0.0
        i += 1
      end while
    else if beta != 1.0 then
      while i < rows do
        y(i) = beta * y(i)
        i += 1
      end while
    end if

    if alpha != 0.0 && cols > 0 then
      if colStride == 1 then
        // Rows are contiguous: one dot product per row.
        i = 0
        while i < rows do
          var acc = 0.0
          var p = offset + i * rowStride
          var j = 0
          while j < cols do
            acc += a(p) * x(j)
            p += 1
            j += 1
          end while
          y(i) += alpha * acc
          i += 1
        end while
      else
        // Columns are contiguous, or nothing is: add one scaled column at a time.
        var j = 0
        while j < cols do
          val scaled = alpha * x(j)
          var p = offset + j * colStride
          i = 0
          while i < rows do
            y(i) += a(p) * scaled
            p += rowStride
            i += 1
          end while
          j += 1
        end while
      end if
    end if
  end apply

  /** `Float` twin of the `Double` kernel; see there. Every intermediate sum is rounded to `Float`. */
  def apply(
      rows: Int,
      cols: Int,
      alpha: Float,
      a: Array[Float],
      offset: Int,
      rowStride: Int,
      colStride: Int,
      x: Array[Float],
      beta: Float,
      y: Array[Float]
  ): Unit =
    var i = 0
    if beta == 0.0f then
      while i < rows do
        y(i) = 0.0f
        i += 1
      end while
    else if beta != 1.0f then
      while i < rows do
        y(i) = beta * y(i)
        i += 1
      end while
    end if

    if alpha != 0.0f && cols > 0 then
      if colStride == 1 then
        i = 0
        while i < rows do
          var acc = 0.0f
          var p = offset + i * rowStride
          var j = 0
          while j < cols do
            acc += a(p) * x(j)
            p += 1
            j += 1
          end while
          y(i) += alpha * acc
          i += 1
        end while
      else
        var j = 0
        while j < cols do
          val scaled = alpha * x(j)
          var p = offset + j * colStride
          i = 0
          while i < rows do
            y(i) += a(p) * scaled
            p += rowStride
            i += 1
          end while
          j += 1
        end while
      end if
    end if
  end apply
end JsGemv
