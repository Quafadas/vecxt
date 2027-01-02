package vecxt

import vecxt.annotations.HotPath
import vecxt.matrix.*

/** Shared pieces of `fmaCols`: `out(i, j) = m(i, j) * multiply(j) + add(j)`.
  *
  * Each platform exposes the public `fmaCols` extension (`JvmDoubleMatrix`, `JsDoubleMatrix`, `NativeDoubleMatrix`). JS
  * and Native delegate straight to [[loop]]; the JVM uses a SIMD path when rows are contiguous and falls back to
  * [[loop]] otherwise. Deliberately not exported from `vecxt.all` - it is the kernel, not the API.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
  * m.fmaCols(Array(1.0, 10.0, 100.0), Array(0.0, 0.5, 1.0)) // => [[1.0, 20.5, 301.0], [4.0, 50.5, 601.0]]
  * m.fmaCols(Array(1.0, 10.0), Array(0.0, 0.5)) // throws IllegalArgumentException
  * }}}
  */
private[vecxt] object FmaCols:

  /** Throws an `IllegalArgumentException` unless both vectors have one entry per column of `m`. Message built only on
    * the failing path.
    */
  def check(m: Matrix[Double], multiply: Array[Double], add: Array[Double]): Unit =
    if multiply.length != m.cols then
      throw new IllegalArgumentException(s"multiply length ${multiply.length} != expected ${m.cols}")
    end if
    if add.length != m.cols then throw new IllegalArgumentException(s"add length ${add.length} != expected ${m.cols}")
    end if
  end check

  /** Layout-agnostic kernel: reads through the strides, writes a fresh dense column-major matrix.
    *
    * Columns outer, rows inner, so the write is always sequential. Uses a plain `x * mul + ad` rather than `Math.fma`,
    * which is emulated (slowly) on Scala.js; results may therefore differ from the JVM SIMD path in the last bit.
    *
    * Calls [[check]] itself. `m` may be any view, and is not changed.
    *
    * @param multiply
    *   one factor per column of `m`
    * @param add
    *   one term per column of `m`, added after multiplying
    */
  @HotPath
  def loop(m: Matrix[Double], multiply: Array[Double], add: Array[Double]): Matrix[Double] =
    check(m, multiply, add)
    val rows = m.rows
    val out = new Array[Double](m.numel)
    var j = 0
    while j < m.cols do
      val src = m.offset + j * m.colStride
      val dst = j * rows
      val mul = multiply(j)
      val ad = add(j)
      var i = 0
      while i < rows do
        out(dst + i) = m.raw(src + i * m.rowStride) * mul + ad
        i += 1
      end while
      j += 1
    end while
    Matrix[Double](out, m.rows, m.cols)
  end loop

end FmaCols
