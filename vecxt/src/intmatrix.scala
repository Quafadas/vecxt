package vecxt

import scala.annotation.targetName

import vecxt.matrix.*

/** Matrix products of `Matrix[Int]`, on every platform. The product runs on `IntGemm`, which each platform supplies.
  *
  * The reductions along a dimension, such as `sum`, are in `JvmIntMatrix`. So are the comparisons, division and
  * masking, which only the JVM has. There is no `+`, `-` or `*` for `Matrix[Int]`.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
  * m @@ m.T // => [[14, 32], [32, 77]]
  * }}}
  */
object IntMatrix:

  extension (m: Matrix[Int])

    /** Matrix product, as a new dense column-major matrix. The same as [[matmul]]. An entry that leaves the `Int` range
      * wraps silently.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m @@ m.T // => [[14, 32], [32, 77]]
      * m @@ m // throws MatrixDimensionMismatch
      * Matrix(Array(Int.MaxValue), 1, 1) @@ Matrix(Array(2), 1, 1) // => [[-2]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if `m.cols != b.rows`
      */
    @targetName("matmulIntOperator")
    def @@(b: Matrix[Int]): Matrix[Int] = m.matmul(b)

    /** Matrix product, as a new dense column-major matrix of shape `(m.rows, b.cols)`. See `matmulInPlace!` for how
      * overflow behaves.
      *
      * Either operand may be a view of any layout, and may be empty.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * val b = Matrix.fromRows(Array(1, 0), Array(0, 1), Array(1, 1))
      * m.matmul(b) // => [[4, 5], [10, 11]]
      * m(::, Array(2, 0)).matmul(m) // => [[7, 11, 15], [22, 32, 42]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if `m.cols != b.rows`
      */
    @targetName("matmulInt")
    def matmul(b: Matrix[Int]): Matrix[Int] =
      dimMatCheck(m, b)
      val out = Matrix[Int](new Array[Int](m.rows * b.cols), m.rows, b.cols)
      m.`matmulInPlace!`(b, out, 1, 1) // `out` is already zero, so accumulate rather than clear it again
      out
    end matmul

    /** Writes `alpha * (m @@ b) + beta * c` into `c` in place. Unlike the `Double` version, `alpha` and `beta` have no
      * defaults.
      *
      * '''Overflow wraps silently''', as it does everywhere else for `Int`: every entry is the exact answer modulo
      * 2^32, on every platform. If an entry may leave the `Int` range, multiply as `Matrix[Double]`, which is exact up
      * to 2^53.
      *
      * `m` and `b` may have any layout. `c` must be shaped `(m.rows, b.cols)` and be dense column-major. It must not
      * share storage with `m` or `b`, which is not checked.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * val c = Matrix.fill(100, (2, 2))
      * m.`matmulInPlace!`(m.T, c, 1, 1)
      * c // => [[114, 132], [132, 177]]
      * m.`matmulInPlace!`(m.T, c, -1, 0)
      * c // => [[-14, -32], [-32, -77]]
      * }}}
      *
      * @param alpha
      *   the factor for the product
      * @param beta
      *   the factor for the old contents of `c`: 0 overwrites them, and 1 adds to them
      * @throws MatrixDimensionMismatch
      *   if `m.cols != b.rows`, or `c` has the wrong shape
      * @throws UnsupportedLayoutException
      *   if `c` is not dense column-major
      */
    @targetName("matmulIntInPlace")
    def `matmulInPlace!`(b: Matrix[Int], c: Matrix[Int], alpha: Int, beta: Int): Unit =
      dimMatCheck(m, b)
      matmulOutputCheck(m, b, c)

      if beta != 1 then
        var i = 0
        while i < c.numel do
          c.raw(i) *= beta
          i += 1
        end while
      end if

      IntGemm(
        m.rows,
        b.cols,
        m.cols,
        alpha,
        m.raw,
        m.offset,
        m.rowStride,
        m.colStride,
        b.raw,
        b.offset,
        b.rowStride,
        b.colStride,
        c.raw,
        c.offset
      )
    end `matmulInPlace!`

  end extension
end IntMatrix
