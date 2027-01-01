package vecxt

import scala.annotation.targetName

import vecxt.matrix.*

/** Cross-platform `Matrix[Int]` operations. The matrix product runs on `IntGemm`, which each platform supplies. */
object IntMatrix:
  export vecxt.IntMatmulGuards.*

  extension (m: Matrix[Int])

    /** Matrix product. See [[matmulInPlace!]] for how overflow behaves. */
    @targetName("matmulIntOperator")
    def @@(b: Matrix[Int]): Matrix[Int] = m.matmul(b)

    /** Matrix product, as a new dense column-major matrix. See [[matmulInPlace!]] for how overflow behaves. */
    @targetName("matmulInt")
    def matmul(b: Matrix[Int]): Matrix[Int] =
      dimMatCheck(m, b)
      val out = Matrix[Int](new Array[Int](m.rows * b.cols), m.rows, b.cols)
      m.`matmulInPlace!`(b, out, 1, 1) // `out` is already zero, so accumulate rather than clear it again
      out
    end matmul

    /** Writes `alpha * (m @@ b) + beta * c` into `c` in place.
      *
      * '''Overflow wraps silently''', as it does everywhere else for `Int`: every entry is the exact answer modulo
      * 2^32, on every platform. If an entry may leave the `Int` range, multiply as `Matrix[Double]`, which is exact up
      * to 2^53.
      *
      * Unlike the `Double` and `Float` versions, which are limited to what BLAS can address, `m` and `b` may have any
      * layout. `c` must be shaped `(m.rows, b.cols)`, be dense column-major, and not share storage with `m` or `b`.
      * `beta == 0` overwrites `c`.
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
