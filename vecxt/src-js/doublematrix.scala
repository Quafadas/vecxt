package vecxt

import vecxt.MatrixInstance.*
import vecxt.matrix.*

/** The operations on `Matrix[Double]` that have their own implementation on JS: comparisons, masks, in-place addition,
  * and the matrix products, which are plain loops. Use them through `vecxt.all`. [[DoubleMatrix]] has the rest, and
  * describes the rules they share.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
  * m * Array(1.0, 0.0, 1.0) // => [4.0, 10.0]
  * (m >= 4.0).trues // => 3
  * }}}
  */
object JsDoubleMatrix:
  export vecxt.DoubleMatrixPlatformGuards.*
  export vecxt.DoubleMatmulGuards.*

  extension (m: Matrix[Double])

    /** True where the element is greater than or equal to `d`, as a new matrix of the same shape. NaN is never greater
      * than or equal to anything, so it gives false.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, Double.NaN, 1.0))
      * m >= 2.0 // => [[false, true, true], [true, false, false]]
      * }}}
      */
    def >=(d: Double): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](doublearrays.>=(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) >= d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** True where the element is greater than `d`, as a new matrix of the same shape. NaN gives false.
      *
      * The result is a mask, to count, combine with `&&` and `||`, or select with.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, Double.NaN, 1.0))
      * m > 2.0 // => [[false, false, true], [true, false, false]]
      * (m > 2.0).trues // => 2
      * (m > 1.0) && (m < 4.0) // => [[false, true, true], [false, false, false]]
      * }}}
      */
    def >(d: Double): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](doublearrays.>(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) > d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)
      end if
    end >

    /** True where the element is less than or equal to `d`, as a new matrix of the same shape. NaN gives false, so this
      * is not always the opposite of `m > d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, Double.NaN, 1.0))
      * m <= 2.0 // => [[true, true, false], [false, false, true]]
      * }}}
      */
    def <=(d: Double): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](doublearrays.<=(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) <= d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)
      end if
    end <=

    /** True where the element is less than `d`, as a new matrix of the same shape. NaN gives false.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, Double.NaN, 1.0))
      * m < 2.0 // => [[true, false, false], [false, false, true]]
      * }}}
      */
    def <(d: Double): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](doublearrays.<(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) < d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** Keeps the elements where `bmat` is true and replaces the others with `0.0`, as a new matrix. An element that is
      * replaced becomes zero even if it was NaN or infinite.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m *:* (m > 2.0) // => [[0.0, 0.0, 3.0], [4.0, 5.0, 6.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ
      */
    def *:*(bmat: Matrix[Boolean]): Matrix[Double] =
      sameDimMatCheck(m, bmat)
      if sameDenseElementWiseMemoryLayoutCheck(m, bmat) then
        val newArr = Array.ofDim[Double](m.rows * m.cols)
        var i = 0
        while i < newArr.length do
          newArr(i) = if bmat.raw(i) then m.raw(i) else 0.0
          i += 1
        end while
        Matrix[Double](newArr, m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val bIdx = bmat.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = if bmat.raw(bIdx) then m.raw(mIdx) else 0.0
        }
        Matrix[Double](newArr, m.rows, m.cols)
      end if
    end *:*

    /** Sets every element to `0.0` where `bmat` is false, in place. The others are left as they are.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m *:*= (m > 2.0)
      * m // => [[0.0, 0.0, 3.0], [4.0, 5.0, 6.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ
      * @throws UnsupportedLayoutException
      *   if `m` is a broadcast matrix, whose elements share storage
      */
    def *:*=(bmat: Matrix[Boolean]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, bmat)
      if sameDenseElementWiseMemoryLayoutCheck(m, bmat) then
        var i = 0
        while i < m.raw.length do
          if !bmat.raw(i) then m.raw(i) = 0.0
          end if
          i += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val bIdx = bmat.layout.linearIndex(i, j)
          if !bmat.raw(bIdx) then m.raw(mIdx) = 0.0
          end if
        }
      end if
    end *:*=

    /** Adds `arr` to every row of the matrix, in place: column `j` gets `arr(j)` added to each of its elements.
      *
      * To add one number per row instead, use the transpose, which is a view of the same elements.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m += Array(10.0, 20.0, 30.0)
      * m // => [[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]]
      * m.T += Array(100.0, 200.0)
      * m // => [[111.0, 122.0, 133.0], [214.0, 225.0, 236.0]]
      * m += Array(1.0) // throws AssertionError
      * }}}
      *
      * @param arr
      *   one number per column; must have length `m.cols`
      * @throws java.lang.AssertionError
      *   if the length is wrong
      * @throws UnsupportedLayoutException
      *   if `m` is a broadcast matrix, whose elements share storage
      */
    def +=(arr: Array[Double]): Unit =
      inPlaceMatCheck(m)

      assert(arr.length == m.cols, s"Array length ${arr.length} != expected ${m.cols}")

      m.layout.foreach2D { (i, j) =>
        m(i, j) = m(i, j) + arr(j)
      }

    end +=

    /** Adds `n` to every element, in place. On a view it changes the matrix that the view came from.
      *
      * A broadcast matrix, which repeats a row or a column through a stride of 0, is rejected. Copy it first with
      * `deepCopy`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m += 1.0
      * m // => [[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]
      * m(0 to 0, ::) += 10.0
      * m // => [[12.0, 13.0, 14.0], [5.0, 6.0, 7.0]]
      * }}}
      *
      * @throws UnsupportedLayoutException
      *   if `m` is a broadcast matrix, whose elements share storage
      */
    def +=(n: Double): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.doublearrays.+=(m.raw)(n)
      else
        // Cache-friendly fallback: iterate with smallest stride in inner loop
        if m.rowStride <= m.colStride then
          // Row stride is smaller, so iterate rows in inner loop
          var j = 0
          while j < m.cols do
            var i = 0
            while i < m.rows do
              m(i, j) = n + m(i, j)
              i += 1
            end while
            j += 1
          end while
        else
          // Column stride is smaller, so iterate columns in inner loop
          var i = 0
          while i < m.rows do
            var j = 0
            while j < m.cols do
              m(i, j) = n + m(i, j)
              j += 1
            end while
            i += 1
          end while
        end if
      end if

    end +=

    /** Writes `alpha * (m @@ b) + beta * c` into `c` in place, using the plain loops in `JsGemm`.
      *
      * `c` must already be shaped `(m.rows, b.cols)` and dense column-major; any other `c` is rejected. `m` and `b` may
      * have any layout, and one with neither rows nor columns contiguous, such as every second row, is copied first.
      * Use `matmul` or `@@` instead if you don't already have a conforming `c` to write into; they allocate one for
      * you.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * val c = Matrix.zeros[Double]((2, 2))
      * m.`matmulInPlace!`(m.T, c)
      * c // => [[14.0, 32.0], [32.0, 77.0]]
      * m.`matmulInPlace!`(m.T, c, alpha = 1.0, beta = 2.0)
      * c // => [[42.0, 96.0], [96.0, 231.0]]
      * m.`matmulInPlace!`(m.T, c.T) // throws UnsupportedLayoutException
      * }}}
      *
      * If `m` or `b` has no elements, or `alpha` is zero, only `beta * c` is left: a 2 x 0 matrix times a 0 x 3 one is
      * a 2 x 3 matrix of zeros. The elements of `m` and `b` are then not read, so a NaN or an infinity in them does not
      * reach `c`.
      *
      * Caveat: `c` must not share storage with `m` or `b`. That is not checked, and gives a wrong answer.
      *
      * @param beta
      *   the factor for the old contents of `c`. At the default of 0 they are overwritten without being read, so they
      *   may be NaN.
      * @throws MatrixDimensionMismatch
      *   if `m.cols != b.rows`, or `c` has the wrong shape
      * @throws UnsupportedLayoutException
      *   if `c` is not dense column-major
      */
    def `matmulInPlace!`(b: Matrix[Double], c: Matrix[Double], alpha: Double = 1.0, beta: Double = 0.0): Unit =
      dimMatCheck(m, b)
      matmulOutputCheck(m, b, c)

      // The loops have a fast form for each layout BLAS could address; anything else is copied first.
      val x = blasAddressable(m)
      val y = blasAddressable(b)
      JsGemm(
        m.rows,
        b.cols,
        m.cols,
        alpha,
        x.raw,
        x.offset,
        x.rowStride,
        x.colStride,
        y.raw,
        y.offset,
        y.rowStride,
        y.colStride,
        beta,
        c.raw,
        c.offset
      )
    end `matmulInPlace!`

    /** Writes `alpha * (m @@ vec) + beta * y` into `y` in place, for any layout. JS counterpart of
      * `JvmDoubleMatrix.*=`, using the plain loops in `JsGemv`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * val y = Array(100.0, 200.0)
      * m.*=(Array(1.0, 0.0, 1.0), y) // adds, because beta is 1
      * y // => [104.0, 210.0]
      * m.*=(Array(1.0, 0.0, 1.0), y, alpha = 2.0, beta = 0.0)
      * y // => [8.0, 20.0]
      * }}}
      *
      * If `m` has no elements, or `alpha` is zero, only `beta * y` is left. `m` and `vec` are then not read, whatever
      * the layout, so a NaN or an infinity in them does not reach `y`.
      *
      * Caveat: `y` must not share storage with `m` or `vec`. That is not checked.
      *
      * @param vec
      *   the vector to multiply by; must have length `m.cols`
      * @param y
      *   the destination, accumulated onto per `beta`; must have length `m.rows`
      * @param beta
      *   the factor for the old contents of `y`. The default of 1 adds to them, unlike `matmulInPlace!`, whose default
      *   of 0 replaces them.
      * @throws java.lang.IllegalArgumentException
      *   if either length is wrong
      */
    def *=(vec: Array[Double], y: Array[Double], alpha: Double = 1.0, beta: Double = 1.0): Unit =
      if vec.length != m.cols then
        throw new IllegalArgumentException(s"Vector length ${vec.length} != expected ${m.cols}")
      end if
      if y.length != m.rows then
        throw new IllegalArgumentException(s"Destination length ${y.length} != expected ${m.rows}")
      end if
      JsGemv(m.rows, m.cols, alpha, m.raw, m.offset, m.rowStride, m.colStride, vec, beta, y)
    end *=

    /** Matrix-vector product: returns `alpha * (m @@ vec)` as a new array of length `m.rows`.
      *
      * `vec` is treated as a column. For a row vector times a matrix, use `m.T * vec`. Any layout of `m` works.
      *
      * This is a wrapper over `*=` that allocates the destination and passes `beta = 0`, so that the destination is
      * written without being read. See `JvmDoubleMatrix.*` for why there is no `beta` parameter here.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m * Array(1.0, 0.0, 1.0) // => [4.0, 10.0]
      * m.*(Array(1.0, 0.0, 1.0), alpha = 0.5) // => [2.0, 5.0]
      * m.T * Array(1.0, 1.0) // => [5.0, 7.0, 9.0]
      * m * Array(1.0, 1.0) // throws IllegalArgumentException
      * }}}
      *
      * @param vec
      *   the vector to multiply by; must have length `m.cols`
      * @param alpha
      *   a factor applied to the product
      * @throws java.lang.IllegalArgumentException
      *   if the length of `vec` is wrong
      */
    def *(vec: Array[Double], alpha: Double = 1.0): Array[Double] =
      val out = Array.ofDim[Double](m.rows)
      m.*=(vec, out, alpha, 0.0)
      out
    end *

    /** Per-column fused multiply-add: `out(i, j) = m(i, j) * multiply(j) + add(j)`, as a new dense column-major matrix.
      *
      * This platform uses the shared scalar loop, which rounds the multiplication and the addition separately. The JVM
      * can round only once, so the last bits can differ. The input is never modified.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m.fmaCols(Array(1.0, 10.0, 0.0), Array(0.5, 0.0, 7.0)) // => [[1.5, 20.0, 7.0], [4.5, 50.0, 7.0]]
      * }}}
      *
      * @param multiply
      *   one multiplier per column; must have length `m.cols`
      * @param add
      *   one addend per column; must have length `m.cols`
      * @throws java.lang.IllegalArgumentException
      *   if either length is wrong
      */
    def fmaCols(multiply: Array[Double], add: Array[Double]): Matrix[Double] = FmaCols.loop(m, multiply, add)
  end extension

end JsDoubleMatrix

/** Empty on JS. It is here so that `vecxt.all` can export the same names on every platform; the operations are in
  * [[JsDoubleMatrix]].
  */
object JvmDoubleMatrix:

end JvmDoubleMatrix

/** Empty on JS. It is here so that `vecxt.all` can export the same names on every platform; the operations are in
  * [[JsDoubleMatrix]].
  */
object NativeDoubleMatrix:

end NativeDoubleMatrix

/** Empty on JS. It is here so that `vecxt.all` can export the same names on every platform; the operations are in
  * [[JsDoubleMatrix]].
  */
object JvmNativeDoubleMatrix:

end JvmNativeDoubleMatrix
