package vecxt

import vecxt.annotations.HotPath

import scala.annotation.targetName
import scala.reflect.ClassTag

import vecxt.all.*
import vecxt.annotations.AllocFree
import vecxt.dimensionExtender.DimensionExtender.*

import dev.ludovic.netlib.blas.JavaBLAS.getInstance as blas
import jdk.incubator.vector.*

/** Operations on `Matrix[Float]` for the JVM: matrix products through BLAS, masks, comparisons, arithmetic with a
  * number, and reductions along a dimension, with SIMD where the layout allows it. They are available after
  * `import vecxt.all.*`.
  *
  * The elementwise functions are in [[FloatMatrix]] and [[FloatMatrixElementwise]]. The notes of the first on results,
  * views and empty matrices apply here too. JS and Native have the same methods.
  */
object JvmFloatMatrix:
  export vecxt.FloatMatrixPlatformGuards.*
  export vecxt.FloatMatmulGuards.*

  /** The widest `Float` vector that this CPU handles well.
    */
  private final val spf = FloatVector.SPECIES_PREFERRED

  /** The number of `Float` lanes in [[spf]].
    */
  private final val spfl = spf.length()

  /** An `Int` vector with as many lanes as [[spf]], used to build the index maps that gather and scatter with a stride.
    */
  private final val sp_int_floatLanes =
    VectorSpecies.of(java.lang.Integer.TYPE, VectorShape.forBitSize(spfl * Integer.SIZE));

  extension (m: Matrix[Float])
    /** The matrix product of `m` and `b`, as a new matrix.
      *
      * `m * b` is the elementwise product, not this one. `@@` binds tighter than `*` and `+`, so `a + b @@ c` is
      * `a + (b @@ c)`, but it also binds tighter than `**`, so `a @@ b ** 2.0f` squares the whole product.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * val b = Matrix.fromRows(Array(1.0f, 0.0f), Array(0.0f, 1.0f), Array(2.0f, 0.0f))
      * a @@ b // => [[7.0, 2.0], [16.0, 5.0]]
      * a @@ a // throws MatrixDimensionMismatch
      * }}}
      *
      * If `m.cols` is 0, there is nothing to add up, and the result is `m.rows` by `b.cols` zeros.
      *
      * @param b
      *   a matrix with `m.cols` rows
      * @throws vecxt.MatrixDimensionMismatch
      *   if `m.cols` and `b.rows` differ
      */
    @targetName("matmulFloat")
    def @@(b: Matrix[Float]): Matrix[Float] =
      m.matmul(b, 1.0f, 0.0f)

    /** The matrix product scaled by `alpha`, `alpha * (m @@ b)`, as a new matrix.
      *
      * `beta` has no useful effect here, because it multiplies a destination that starts as zeros. Pass `0.0f`. It
      * matters in `matmulInPlace!`, which adds to a matrix that you supply.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * val b = Matrix.fromRows(Array(1.0f), Array(0.0f), Array(1.0f))
      * a.matmul(b, 0.5f, 0.0f) // => [[2.0], [5.0]]
      * }}}
      *
      * @param b
      *   a matrix with `m.cols` rows
      * @throws vecxt.MatrixDimensionMismatch
      *   if `m.cols` and `b.rows` differ
      */
    @targetName("matmulFloatNonDefault")
    def matmul(b: Matrix[Float], alpha: Float, beta: Float): Matrix[Float] =
      dimMatCheck(m, b)
      val newArr: Array[Float] = Array.ofDim[Float](m.rows * b.cols)
      val newmat = Matrix[Float](newArr, m.rows, b.cols)
      m.`matmulInPlace!`(b, newmat, alpha, beta)
      newmat
    end matmul

    /** Writes `alpha * (m @@ b) + beta * c` into `c` in place, via BLAS `sgemm`.
      *
      * `c` must already be shaped `(m.rows, b.cols)` and dense column-major, because `ldc` is hardcoded to `m.rows`
      * below. This is checked. Use `matmul`/`@@` instead if you don't already have a conforming `c` to write into; they
      * allocate one for you. `m` and `b` can have any layout, but BLAS gets a dense copy of one that has no unit
      * stride.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(1.0f), Array(1.0f))
      * val c = Matrix.fromRows(Array(10.0f), Array(20.0f))
      * a.`matmulInPlace!`(b, c, 2.0f, 0.5f)
      * c // => [[11.0], [24.0]]
      * }}}
      *
      * `c` must not share its array with `m` or `b`: the result is then wrong, and differs between platforms. With
      * `beta == 0.0f`, the old values of `c` are not read, so they may be NaN. If `m` or `b` has no elements, or
      * `alpha == 0.0f`, only `beta * c` is left. A NaN in `m` or `b` then does not reach `c`.
      *
      * @param c
      *   the destination, which must be `m.rows` by `b.cols` and dense column-major. A matrix from `Matrix.zeros` is.
      * @throws vecxt.MatrixDimensionMismatch
      *   if `m.cols` and `b.rows` differ, or `c` has the wrong shape
      * @throws vecxt.UnsupportedLayoutException
      *   if `c` is not dense column-major, for example because it is a transpose
      */
    @targetName("matmulFloatInPlace")
    def `matmulInPlace!`(b: Matrix[Float], c: Matrix[Float], alpha: Float, beta: Float): Unit =
      dimMatCheck(m, b)
      matmulOutputCheck(m, b, c)

      val lda = if m.isDenseColMajor then m.rows else m.cols
      val ldb = if b.isDenseColMajor then b.rows else b.cols

      if m.numel == 0 || b.numel == 0 || alpha == 0.0f then
        // Nothing to add up, and BLAS rejects the leading dimension of an empty operand.
        // Not every BLAS skips the operands if `alpha` is zero: OpenBLAS can let a NaN in them through.
        ScaleOutput(c.raw, c.numel, beta)
      else if m.hasSimpleContiguousMemoryLayout && b.hasSimpleContiguousMemoryLayout then
        val mStr = if m.isDenseColMajor then "N" else "T"
        val bStr = if b.isDenseColMajor then "N" else "T"
        blas.sgemm(
          mStr,
          bStr,
          m.rows,
          b.cols,
          m.cols,
          alpha,
          m.raw,
          0,
          lda,
          b.raw,
          0,
          ldb,
          beta,
          c.raw,
          0,
          m.rows
        )
      else if blasLeadingDimensionCheck(m) && blasLeadingDimensionCheck(b) then
        val mStr = if blasIsColumnMajor(m) then "N" else "T"
        val bStr = if blasIsColumnMajor(b) then "N" else "T"
        // If the matrix has an offset, then a call to blas.sgemm complains.
        // https://github.com/luhenry/netlib/issues/23
        blas.sgemm(
          mStr,
          bStr,
          m.rows,
          b.cols,
          m.cols,
          alpha,
          m.raw,
          m.offset,
          if blasIsColumnMajor(m) then m.colStride else m.rowStride,
          b.raw,
          b.offset,
          if blasIsColumnMajor(b) then b.colStride else b.rowStride,
          beta,
          c.raw,
          c.offset,
          m.rows
        )
      else
        // No leading dimension describes one of them, so BLAS gets a dense copy of it.
        blasAddressable(m).`matmulInPlace!`(blasAddressable(b), c, alpha, beta)
      end if

    end `matmulInPlace!`

    /** A new matrix that keeps `m(i, j)` where `bmat(i, j)` is true and has zero elsewhere. NaN and infinite elements
      * where the mask is false also become zero.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, Float.NaN))
      * m *:* (m >= 3.0f) // => [[0.0, 0.0, 3.0], [4.0, 5.0, 0.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("matmulFloatElementWise")
    def *:*(bmat: Matrix[Boolean]): Matrix[Float] =
      sameDimMatCheck(m, bmat)
      if sameDenseElementWiseMemoryLayoutCheck(m, bmat) then
        // Preserve m's own orientation: deepCopy defaults to column-major, which would mismatch bmat's
        // orientation whenever m (and hence bmat, per the check above) is dense row-major, sending the
        // `*:*=` below into its slower foreach2D fallback instead of the fast path both were just confirmed to share.
        val copy = m.deepCopy(asRowMajor = m.isDenseRowMajor)
        copy *:*= bmat
        copy
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val bIdx = bmat.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = if bmat.raw(bIdx) then m.raw(mIdx) else 0.0f
        }
        Matrix[Float](newArr, m.rows, m.cols)
      end if
    end *:*

    /** Sets the elements of `m` to zero where `bmat` is false, in place.
      *
      * It writes `0.0f` instead of multiplying, so it also clears NaN and infinite elements.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m *:*= (m > 1.0f)
      * m // => [[0.0, 2.0], [3.0, 4.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      * @throws vecxt.UnsupportedLayoutException
      *   if `m` is a broadcast matrix, whose elements share storage
      */
    @targetName("matmulFloatElementWiseInPlace")
    def *:*=(bmat: Matrix[Boolean]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, bmat)
      if sameDenseElementWiseMemoryLayoutCheck(m, bmat) then
        val zero = FloatVector.zero(spf)
        var i = 0
        while i < spf.loopBound(m.raw.length) do
          val mask = VectorMask.fromArray(spf, bmat.raw, i)
          // keep float value where mask=true, zero where mask=false
          zero.blend(FloatVector.fromArray(spf, m.raw, i), mask).intoArray(m.raw, i)
          i += spfl
        end while
        while i < m.raw.length do
          if !bmat.raw(i) then m.raw.update(i, 0.0f)
          end if
          i += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val bIdx = bmat.layout.linearIndex(i, j)
          if !bmat.raw(bIdx) then m.raw(mIdx) = 0.0f
          end if
        }
      end if
    end *:*=

    // inline def @@(b: Matrix[Double]): Matrix[Double] = m.matmul(b)

    // inline def *:*=(d: Double): Unit = m.raw.multInPlace(d)

    // TODO: Dim check

    /** Writes `alpha * (m @@ vec) + beta * y` into `y` in place, via BLAS `sgemv`. Float counterpart of
      * `JvmDoubleMatrix.*=`, identical in every respect but element type — see there for why `TRANS`/`lda` are chosen
      * from the strides, why the `stride >= extent` half of each guard is load-bearing, and why the elementwise
      * fallback branches on `beta == 0` explicitly.
      *
      * `alpha` and `beta` have no defaults, unlike the `Double` twin. `all` exports both element types into one scope,
      * and Scala permits only one overload of a name to carry default arguments — the same reason `matmulInPlace!`
      * already spells its `Float` arguments out while the `Double` one defaults them. The choice of which side keeps
      * the defaults is arbitrary; keeping it where it already was is not.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * val y = Array(10.0f, 20.0f)
      * m.*=(Array(1.0f, 0.0f, 1.0f), y, 1.0f, 0.5f)
      * y // => [9.0, 20.0]
      * }}}
      *
      * Despite the name, this changes `y` and not `m`. `y` must not be the same array as `vec` or `m.raw`. With
      * `beta == 0.0f`, the old values of `y` are not read, so they may be NaN. With `alpha == 0.0f`, `m` and `vec` are
      * not read, whatever the layout, so a NaN in them does not reach `y`.
      *
      * @param vec
      *   the vector to multiply by; must have length `m.cols`
      * @param y
      *   the destination, accumulated onto per `beta`; must have length `m.rows`
      * @throws java.lang.IllegalArgumentException
      *   if either length is wrong
      */
    @AllocFree
    def *=(vec: Array[Float], y: Array[Float], alpha: Float, beta: Float): Unit =
      if vec.length != m.cols then
        throw new IllegalArgumentException(s"Vector length ${vec.length} != expected ${m.cols}")
      end if
      if y.length != m.rows then
        throw new IllegalArgumentException(s"Destination length ${y.length} != expected ${m.rows}")
      end if

      if m.numel == 0 || alpha == 0.0f then
        // `m` and `vec` must not be read if `alpha` is zero, whether BLAS or the loop below would do it.
        ScaleOutput(y, m.rows, beta)
      else if m.rowStride == 1 && m.colStride >= m.rows then
        blas.sgemv("N", m.rows, m.cols, alpha, m.raw, m.offset, m.colStride, vec, 0, 1, beta, y, 0, 1)
      else if m.colStride == 1 && m.rowStride >= m.cols then
        blas.sgemv("T", m.cols, m.rows, alpha, m.raw, m.offset, m.rowStride, vec, 0, 1, beta, y, 0, 1)
      else
        var i = 0
        while i < m.rows do
          var acc = 0.0f
          var j = 0
          while j < m.cols do
            acc += m.raw(m.layout.linearIndex(i, j)) * vec(j)
            j += 1
          end while
          y(i) = if beta == 0.0f then alpha * acc else alpha * acc + beta * y(i)
          i += 1
        end while
      end if
    end *=

    /** The matrix-vector product, as a new array of length `m.rows`. Wrapper over [[*=]] with `beta = 0`, so the
      * freshly allocated destination is written without being read.
      *
      * There are two arities rather than a defaulted `alpha`, for the reason given on [[*=]]: the `Double` overload of
      * `*` already carries the one set of default arguments this name is allowed across both element types. See
      * `JvmDoubleMatrix.*` for why there is no `beta` parameter.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m * Array(1.0f, 0.0f, 1.0f) // => [4.0, 10.0]
      * m * Array(1.0f, 1.0f) // throws IllegalArgumentException
      * }}}
      *
      * @param vec
      *   a vector of length `m.cols`
      * @throws java.lang.IllegalArgumentException
      *   if `vec.length` is not `m.cols`
      */
    @targetName("matmulFloatVector")
    def *(vec: Array[Float]): Array[Float] = m.*(vec, 1.0f)

    /** The matrix-vector product scaled by `alpha`, as a new array of length `m.rows`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m.*(Array(1.0f, 0.0f, 1.0f), 0.5f) // => [2.0, 5.0]
      * }}}
      *
      * With `alpha == 0.0f` the result is all zeros, even if `m` or `vec` contains NaN.
      *
      * @throws java.lang.IllegalArgumentException
      *   if `vec.length` is not `m.cols`
      */
    @targetName("matmulFloatVectorScaled")
    def *(vec: Array[Float], alpha: Float): Array[Float] =
      val out = Array.ofDim[Float](m.rows)
      m.*=(vec, out, alpha, 0.0f)
      out
    end *

    /** A Boolean matrix that is true where an element is greater than or equal to `d`. Comparing NaN always gives
      * false.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, Float.NaN))
      * m >= 2.0f // => [[false, true], [true, false]]
      * }}}
      */
    def >=(d: Float): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.floatarrays.>=(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) >= d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** A Boolean matrix that is true where an element is greater than `d`. Comparing NaN always gives false.
      *
      * The result can be used as a mask in `*:*`. There it needs parentheses, because `*:*` binds tighter than `>`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, Float.NaN))
      * m > 2.0f // => [[false, false], [true, false]]
      * m *:* (m > 2.0f) // => [[0.0, 0.0], [3.0, 0.0]]
      * }}}
      */
    @targetName("floatmatrixGT")
    def >(d: Float): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.floatarrays.>(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) > d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** A Boolean matrix that is true where an element is less than or equal to `d`. Comparing NaN always gives false,
      * so this is not the opposite of `>`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, Float.NaN))
      * m <= 2.0f // => [[true, true], [false, false]]
      * }}}
      */
    @targetName("floatmatrixLE")
    def <=(d: Float): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.floatarrays.<=(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) <= d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** A Boolean matrix that is true where an element is less than `d`. Comparing NaN always gives false, so this is
      * not the opposite of `>=`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, Float.NaN))
      * m < 2.0f // => [[true, false], [false, false]]
      * }}}
      */
    @targetName("floatmatrixLT")
    def <(d: Float): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.floatarrays.<(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) < d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** Adds `arr(j)` to every element of column `j`, in place, so `arr` is treated as a row that is added to each row.
      *
      * Depending on the matrix's memory layout:
      *   1. If `rowStride == 1`, the elements of the vector are broadcasted down each column and added.
      *   2. If `colStride == 1`, the elements of the vector are added to each row directly.
      *   3. Otherwise, a fallback mechanism is used.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m += Array(10.0f, 20.0f, 30.0f)
      * m // => [[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]]
      * m += Array(1.0f, 2.0f) // throws AssertionError
      * }}}
      *
      * @param arr
      *   one value for each column. To add one value for each row instead, update the transpose, which shares storage:
      *   `m.T += values`.
      * @throws java.lang.AssertionError
      *   if `arr.length` is not `m.cols`
      * @throws vecxt.UnsupportedLayoutException
      *   if `m` is a broadcast matrix, whose elements share storage
      */
    @targetName("floatmatrixAddVectorInPlace")
    def +=(arr: Array[Float]): Unit =
      inPlaceMatCheck(m)

      assert(arr.length == m.cols, s"Array length ${arr.length} != expected ${m.cols}")

      /**   1. If rowStride = 1, then we can broadcast each element of arr down each column SIMD
        *   2. If colStride = 1, then we can add each element of the vector to each row
        *
        * else fallback
        */

      if m.rowStride == 1 then
        var i = 0
        while i < m.cols do

          var j = 0
          val offsetI = m.offset + i * m.colStride
          while j < spf.loopBound(m.rows) do

            val offsetJ = offsetI + j
            FloatVector
              .fromArray(
                spf,
                m.raw,
                offsetJ
              )
              .add(
                FloatVector.broadcast(spf, arr(i))
              )
              .intoArray(
                m.raw,
                offsetJ
              )

            j += spf.length()

          end while
          while j < m.rows do
            val idx = offsetI + j
            m.raw(idx) = m.raw(idx) + arr(i)
            j += 1
          end while

          i += 1
        end while
      else if m.colStride == 1 then
        var j = 0
        while j < m.rows do
          var i = 0
          val offsetJ = m.offset + j * m.rowStride
          while i < spf.loopBound(m.cols) do
            val offsetI = offsetJ + i
            FloatVector
              .fromArray(
                spf,
                m.raw,
                offsetI
              )
              .add(
                FloatVector.fromArray(spf, arr, i)
              )
              .intoArray(
                m.raw,
                offsetI
              )
            i += spf.length()

          end while
          while i < m.cols do
            val idx = offsetJ + i
            m.raw(idx) = m.raw(idx) + arr(i)
            i += 1
          end while
          j = j + 1
        end while
      else // fallback for strides != 1
        m.layout.foreach2D { (i, j) =>
          m(i, j) = m(i, j) + arr(j)
        }
      end if

    end +=

    /** Elementwise `m - mat1`, as a new matrix. If the layouts of the two differ, the result is dense row-major.
      *
      * {{{
      * val a = Matrix.fromRows(Array(5.0f, 6.0f), Array(7.0f, 8.0f))
      * val b = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 5.0f))
      * a - b // => [[4.0, 4.0], [4.0, 3.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("floatmatrixSubVector")
    def -(mat1: Matrix[Float]): Matrix[Float] =
      sameDimMatCheck(m, mat1)
      if sameDenseElementWiseMemoryLayoutCheck(m, mat1) then
        val newArr = vecxt.floatarrays.-(m.raw)(mat1.raw)
        Matrix(newArr, m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        val newMat =
          Matrix[Float](newArr, m.rows, m.cols, m.cols, 1, 0)
        m.layout.foreach2D { (i, j) =>
          newMat(i, j) = m(i, j) - mat1(i, j)
        }
        newMat
      end if
    end -

    /** Subtracts `arr(j)` from every element of column `j`, in place, with the same broadcasting behavior as [[+=]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(3.0f, 4.0f, 5.0f))
      * m -= m.mean(Dimension.Cols).raw // subtract the mean of each column
      * m // => [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]
      * }}}
      *
      * @param arr
      *   one value for each column
      * @throws java.lang.AssertionError
      *   if `arr.length` is not `m.cols`
      * @throws vecxt.UnsupportedLayoutException
      *   if `m` is a broadcast matrix, whose elements share storage
      */
    @targetName("floatmatrixSubVectorInPlace")
    def -=(arr: Array[Float]): Unit =
      inPlaceMatCheck(m)

      assert(arr.length == m.cols, s"Array length ${arr.length} != expected ${m.cols}")

      if m.rowStride == 1 then
        var i = 0
        while i < m.cols do

          var j = 0
          val offsetI = m.offset + i * m.colStride
          while j < spf.loopBound(m.rows) do

            val offsetJ = offsetI + j
            FloatVector
              .fromArray(
                spf,
                m.raw,
                offsetJ
              )
              .sub(
                FloatVector.broadcast(spf, arr(i))
              )
              .intoArray(
                m.raw,
                offsetJ
              )

            j += spf.length()

          end while
          while j < m.rows do
            val idx = offsetI + j
            m.raw(idx) = m.raw(idx) - arr(i)
            j += 1
          end while

          i += 1
        end while
      else if m.colStride == 1 then
        var j = 0
        while j < m.rows do
          var i = 0
          val offsetJ = m.offset + j * m.rowStride
          while i < spf.loopBound(m.cols) do
            val offsetI = offsetJ + i
            FloatVector
              .fromArray(
                spf,
                m.raw,
                offsetI
              )
              .sub(
                FloatVector.fromArray(spf, arr, i)
              )
              .intoArray(
                m.raw,
                offsetI
              )
            i += spf.length()

          end while
          while i < m.cols do
            val idx = offsetJ + i
            m.raw(idx) = m.raw(idx) - arr(i)
            i += 1
          end while
          j = j + 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          m(i, j) = m(i, j) - arr(j)
        }
      end if

    end -=

    /** Adds `n` to every element of `m`, in place. Elements of the backing array outside a view are not changed.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m += 1.0f
      * m // => [[2.0, 3.0], [4.0, 5.0]]
      * m(0, ::) += 10.0f // a view, so m changes
      * m // => [[12.0, 13.0], [4.0, 5.0]]
      * }}}
      *
      * @throws vecxt.UnsupportedLayoutException
      *   if several elements of `m` are the same storage (a broadcast, with a stride of zero). Use `m + n`, or
      *   `deepCopy` first.
      */
    @targetName("floatmatrixAddScalarInPlace")
    def +=(n: Float): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays.+=(m.raw)(n)
      else
        // println(s" .offset: ${m.offset}, m.rowStride: ${m.rowStride}, m.colStride: ${m.colStride}")
        // Cache-friendly fallback: iterate with smallest stride in inner loop
        // (m.offset + row * m.rowStride + col * m.colStride
        if m.rowStride <= m.colStride then
          // Row stride is smaller, so iterate rows in inner loop
          val rowStrides = IntVector.zero(sp_int_floatLanes).addIndex(m.rowStride).toArray
          // println(m.offset)
          // println(s"colStrides: ${rowStrides.mkString(", ")}")
          // println(s"m.raw: ${m.raw.mkString(", ")}")
          // println(s"m.rows: ${m.rows}, m.cols: ${m.cols}")
          // println(s"m.rowStride: ${m.rowStride}, m.colStride: ${m.colStride}")
          var j = 0
          while j < m.cols do
            var i = 0
            val blockIndex = m.offset + j * m.colStride
            val upperBound = sp_int_floatLanes.loopBound(m.rows)
            while i < upperBound do
              val iBlockIndex = blockIndex + i * m.rowStride
              FloatVector
                .fromArray(spf, m.raw, iBlockIndex, rowStrides, 0)
                .add(n)
                .intoArray(m.raw, iBlockIndex, rowStrides, 0)
              i += sp_int_floatLanes.length()
            end while
            while i < m.rows do
              m.elementIndex(i, j)
              m(i, j) = n + m(i, j)
              i += 1
            end while

            j += 1
          end while
        else
          // Column stride is smaller, so iterate columns in inner loop
          val colStrides = IntVector.zero(sp_int_floatLanes).addIndex(m.colStride).toArray
          // println(m.offset)
          // println(s"colStrides: ${colStrides.mkString(", ")}")
          // println(s"m.raw: ${m.raw.mkString(", ")}")
          // println(s"m.rows: ${m.rows}, m.cols: ${m.cols}")
          // println(s"m.rowStride: ${m.rowStride}, m.colStride: ${m.colStride}")
          var i = 0
          while i < m.rows do
            var j = 0
            val upperBound = sp_int_floatLanes.loopBound(m.cols)

            val blockIndex = m.offset + i * m.rowStride
            while j < upperBound do
              val jblockIndex = blockIndex + j * m.colStride
              FloatVector
                .fromArray(spf, m.raw, jblockIndex, colStrides, 0)
                .add(n)
                .intoArray(m.raw, jblockIndex, colStrides, 0)

              j += sp_int_floatLanes.length()
            end while

            while j < m.cols do
              m.elementIndex(i, j)
              m(i, j) = n + m(i, j)
              j += 1
            end while
            i += 1
          end while
        end if
      end if

    end +=

    /** Subtracts `n` from every element of `m`, in place. Like `+=`, it rejects a broadcast matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m -= 1.0f
      * m // => [[0.0, 1.0], [2.0, 3.0]]
      * }}}
      */
    @targetName("floatmatrixSubScalarInPlace")
    def -=(n: Float): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays.-=(m.raw)(n)
      else
        if m.rowStride <= m.colStride then
          val rowStrides = IntVector.zero(sp_int_floatLanes).addIndex(m.rowStride).toArray
          var j = 0
          while j < m.cols do
            var i = 0
            val blockIndex = m.offset + j * m.colStride
            val upperBound = sp_int_floatLanes.loopBound(m.rows)
            while i < upperBound do
              val iBlockIndex = blockIndex + i * m.rowStride
              FloatVector
                .fromArray(spf, m.raw, iBlockIndex, rowStrides, 0)
                .sub(n)
                .intoArray(m.raw, iBlockIndex, rowStrides, 0)
              i += sp_int_floatLanes.length()
            end while
            while i < m.rows do
              m.elementIndex(i, j)
              m(i, j) = m(i, j) - n
              i += 1
            end while

            j += 1
          end while
        else
          val colStrides = IntVector.zero(sp_int_floatLanes).addIndex(m.colStride).toArray
          var i = 0
          while i < m.rows do
            var j = 0
            val upperBound = sp_int_floatLanes.loopBound(m.cols)

            val blockIndex = m.offset + i * m.rowStride
            while j < upperBound do
              val jblockIndex = blockIndex + j * m.colStride
              FloatVector
                .fromArray(spf, m.raw, jblockIndex, colStrides, 0)
                .sub(n)
                .intoArray(m.raw, jblockIndex, colStrides, 0)

              j += sp_int_floatLanes.length()
            end while

            while j < m.cols do
              m.elementIndex(i, j)
              m(i, j) = m(i, j) - n
              j += 1
            end while
            i += 1
          end while
        end if
      end if

    end -=

    /** Multiplies every element of `m` by `d`, in place. Like `+=`, it rejects a broadcast matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m *= 2.0f
      * m // => [[2.0, 4.0], [6.0, 8.0]]
      * }}}
      */
    @HotPath
    def *=(d: Float): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then floatarrays.*=(m.raw)(d)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = m.raw(idx) * d
        }
      end if
    end *=

    /** A new matrix with every element multiplied by `d`. The result is always dense column-major.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m * 0.5f // => [[0.5, 1.0], [1.5, 2.0]]
      * }}}
      */
    def *(d: Float): Matrix[Float] =
      val out = m.deepCopy
      out.*=(d)
      out

    end *

    /** A new matrix with `d` added to every element. The result is always dense column-major.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m + 0.5f // => [[1.5, 2.5], [3.5, 4.5]]
      * }}}
      */
    def +(d: Float): Matrix[Float] =
      val out = m.deepCopy
      out.+=(d)
      out
    end +

    /** Reduces each column (`dim` 0) or each row (`dim` 1) to one value with `op`, for [[max]], [[min]], [[sum]] and
      * [[product]].
      *
      * Both loops below read through the offset and strides, so they are valid for any layout, dense or strided,
      * row-major or column-major, and need no `hasSimpleContiguousMemoryLayout` guard. They combine elements in
      * different orders, which is correct because `op` is commutative and associative, apart from rounding in `+` and
      * `*`.
      *
      * @param initial
      *   the identity of `op`, which is also the result for a row or column without elements
      * @throws vecxt.InvalidDimensionException
      *   if `dim` is not 0 or 1
      */
    private inline def reduceAlongDimension(
        dim: DimensionExtender,
        inline op: (Float, Float) => Float,
        inline initial: Float
    ): Matrix[Float] =
      val whichDim = dim.asInt
      val newShape = m.shape match
        case (r, _) if whichDim == 1 => (r, 1)
        case (_, c) if whichDim == 0 => (1, c)
        case _                       => throw InvalidDimensionException(whichDim)

      val newArr = new Array[Float](newShape._1 * newShape._2)

      java.util.Arrays.fill(newArr, initial)
      val l = m.layout
      // Each output slot reduces along one axis. When that axis is the one `foreach2D` walks innermost, every element
      // would read-modify-write the same `newArr` slot: one dependency chain, carried through memory. Reduce each slot
      // locally instead, stepping along the reduced axis by its stride, with four independent accumulators. In the
      // other direction consecutive elements already update different slots, so `foreach2D` is kept.
      val chained = if whichDim == 1 then l.unitStrideAxis == 1 else l.unitStrideAxis != 1
      if chained then
        val raw = m.raw
        val nRed: Int = if whichDim == 1 then l.cols else l.rows
        val outStride = if whichDim == 1 then l.rowStride else l.colStride
        val s = if whichDim == 1 then l.colStride else l.rowStride
        val bound4 = nRed - (nRed % 4)
        var k = 0
        while k < newArr.length do
          var p = l.offset + k * outStride
          var a0 = initial
          var a1 = initial
          var a2 = initial
          var a3 = initial
          var t = 0
          while t < bound4 do
            a0 = op(a0, raw(p))
            a1 = op(a1, raw(p + s))
            a2 = op(a2, raw(p + 2 * s))
            a3 = op(a3, raw(p + 3 * s))
            p += 4 * s
            t += 4
          end while
          var r = op(op(a0, a1), op(a2, a3))
          while t < nRed do
            r = op(r, raw(p))
            p += s
            t += 1
          end while
          newArr(k) = r
          k += 1
        end while
      else
        l.foreach2D { (i, j) =>
          val idx = l.linearIndex(i, j)
          if whichDim == 1 then newArr(i) = op(newArr(i), m.raw(idx))
          end if
          if whichDim == 0 then newArr(j) = op(newArr(j), m.raw(idx))
          end if
        }
      end if

      Matrix[Float](newArr, newShape)
    end reduceAlongDimension

    /** The largest element of each row or of each column, as a matrix with one column or one row.
      *
      * `dim` is a name or a number:
      *   - `Dimension.Rows` gives one value for each row, as an `m.rows` by 1 matrix, and `Dimension.Cols` gives one
      *     value for each column, as a 1 by `m.cols` matrix.
      *   - A number is NumPy's `axis`, which is the one that disappears. So 0 is the same as `Dimension.Cols`, and 1 is
      *     the same as `Dimension.Rows`.
      *
      * A NaN makes the result for its row or column NaN. Without any elements, the result is negative infinity. `m.max`
      * without an argument is the largest element of the whole matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 5.0f, 3.0f), Array(4.0f, 2.0f, -6.0f))
      * m.max(Dimension.Rows) // => [[5.0], [4.0]]
      * m.max(Dimension.Cols) // => [[4.0, 5.0, 3.0]]
      * m.max(0) // => [[4.0, 5.0, 3.0]]
      * m.max(2) // throws InvalidDimensionException
      * }}}
      *
      * @throws vecxt.InvalidDimensionException
      *   if `dim` is not 0 or 1
      */
    @targetName("floatMatrixMax")
    def max(dim: DimensionExtender): Matrix[Float] =
      reduceAlongDimension(dim, math.max, Float.NegativeInfinity)
    end max

    /** The smallest element of each row (`Dimension.Rows` or 1) or of each column (`Dimension.Cols` or 0). See [[max]]
      * for the shape of the result.
      *
      * A NaN makes the result for its row or column NaN. Without any elements, the result is positive infinity.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 5.0f, 3.0f), Array(4.0f, 2.0f, -6.0f))
      * m.min(Dimension.Rows) // => [[1.0], [-6.0]]
      * m.min(Dimension.Cols) // => [[1.0, 2.0, -6.0]]
      * }}}
      *
      * @throws vecxt.InvalidDimensionException
      *   if `dim` is not 0 or 1
      */
    @targetName("floatMatrixMin")
    def min(dim: DimensionExtender): Matrix[Float] =
      reduceAlongDimension(dim, math.min, Float.PositiveInfinity)
    end min

    /** The sum of each row (`Dimension.Rows` or 1) or of each column (`Dimension.Cols` or 0). See [[max]] for the shape
      * of the result. `m.sum` without an argument adds up the whole matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m.sum(Dimension.Rows) // => [[6.0], [15.0]]
      * m.sum(Dimension.Cols) // => [[5.0, 7.0, 9.0]]
      * }}}
      *
      * @throws vecxt.InvalidDimensionException
      *   if `dim` is not 0 or 1
      */
    @targetName("floatMatrixSum")
    def sum(dim: DimensionExtender): Matrix[Float] =
      reduceAlongDimension(dim, _ + _, 0.0f)
    end sum

    /** The product of each row (`Dimension.Rows` or 1) or of each column (`Dimension.Cols` or 0). See [[max]] for the
      * shape of the result. A long product easily overflows a `Float` to infinity, or underflows to zero.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m.product(Dimension.Rows) // => [[6.0], [120.0]]
      * m.product(Dimension.Cols) // => [[4.0, 10.0, 18.0]]
      * }}}
      *
      * @throws vecxt.InvalidDimensionException
      *   if `dim` is not 0 or 1
      */
    @targetName("floatMatrixProduct")
    def product(dim: DimensionExtender): Matrix[Float] =
      reduceAlongDimension(dim, _ * _, 1.0f)
    end product

  end extension

  /** Scalar-left operators, the `Float` counterpart of `DoubleMatrix`'s `extension (d: Double)`. `*` / `+` / `*=` /
    * `+=` are commutative, so they delegate to the scalar-right forms on `Matrix[Float]` above; `-` / `/` / `-=` / `/=`
    * are not, so each needs its own body computing `d op m(i, j)` rather than `m(i, j) op d`.
    *
    * Layout policy for the allocating `-` / `/`: identical to `Matrix[Float]#*(d: Float)` and to the `Double`
    * equivalents — the dense-contiguous fast path wraps the transformed array with `m.layout`, so the result keeps
    * `m`'s own orientation, and the general path materialises row-major when `m`'s unit-stride axis is columns and
    * column-major otherwise (including when `m` has no unit-stride axis at all).
    */
  extension (d: Float)
    /** A new matrix with every element multiplied by `d`. The same as `m * d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f * m // => [[2.0, 4.0], [8.0, 16.0]]
      * }}}
      */
    def *(m: Matrix[Float]): Matrix[Float] = m * d

    /** A new matrix with `d` added to every element. The same as `m + d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f + m // => [[3.0, 4.0], [6.0, 10.0]]
      * }}}
      */
    def +(m: Matrix[Float]): Matrix[Float] = m + d

    /** Elementwise `d - m(i, j)`. Not `m - d`: subtraction isn't commutative, so this can't delegate like `*` / `+`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f - m // => [[1.0, 0.0], [-2.0, -6.0]]
      * }}}
      */
    def -(m: Matrix[Float]): Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.floatarrays.-(d)(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = d - m.raw(srcIdx)
        }
        if asRowMajor then Matrix[Float](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Float](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
      end if
    end -

    /** Elementwise `d / m(i, j)`. Not `m / d`: division isn't commutative either. This is not a matrix inverse. Zeros
      * in `m` give infinities, or NaN if `d` is also zero.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f / m // => [[2.0, 1.0], [0.5, 0.25]]
      * }}}
      */
    def /(m: Matrix[Float]): Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.floatarrays./(d)(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = d / m.raw(srcIdx)
        }
        if asRowMajor then Matrix[Float](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Float](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
      end if
    end /

    /** Multiplies every element of `m` by `d`, in place. The matrix on the right is what changes, not `d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f *= m
      * m // => [[2.0, 4.0], [8.0, 16.0]]
      * }}}
      *
      * @throws vecxt.UnsupportedLayoutException
      *   if `m` is a broadcast matrix, whose elements share storage
      */
    def *=(m: Matrix[Float]): Unit = m *= d

    /** Adds `d` to every element of `m`, in place. The matrix on the right is what changes, not `d`.
      *
      * It delegates: `Matrix[Float]#+=(n: Float)` above is already the stride-aware SIMD implementation, and addition
      * is commutative, so there is nothing scalar-left-specific to do.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f += m
      * m // => [[3.0, 4.0], [6.0, 10.0]]
      * }}}
      *
      * @throws vecxt.UnsupportedLayoutException
      *   if `m` is a broadcast matrix, whose elements share storage
      */
    def +=(m: Matrix[Float]): Unit = m += d

    /** Replaces every element of `m` with `d - m(i, j)`, in place. The matrix on the right is what changes, not `d`.
      *
      * `d -= m` and `d /= m` cannot delegate to `m -= d` and `m /= d`, which have the operands the other way round.
      * Dense contiguous layouts walk `m.raw` straight through; anything else goes element-by-element via `linearIndex`,
      * which skips padding and honours arbitrary strides and offsets. No SIMD here yet — mirrors the `Double` versions
      * in `src/doublematrix.scala`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f -= m
      * m // => [[1.0, 0.0], [-2.0, -6.0]]
      * }}}
      *
      * @throws vecxt.UnsupportedLayoutException
      *   if `m` is a broadcast matrix, whose elements share storage
      */
    @HotPath
    def -=(m: Matrix[Float]): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then
        var i = 0
        while i < m.raw.length do
          m.raw(i) = d - m.raw(i)
          i += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = d - m.raw(idx)
        }
      end if
    end -=

    /** Replaces every element of `m` with `d / m(i, j)`, in place. The matrix on the right is what changes, not `d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f /= m
      * m // => [[2.0, 1.0], [0.5, 0.25]]
      * }}}
      *
      * @throws vecxt.UnsupportedLayoutException
      *   if `m` is a broadcast matrix, whose elements share storage
      */
    @HotPath
    def /=(m: Matrix[Float]): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then
        var i = 0
        while i < m.raw.length do
          m.raw(i) = d / m.raw(i)
          i += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = d / m.raw(idx)
        }
      end if
    end /=

  end extension

end JvmFloatMatrix

/** Cross-compilation stubs — the real implementations live in `src-js/floatmatrix.scala` and
  * `src-native/floatmatrix.scala`. `all` exports both names on every platform, so both have to exist here too. Same
  * arrangement `JvmDoubleMatrix`/`JsDoubleMatrix`/`NativeDoubleMatrix` already use. On the JVM, use [[JvmFloatMatrix]].
  */
object NativeFloatMatrix:

end NativeFloatMatrix

/** Cross-compilation stub, empty on the JVM for the same reason as [[NativeFloatMatrix]]. Use [[JvmFloatMatrix]].
  */
object JsFloatMatrix
