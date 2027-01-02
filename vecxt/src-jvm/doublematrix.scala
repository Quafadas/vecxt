package vecxt

import scala.reflect.ClassTag

import vecxt.all.*
import vecxt.annotations.AllocFree

import dev.ludovic.netlib.blas.JavaBLAS.getInstance as blas
import jdk.incubator.vector.*

/** The operations on `Matrix[Double]` that have their own implementation on the JVM: comparisons, masks, in-place
  * addition, and the matrix products, which call BLAS. Use them through `vecxt.all`. [[DoubleMatrix]] has the rest, and
  * describes the rules they share.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
  * m * Array(1.0, 0.0, 1.0) // => [4.0, 10.0]
  * (m >= 4.0).trues // => 3
  * }}}
  */
object JvmDoubleMatrix:
  export vecxt.DoubleMatrixPlatformGuards.*
  export vecxt.DoubleMatmulGuards.*

  private final val spd = DoubleVector.SPECIES_PREFERRED
  private final val spdl = spd.length()

  /** The `Int` vector species with as many lanes as the preferred `Double` one. Gathers and scatters of doubles take
    * their indexes in it.
    */
  private final val sp_int_doubleLanes =
    VectorSpecies.of(java.lang.Integer.TYPE, VectorShape.forBitSize(spdl * Integer.SIZE));

  extension (m: Matrix[Double]) // inline def /(n: Double): Matrix[Double] =
    //   Matrix(vecxt.arrays./(m.raw)(n), m.shape)

    /** Writes `alpha * (m @@ b) + beta * c` into `c` in place, via BLAS `dgemm`.
      *
      * `c` must already be shaped `(m.rows, b.cols)` and dense column-major; any other `c` is rejected. `m` and `b` may
      * have any layout, and one that BLAS cannot describe, such as every second row, is copied first. Use `matmul` or
      * `@@` instead if you don't already have a conforming `c` to write into; they allocate one for you.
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

      val lda = if m.isDenseColMajor then m.rows else m.cols
      val ldb = if b.isDenseColMajor then b.rows else b.cols

      if m.numel == 0 || b.numel == 0 || alpha == 0.0 then
        // Nothing to add up, and BLAS rejects the leading dimension of an empty operand.
        // Not every BLAS skips the operands if `alpha` is zero: OpenBLAS can let a NaN in them through.
        ScaleOutput(c.raw, c.numel, beta)
      else if m.hasSimpleContiguousMemoryLayout && b.hasSimpleContiguousMemoryLayout then
        val mStr = if m.isDenseColMajor then "N" else "T"
        val bStr = if b.isDenseColMajor then "N" else "T"
        blas.dgemm(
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
        // If the matrix has an offset, then a call to blas.dgemm complains.
        // https://github.com/luhenry/netlib/issues/23
        blas.dgemm(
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
        // Preserve m's own orientation: deepCopy defaults to column-major, which would mismatch bmat's
        // orientation whenever m (and hence bmat, per the check above) is dense row-major, sending the
        // `*:*=` below into its slower foreach2D fallback instead of the fast path both were just confirmed to share.
        val copy = m.deepCopy(asRowMajor = m.isDenseRowMajor)
        copy *:*= bmat
        copy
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
        val spd = JvmDoubleMatrix.spd
        val spdl = JvmDoubleMatrix.spdl
        val zero = DoubleVector.zero(spd)
        var i = 0
        while i < spd.loopBound(m.raw.length) do
          val mask = VectorMask.fromArray(spd, bmat.raw, i)
          zero.blend(DoubleVector.fromArray(spd, m.raw, i), mask).intoArray(m.raw, i)
          i += spdl
        end while
        while i < m.raw.length do
          if !bmat.raw(i) then m.raw.update(i, 0.0)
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

    // inline def @@(b: Matrix[Double]): Matrix[Double] = m.matmul(b)

    // inline def *:*=(d: Double): Unit = m.raw.multInPlace(d)

    // TODO: Dim check

    /** Writes `alpha * (m @@ vec) + beta * y` into `y` in place, via BLAS `dgemv`.
      *
      * This is the kernel; `*` is the allocating wrapper over it. `beta` is only meaningful here, where the
      * destination comes from the caller and may already hold something worth accumulating onto.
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
      * ==Layout==
      *
      * `dgemv` addresses `A` as one column-major block described by a single leading dimension — `A(p, q)` lives at
      * `a(offset + p + q * lda)`. A layout is therefore expressible exactly when one of its strides is `1` and the
      * other is a usable leading dimension, and the same `TRANS` trick `matmulInPlace!` already uses for `dgemm`
      * covers both orientations rather than only column-major:
      *
      *   - `rowStride == 1` — the array already is `A` in the form `dgemv` wants, so `TRANS = "N"`, `lda = colStride`,
      *     and the dimensions pass straight through as `(rows, cols)`.
      *   - `colStride == 1` — reading `(p, q)` as `(col, row)` instead makes the very same memory a column-major
      *     `cols x rows` block holding `Aᵀ`, so `TRANS = "T"`, `lda = rowStride`, and the dimensions are handed over
      *     swapped as `(cols, rows)`. `dgemv` then transposes it back and computes `A * vec` as asked.
      *
      * Passing `m.offset` covers submatrix views in both cases, exactly as `matmulInPlace!` does.
      *
      * The `stride >= extent` half of each guard is not decoration. `lda` must be at least the block's row count or
      * BLAS rejects the call, and layouts exist that satisfy `stride == 1` while failing it: a broadcast column
      * (`colStride == 0`) repeats one column across the matrix, and no leading dimension expresses that. Broadcasts,
      * negative strides and doubly-strided views therefore fall to the elementwise loop, which reads through
      * `linearIndex` and is correct for any layout at all. An empty matrix never reaches BLAS, to keep a degenerate
      * shape away from it: the result is then `beta * y`.
      *
      * ==beta == 0==
      *
      * BLAS specifies that when `beta` is zero `y` is *written without being read*, so a destination holding `NaN`,
      * infinities or uninitialised garbage is still valid input. The elementwise fallback branches on that explicitly
      * rather than evaluating `alpha * acc + 0.0 * y(i)`, which would propagate a `NaN` the BLAS path discards — the
      * two must agree on the same inputs, or which branch a layout happens to take becomes observable.
      *
      * For the same reason `alpha == 0` is handled before the layout is looked at. BLAS then reads neither `m` nor
      * `vec`, so a `NaN` in them must not reach `y` through the elementwise loop.
      *
      * `dgemv` assumes that `y` overlaps neither `m.raw` nor `vec`, so passing a `y` that shares storage with either is
      * undefined and not checked for here.
      *
      * The two length checks are written as `if ... then throw` rather than `require(cond, s"...")`. `require` takes
      * its message by name, so the interpolated string becomes a `Function0` capturing both lengths — allocated on
      * every call, including the overwhelmingly common one where the check passes. In a method whose entire reason
      * for existing is to write into a caller-supplied buffer instead of allocating, paying an allocation to describe
      * an error that did not happen is the wrong trade. Written this way the string is only built on the failing
      * path, which is also how `dimCheck` and `dimCheckLen` are shaped. The exception type is unchanged.
      *
      * `@AllocFree` because nothing here allocates once warm: the length checks build their message only on the
      * failing path, the `dgemv` arguments are primitives and arrays, and the elementwise branch touches only
      * primitives. That is the whole point of the method — it takes `y` from the caller precisely so a product can be
      * computed without allocating one. Unlike the array kernels this annotation is otherwise used on, the assertion
      * is partly about netlib rather than about vecxt: `dgemv` is called per operation, so if `JavaBLAS` allocated
      * internally this would not hold. `D1Suite` measures it on both the BLAS and the elementwise branch, which is
      * what keeps that from being an assumption.
      *
      * No `@HotPath`: the per-element work happens inside `dgemv`, not in this method's bytecode, so `FreqInlineSize`
      * is not the budget that governs it. `matmulInPlace!` next door is unannotated for the same reason.
      *
      * @param vec
      *   the vector to multiply by; must have length `m.cols`
      * @param y
      *   the destination, accumulated onto per `beta`; must have length `m.rows`
      * @param beta
      *   the factor for the old contents of `y`. The default of 1 adds to them, unlike
      *   `matmulInPlace!`, whose default of 0 replaces them.
      * @throws java.lang.IllegalArgumentException
      *   if either length is wrong
      */
    // No `@targetName`: it would rename the emitted method, and check A1 resolves an annotation by looking for a
    // method whose bytecode name matches the source name it is written above — `$times$eq` here. Nothing else in the
    // library pairs the two, and the JS and Native `*=` compile without one, so there is no clash it was averting.
    @AllocFree
    def *=(vec: Array[Double], y: Array[Double], alpha: Double = 1.0, beta: Double = 1.0): Unit =
      if vec.length != m.cols then
        throw new IllegalArgumentException(s"Vector length ${vec.length} != expected ${m.cols}")
      end if
      if y.length != m.rows then
        throw new IllegalArgumentException(s"Destination length ${y.length} != expected ${m.rows}")
      end if

      if m.numel == 0 || alpha == 0.0 then
        // `m` and `vec` must not be read if `alpha` is zero, whether BLAS or the loop below would do it.
        ScaleOutput(y, m.rows, beta)
      else if m.rowStride == 1 && m.colStride >= m.rows then
        blas.dgemv("N", m.rows, m.cols, alpha, m.raw, m.offset, m.colStride, vec, 0, 1, beta, y, 0, 1)
      else if m.colStride == 1 && m.rowStride >= m.cols then
        blas.dgemv("T", m.cols, m.rows, alpha, m.raw, m.offset, m.rowStride, vec, 0, 1, beta, y, 0, 1)
      else
        var i = 0
        while i < m.rows do
          var acc = 0.0
          var j = 0
          while j < m.cols do
            acc += m.raw(m.layout.linearIndex(i, j)) * vec(j)
            j += 1
          end while
          y(i) = if beta == 0.0 then alpha * acc else alpha * acc + beta * y(i)
          i += 1
        end while
      end if
    end *=

    /** Matrix-vector product: returns `alpha * (m @@ vec)` as a new array of length `m.rows`.
      *
      * `vec` is treated as a column. For a row vector times a matrix, use `m.T * vec`. Any layout of `m` works.
      *
      * This is a wrapper over `*=` that allocates the destination and passes `beta = 0`, so that the destination is
      * written without being read. There is deliberately no `beta` parameter: on a destination this method owns there
      * is nothing to accumulate onto, so it would be inert whatever the caller passed. Use `*=` when accumulation is
      * the point.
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

    /** True where the element is greater than or equal to `d`, as a new matrix of the same shape. NaN is never greater
      * than or equal to anything, so it gives false.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, Double.NaN, 1.0))
      * m >= 2.0 // => [[false, true, true], [true, false, false]]
      * }}}
      */
    def >=(d: Double): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.doublearrays.>=(m.raw)(d), m.layout)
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
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.doublearrays.>(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) > d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** True where the element is less than or equal to `d`, as a new matrix of the same shape. NaN gives false, so this
      * is not always the opposite of `m > d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, Double.NaN, 1.0))
      * m <= 2.0 // => [[true, true, false], [false, false, true]]
      * }}}
      */
    def <=(d: Double): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.doublearrays.<=(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) <= d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** True where the element is less than `d`, as a new matrix of the same shape. NaN gives false.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, Double.NaN, 1.0))
      * m < 2.0 // => [[true, false, false], [false, false, true]]
      * }}}
      */
    def <(d: Double): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.doublearrays.<(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) < d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** Adds `arr` to every row of the matrix, in place: column `j` gets `arr(j)` added to each of its elements.
      *
      * To add one number per row instead, use the transpose, which is a view of the same elements.
      *
      * It is vectorised if the columns (`rowStride == 1`) or the rows (`colStride == 1`) are contiguous, and falls back
      * to a plain loop otherwise.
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
          while j < spd.loopBound(m.rows) do

            val offsetJ = offsetI + j
            DoubleVector
              .fromArray(
                spd,
                m.raw,
                offsetJ
              )
              .add(
                DoubleVector.broadcast(spd, arr(i))
              )
              .intoArray(
                m.raw,
                offsetJ
              )

            j += spd.length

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
          while i < spd.loopBound(m.cols) do
            val offsetI = offsetJ + i
            DoubleVector
              .fromArray(
                spd,
                m.raw,
                offsetI
              )
              .add(
                DoubleVector.fromArray(spd, arr, i)
              )
              .intoArray(
                m.raw,
                offsetI
              )
            i += spd.length()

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

    /** Per-column fused multiply-add: `out(i, j) = m(i, j) * multiply(j) + add(j)`, as a new dense column-major matrix.
      *
      * A column scale and a column broadcast-add in one pass: `m` is read once and the result written once, where
      * `copy`, `+= arr` and a column scale would each make a full pass. Reference BLAS has no equivalent: `dscal` per
      * column scales but cannot add, and `A * diag(x)` routines (`dgmm`) likewise stop at the multiply.
      *
      * When `rowStride == 1` each column is a contiguous run and is processed with `DoubleVector.fma` against two
      * broadcast lanes; any other layout (row-major, transposed or doubly-strided views) falls back to the shared
      * scalar loop in `FmaCols.loop`. The input is never modified.
      *
      * Caveat: the vectorised path rounds once per element, and the scalar loop rounds the multiplication and the
      * addition separately. The last bits can therefore differ between a matrix and its row-major copy, and from JS and
      * Native.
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
    def fmaCols(multiply: Array[Double], add: Array[Double]): Matrix[Double] =
      if m.rowStride != 1 then FmaCols.loop(m, multiply, add)
      else
        FmaCols.check(m, multiply, add)
        val spd = JvmDoubleMatrix.spd
        val spdl = JvmDoubleMatrix.spdl
        val rows = m.rows
        val bound = spd.loopBound(rows)
        val out = new Array[Double](m.numel)
        var j = 0
        while j < m.cols do
          val src = m.offset + j * m.colStride
          val dst = j * rows
          val mulS = multiply(j)
          val addS = add(j)
          val mul = DoubleVector.broadcast(spd, mulS)
          val ad = DoubleVector.broadcast(spd, addS)
          var i = 0
          while i < bound do
            DoubleVector.fromArray(spd, m.raw, src + i).fma(mul, ad).intoArray(out, dst + i)
            i += spdl
          end while
          while i < rows do
            out(dst + i) = Math.fma(m.raw(src + i), mulS, addS)
            i += 1
          end while
          j += 1
        end while
        Matrix[Double](out, m.rows, m.cols)
      end if
    end fmaCols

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
        // println(s" .offset: ${m.offset}, m.rowStride: ${m.rowStride}, m.colStride: ${m.colStride}")
        // Cache-friendly fallback: iterate with smallest stride in inner loop
        // (m.offset + row * m.rowStride + col * m.colStride
        if m.rowStride <= m.colStride then
          // Row stride is smaller, so iterate rows in inner loop
          val rowStrides = IntVector.zero(sp_int_doubleLanes).addIndex(m.rowStride).toArray
          // println(m.offset)
          // println(s"colStrides: ${rowStrides.mkString(", ")}")
          // println(s"m.raw: ${m.raw.mkString(", ")}")
          // println(s"m.rows: ${m.rows}, m.cols: ${m.cols}")
          // println(s"m.rowStride: ${m.rowStride}, m.colStride: ${m.colStride}")
          var j = 0
          while j < m.cols do
            var i = 0
            val blockIndex = m.offset + j * m.colStride
            val upperBound = sp_int_doubleLanes.loopBound(m.rows)
            while i < upperBound do
              val iBlockIndex = blockIndex + i * m.rowStride
              DoubleVector
                .fromArray(spd, m.raw, iBlockIndex, rowStrides, 0)
                .add(n)
                .intoArray(m.raw, iBlockIndex, rowStrides, 0)
              i += sp_int_doubleLanes.length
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
          val colStrides = IntVector.zero(sp_int_doubleLanes).addIndex(m.colStride).toArray
          // println(m.offset)
          // println(s"colStrides: ${colStrides.mkString(", ")}")
          // println(s"m.raw: ${m.raw.mkString(", ")}")
          // println(s"m.rows: ${m.rows}, m.cols: ${m.cols}")
          // println(s"m.rowStride: ${m.rowStride}, m.colStride: ${m.colStride}")
          var i = 0
          while i < m.rows do
            var j = 0
            val upperBound = sp_int_doubleLanes.loopBound(m.cols)

            val blockIndex = m.offset + i * m.rowStride
            while j < upperBound do
              val jblockIndex = blockIndex + j * m.colStride
              DoubleVector
                .fromArray(spd, m.raw, jblockIndex, colStrides, 0)
                .add(n)
                .intoArray(m.raw, jblockIndex, colStrides, 0)

              j += sp_int_doubleLanes.length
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

  end extension

end JvmDoubleMatrix

/** Empty on the JVM. It is here so that `vecxt.all` can export the same names on every platform; the operations are in
  * [[JvmDoubleMatrix]].
  */
object NativeDoubleMatrix:

end NativeDoubleMatrix
