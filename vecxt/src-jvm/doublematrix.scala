package vecxt

import scala.reflect.ClassTag

import vecxt.all.*
import vecxt.annotations.AllocFree

import dev.ludovic.netlib.blas.JavaBLAS.getInstance as blas
import jdk.incubator.vector.*

object JvmDoubleMatrix:
  export vecxt.DoubleMatrixPlatformGuards.*
  export vecxt.DoubleMatmulGuards.*

  private final val spd = DoubleVector.SPECIES_PREFERRED
  private final val spdl = spd.length()

  private final val sp_int_doubleLanes =
    VectorSpecies.of(java.lang.Integer.TYPE, VectorShape.forBitSize(spdl * Integer.SIZE));

  extension (m: Matrix[Double]) // inline def /(n: Double): Matrix[Double] =
    //   Matrix(vecxt.arrays./(m.raw)(n), m.shape)

    /** Writes `alpha * (m @@ b) + beta * c` into `c` in place, via BLAS `dgemm`.
      *
      * `c` must already be shaped `(m.rows, b.cols)` and dense column-major — `ldc` is hardcoded to `m.rows` below, and
      * `dgemm` also reads `c` when `beta != 0`, so any other shape or layout would be silently written to (or read
      * from) incorrectly rather than rejected. Use `matmul`/`@@` instead if you don't already have a conforming `c` to
      * write into; they allocate one for you.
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
      * This is the kernel; [[*]] is the allocating wrapper over it. `beta` is only meaningful here, where the
      * destination comes from the caller and may already hold something worth accumulating onto.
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
      * Unlike `matmulInPlace!` this does not reject a `y` aliasing `m.raw`; `dgemv` assumes they do not overlap, so
      * passing a `y` that shares storage with `m` is undefined and not checked for here.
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

    /** Matrix-vector product: returns `alpha * (m @@ vec)` as a fresh `Array[Double]` of length `m.rows`.
      *
      * A wrapper over [[*=]] — see there for how every memory layout is handled. It allocates the destination and
      * passes `beta = 0`, which is what makes this the safe form: with `beta` zero the destination is written without
      * being read, so the fresh array's contents cannot contribute to the result. There is deliberately no `beta`
      * parameter, because on a destination this method owns there is nothing for it to accumulate onto — it would be
      * inert whatever the caller passed. Use [[*=]] when accumulation is the point.
      *
      * @param vec
      *   the vector to multiply by; must have length `m.cols`
      * @return
      *   a new array of length `m.rows`
      */
    def *(vec: Array[Double], alpha: Double = 1.0): Array[Double] =
      val out = Array.ofDim[Double](m.rows)
      m.*=(vec, out, alpha, 0.0)
      out
    end *

    def >=(d: Double): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.doublearrays.>=(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) >= d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    def >(d: Double): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.doublearrays.>(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) > d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    def <=(d: Double): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.doublearrays.<=(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) <= d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    def <(d: Double): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.doublearrays.<(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) < d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** Adds the elements of this vector to the matrix with broadcasting behavior.
      *
      * Depending on the matrix's memory layout:
      *   1. If `rowStride == 1`, the elements of the vector are broadcasted down each column and added.
      *   2. If `colStride == 1`, the elements of the vector are added to each row directly.
      *   3. Otherwise, a fallback mechanism is used.
      *
      * @param arr
      *   The vector to be added to the matrix.
      * @param boundsCheck
      *   Whether to perform bounds checking on the vector length.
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

    /** Per-column fused multiply-add: `out(i, j) = m(i, j) * multiply(j) + add(j)`, as a fresh dense column-major
      * matrix.
      *
      * A column scale and a column broadcast-add in one pass: `m` is read once and the result written once, where
      * `copy`, `+= arr` and a column scale would each make a full pass. Reference BLAS has no equivalent - `dscal` per
      * column scales but cannot add, and `A * diag(x)` routines (`dgmm`) likewise stop at the multiply.
      *
      * When `rowStride == 1` each column is a contiguous run and is processed with `DoubleVector.fma` against two
      * broadcast lanes; any other layout (row-major, transposed or doubly-strided views) falls back to the shared
      * scalar loop in [[FmaCols.loop]]. The input is never modified.
      *
      * @param multiply
      *   one multiplier per column; must have length `m.cols`
      * @param add
      *   one addend per column; must have length `m.cols`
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

object NativeDoubleMatrix:

end NativeDoubleMatrix
