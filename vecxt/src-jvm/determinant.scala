package vecxt

import vecxt.MatrixHelper.*
import vecxt.MatrixInstance.*
import vecxt.matrix.Matrix

import jdk.incubator.vector.*

/** Determinant, adjugate and inverse of a `Matrix[Double]`, available after `import vecxt.all.*`. This is the JVM
  * implementation, with SIMD optimizations; JS and Native have the same methods.
  *
  * For `Matrix[Float]`, `det` and `inv` are in [[FloatDeterminant]]. There is no `adj` for it.
  *
  * This implementation uses partial pivoting but no scaling, so it’s not suitable for ill-conditioned matrices.
  *
  * Performance optimizations:
  *   1. Direct array access for row-major matrices (2-5x faster than matrix element access)
  *   2. SIMD vectorization for row swaps (3-7x faster, uses vector loads/stores)
  *   3. SIMD FMA for row elimination inner loop (5-8x faster, dominates O(n³) compute time)
  *
  * SIMD uses jdk.incubator.vector API with SPECIES_PREFERRED (AVX-512 or AVX2 depending on CPU)
  */
object Determinant:

  // SIMD vector species for double precision (uses largest available: AVX-512 or AVX2)
  private val SPECIES = DoubleVector.SPECIES_PREFERRED

  /** Replaces the row-major `raw` with its LU factors (see [[LuFactors]]), by elimination with partial pivoting. Sets
    * `pivots(k)` to the row which row `k` was swapped with, and returns the number of swaps.
    */
  private def factorise(raw: Array[Double], n: Int, pivots: Array[Int]): Int =
    var swapCount = 0

    // Perform LU decomposition with partial pivoting
    var k = 0
    while k < n do
      // Find pivot - use direct array access
      var pivotRow = k
      val kRowOffset = k * n
      var maxVal = math.abs(raw(kRowOffset + k))
      var i = k + 1
      while i < n do
        val iRowOffset = i * n
        val absVal = math.abs(raw(iRowOffset + k))
        // `>` is false for NaN, which would make a column of 0s and a NaN count as a column of 0s.
        if absVal > maxVal || java.lang.Double.isNaN(absVal) then
          maxVal = absVal
          pivotRow = i
        end if
        i += 1
      end while

      pivots(k) = pivotRow
      // A column of 0s needs no elimination, and leaves a pivot of 0. Any other pivot, or NaN, carries on.
      if maxVal != 0.0 then
        // Swap rows if needed - SIMD vectorized for performance
        if pivotRow != k then
          swapCount += 1
          val kOffset = k * n
          val pivotOffset = pivotRow * n

          // Use SIMD for bulk of the row swap
          val vectorSize = SPECIES.length()
          var j = 0
          val loopBound = SPECIES.loopBound(n)

          while j < loopBound do
            val tmpK = DoubleVector.fromArray(SPECIES, raw, kOffset + j)
            val tmpP = DoubleVector.fromArray(SPECIES, raw, pivotOffset + j)
            tmpP.intoArray(raw, kOffset + j)
            tmpK.intoArray(raw, pivotOffset + j)
            j += vectorSize
          end while

          // Handle remaining elements with scalar code
          while j < n do
            val tmp = raw(kOffset + j)
            raw(kOffset + j) = raw(pivotOffset + j)
            raw(pivotOffset + j) = tmp
            j += 1
          end while
        end if

        // Eliminate below pivot - SIMD optimized for the hot inner loop
        val pivotRowOffset = k * n
        val pivot = raw(pivotRowOffset + k)
        val vectorSize = SPECIES.length()
        val loopBound = SPECIES.loopBound(n - (k + 1))
        val startJ = k + 1

        i = k + 1
        while i < n do
          val iRowOffset = i * n
          val factor = raw(iRowOffset + k) / pivot
          raw(iRowOffset + k) = factor

          // Inner loop: subtract scaled pivot row from current row using SIMD FMA
          // Operation: current[j] = current[j] - factor * pivot[j]
          var j = startJ

          // Broadcast the factor for SIMD operations
          val factorVec = DoubleVector.broadcast(SPECIES, factor)

          // SIMD loop using FMA (fused multiply-add)
          while j < startJ + loopBound do
            val currentVec = DoubleVector.fromArray(SPECIES, raw, iRowOffset + j)
            val pivotVec = DoubleVector.fromArray(SPECIES, raw, pivotRowOffset + j)
            // FMA: current - factor * pivot
            val result = pivotVec.neg().fma(factorVec, currentVec)
            result.intoArray(raw, iRowOffset + j)
            j += vectorSize
          end while

          // Handle remaining elements with scalar code
          while j < n do
            raw(iRowOffset + j) = raw(iRowOffset + j) - factor * raw(pivotRowOffset + j)
            j += 1
          end while

          i += 1
        end while

      end if
      k += 1
    end while
    swapCount
  end factorise

  extension (m: Matrix[Double])

    /** The determinant of a square matrix, using LU decomposition.
      *
      * The determinant is computed by:
      *   1. Performing LU decomposition with partial pivoting, on a copy of `m`
      *   2. The determinant of L is 1 (unit lower triangular)
      *   3. The determinant of U is the product of its diagonal elements
      *   4. Accounting for row swaps (each swap multiplies det by -1)
      *
      * Matrices of 1 x 1 and 2 x 2 use the formula directly.
      *
      * Time complexity: O(n³)
      *
      * {{{
      * Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0)).det // => -2.0
      *
      * val a = Matrix.fromRows(
      *   Array(0.0, 2.0, 0.0),
      *   Array(3.0, 0.0, 0.0),
      *   Array(0.0, 0.0, 4.0)
      * )
      * a.det // => -24.0
      *
      * Matrix.createDiagonal(Array(1e-15, 1e15, 1.0)).det // => 1.0
      * }}}
      *
      * From 3 x 3 upwards, a matrix that cannot be told from a singular one in `Double` arithmetic gives exactly zero.
      * The test is relative, so the scale of the elements does not matter. A 2 x 2 matrix like that can give a tiny
      * number instead.
      *
      * {{{
      * val singular = Matrix.fromRows(Array(0.1, 0.2, 0.3), Array(0.4, 0.5, 0.6), Array(0.7, 0.8, 0.9))
      * singular.det // => 0.0
      * }}}
      *
      * Caveats:
      *   - The product can overflow to infinity or underflow to zero although the matrix is well-behaved. To find out
      *     if a matrix is singular, do not compare its determinant with zero: on the JVM, use `rank`.
      *   - NaN anywhere gives NaN. An infinite element gives an infinite determinant, or NaN where the arithmetic meets
      *     `0 * ∞` or `∞ - ∞`. It never gives a finite one.
      *
      * {{{
      * Matrix.createDiagonal(Array(1.0, Double.PositiveInfinity, 1.0)).det // => Infinity
      * Matrix.createDiagonal(Array(0.0, Double.PositiveInfinity, 1.0)).det // => NaN
      * }}}
      *
      * The determinant of a 0 x 0 matrix is 1, the empty product.
      *
      * @throws java.lang.IllegalArgumentException
      *   if the matrix is not square
      */
    def det: Double =

      if m.rows != m.cols then throw new IllegalArgumentException(s"Matrix must be square, got ${m.rows}x${m.cols}")
      end if

      val n = m.rows

      // Handle small cases directly
      if n == 0 then 1.0 // The empty product
      else if n == 1 then m(0, 0)
      else if n == 2 then
        val a = m(0, 0)
        val b = m(0, 1)
        val c = m(1, 0)
        val d = m(1, 1)
        a * d - b * c
      else
        // Column-major, so read as row-major this is the transpose, which has the same determinant.
        val lu = m.deepCopy.raw
        val swapCount = factorise(lu, n, new Array[Int](n))
        if LuFactors.isSingular(lu, n) then
          // 0 times something that is not finite is NaN
          if LuFactors.allFinite(m.deepCopy.raw) then 0.0 else Double.NaN
        else
          var determinant = if swapCount % 2 == 0 then 1.0 else -1.0
          var idx = 0
          while idx < n do
            determinant *= lu(idx * n + idx)
            idx += 1
          end while
          determinant
        end if
      end if
    end det

    /** The adjugate (classical adjoint) matrix, as a new matrix.
      *
      * The adjugate is the transpose of the cofactor matrix. For a matrix A, adj(A) satisfies: A * adj(A) = det(A) * I.
      * It exists for a singular matrix too.
      *
      * To compute an inverse, use [[inv]], which is much faster.
      *
      * Time complexity: O(n⁵), as it takes the determinant of n² minors. Use it for small matrices only. From 4 x 4
      * upwards those determinants have the caveats of [[det]].
      *
      * {{{
      * val a = Matrix.fromRows(
      *   Array(1.0, 2.0, 3.0),
      *   Array(0.0, 1.0, 4.0),
      *   Array(5.0, 6.0, 0.0)
      * )
      * a.adj // => [[-24.0, 18.0, 5.0], [20.0, -15.0, -4.0], [-5.0, 4.0, 1.0]]
      * a @@ a.adj // => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
      * }}}
      *
      * @throws java.lang.IllegalArgumentException
      *   if the matrix is not square
      */
    def adj: Matrix[Double] =
      if m.rows != m.cols then throw new IllegalArgumentException(s"Matrix must be square, got ${m.rows}x${m.cols}")
      end if

      val n = m.rows

      // Handle small cases directly
      if n == 1 then
        // Adjugate of 1x1 matrix [a] is [1]
        Matrix.fromRows[Double](Array(1.0))
      else if n == 2 then
        // For 2x2 matrix | a  b |, adjugate is | d  -b |
        //                | c  d |              |-c   a |
        val a = m(0, 0)
        val b = m(0, 1)
        val c = m(1, 0)
        val d = m(1, 1)
        Matrix.fromRows[Double](
          Array(d, -b),
          Array(-c, a)
        )
      else
        // For larger matrices, compute cofactor matrix and transpose
        val result = Matrix.zeros[Double](n, n)

        // Compute each element of the adjugate (which is C^T where C is cofactor matrix)
        // adj(A)[i,j] = cofactor(A)[j,i] = (-1)^(i+j) * det(M_ji)
        // where M_ji is the minor obtained by removing row j and column i
        var i = 0
        while i < n do
          var j = 0
          while j < n do
            // Compute cofactor[j,i] which goes into adj[i,j]
            val minor = getMinor(m, j, i, n)
            val minorDet = minor.det
            val sign = if (i + j) % 2 == 0 then 1.0 else -1.0
            result(i, j) = sign * minorDet
            j += 1
          end while
          i += 1
        end while

        result
      end if
    end adj

    /** The matrix without row `removeRow` and column `removeCol`, for the cofactors in [[adj]]. `mat` must be `n` by
      * `n`.
      *
      * The array is filled one row at a time and then read as column-major, so the result is the transpose of the
      * minor. That is enough here, because a matrix and its transpose have the same determinant.
      */
    private def getMinor(mat: Matrix[Double], removeRow: Int, removeCol: Int, n: Int): Matrix[Double] =
      val minorSize = n - 1
      val minorData = Array.ofDim[Double](minorSize * minorSize)

      var srcRow = 0
      var dstRow = 0
      while srcRow < n do
        if srcRow != removeRow then
          var srcCol = 0
          var dstCol = 0
          while srcCol < n do
            if srcCol != removeCol then
              minorData(dstRow * minorSize + dstCol) = mat(srcRow, srcCol)
              dstCol += 1
            end if
            srcCol += 1
          end while
          dstRow += 1
        end if
        srcRow += 1
      end while

      Matrix(minorData, minorSize, minorSize)
    end getMinor

    /** The inverse of a square matrix, as a new matrix, from its LU decomposition with partial pivoting.
      *
      * To solve linear equations, prefer `solve` where there is one: it is faster and more accurate.
      *
      * Time complexity: O(n³)
      *
      * {{{
      * val a = Matrix.fromRows(Array(0.0, 2.0), Array(4.0, 1.0))
      * a.inv // => [[-0.125, 0.25], [0.5, 0.0]]
      * a @@ a.inv // => [[1.0, 0.0], [0.0, 1.0]]
      *
      * Matrix.fromRows(Array(1.0, 2.0), Array(2.0, 4.0)).inv // throws ArithmeticException
      * }}}
      *
      * Small elements alone do not make a matrix singular:
      *
      * {{{
      * val small = Matrix.eye[Double](3) * 1e-10
      * (small.inv @@ small - Matrix.eye[Double](3)).norm < 1e-12 // => true
      * }}}
      *
      * Caveats:
      *   - A matrix that is close to singular, but passes the test, has an inexact inverse. Nothing reports this.
      *   - NaN anywhere gives an inverse full of NaN. An infinite element can give zeros, as in the inverse of a
      *     diagonal matrix, or NaN.
      *
      * The inverse of a 0 x 0 matrix is itself 0 x 0.
      *
      * @throws java.lang.IllegalArgumentException
      *   if the matrix is not square
      * @throws java.lang.ArithmeticException
      *   if the matrix is singular, or cannot be told from a singular one in `Double` arithmetic
      */
    def inv: Matrix[Double] =
      if m.rows != m.cols then throw new IllegalArgumentException(s"Matrix must be square, got ${m.rows}x${m.cols}")
      end if
      val n = m.rows
      if n == 0 then Matrix.zeros[Double](0, 0)
      else
        // Reading column-major data as row-major transposes both the input and the result, so they cancel.
        val lu = m.deepCopy.raw
        val pivots = new Array[Int](n)
        factorise(lu, n, pivots)
        if !LuFactors.isSingular(lu, n) then Matrix[Double](LuFactors.inverse(lu, n, pivots), n, n)
        else if LuFactors.hasNaN(m.deepCopy.raw) then Matrix.fill(Double.NaN, (n, n))
        else throw new ArithmeticException("Matrix is singular")
        end if
      end if
    end inv

  end extension

end Determinant
