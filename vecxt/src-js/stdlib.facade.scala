package vecxt

import scala.scalajs.js
import scala.scalajs.js.annotation.JSImport
import scala.scalajs.js.typedarray.Float32Array
import scala.scalajs.js.typedarray.Float64Array

/** The BLAS level 1 routines of `@stdlib/blas/base`. See [[BlasArrayOps]] for what it offers.
  *
  * For ordinary vector arithmetic use the operations in `vecxt.all`, which take a Scala `Array`. These take a
  * JavaScript typed array, and converting to one copies. An application that uses them needs the npm package
  * `@stdlib/blas` (or `@stdlib/stdlib`).
  *
  * {{{
  * import scala.scalajs.js.typedarray.*
  * vecxt.blas.dnrm2(2, Float64Array.of(3.0, 4.0), 1) // => 5.0
  * }}}
  */
@js.native
@JSImport("@stdlib/blas/base", JSImport.Default)
object blas extends BlasArrayOps

/** The signatures of the routines in [[blas]]. They are vector operations on typed arrays.
  *
  * In each, `N` is the number of elements to process, and a stride is the distance between consecutive ones: 1 for all
  * of them, 2 for every second one. `N` and the strides are not checked against the length of the array.
  */
@js.native
trait BlasArrayOps extends js.Object:
  /** Adds `alpha * x` to `y`, in place.
    *
    * {{{
    * import scala.scalajs.js.typedarray.*
    * val y = Float64Array.of(10.0, 20.0)
    * vecxt.blas.daxpy(2, 2.0, Float64Array.of(1.0, 2.0), 1, y, 1)
    * y.toArray // => [12.0, 24.0]
    * }}}
    */
  def daxpy(N: Int, alpha: Double, x: Float64Array, strideX: Int, y: Float64Array, strideY: Int): Unit =
    js.native

  /** Multiplies `x` by `alpha`, in place.
    *
    * {{{
    * import scala.scalajs.js.typedarray.*
    * val x = Float64Array.of(1.0, 2.0, 3.0)
    * vecxt.blas.dscal(2, 10.0, x, 2) // every second element
    * x.toArray // => [10.0, 2.0, 30.0]
    * }}}
    */
  def dscal(N: Int, alpha: Double, x: Float64Array, strideX: Int): Unit = js.native

  /** The Euclidean norm of `x`.
    *
    * {{{
    * import scala.scalajs.js.typedarray.*
    * vecxt.blas.dnrm2(2, Float64Array.of(3.0, 4.0), 1) // => 5.0
    * }}}
    */
  def dnrm2(N: Int, x: Float64Array, strideX: Int): Double = js.native

  /** The dot product of `x` and `y`, but only to `Float` precision.
    *
    * Caveat: this is the single-precision routine applied to doubles, so about 7 digits of the result are right. Use
    * `dot` on `Array[Double]` instead.
    *
    * {{{
    * import scala.scalajs.js.typedarray.*
    * val x = Float64Array.of(0.1, 0.2)
    * val y = Float64Array.of(3.0, 4.0)
    * vecxt.blas.sdot(2, x, 1, y, 1) == 1.1 // => false
    * math.abs(vecxt.blas.sdot(2, x, 1, y, 1) - 1.1) < 1e-6 // => true
    * }}}
    */
  def sdot(N: Int, x: Float64Array, strideX: Int, y: Float64Array, strideY: Int): Double = js.native

  /** Adds `alpha * x` to `y`, in place. The `Float` form of [[daxpy]].
    *
    * {{{
    * import scala.scalajs.js.typedarray.*
    * val y = Float32Array.of(10.0f, 20.0f)
    * vecxt.blas.saxpy(2, 2.0f, Float32Array.of(1.0f, 2.0f), 1, y, 1)
    * y.toArray // => [12.0, 24.0]
    * }}}
    */
  def saxpy(
      N: Int,
      alpha: Float,
      x: js.typedarray.Float32Array,
      strideX: Int,
      y: js.typedarray.Float32Array,
      strideY: Int
  ): Unit =
    js.native

  /** Multiplies `x` by `alpha`, in place. The `Float` form of [[dscal]].
    *
    * {{{
    * import scala.scalajs.js.typedarray.*
    * val x = Float32Array.of(1.0f, 2.0f)
    * vecxt.blas.sscal(2, 0.5f, x, 1)
    * x.toArray // => [0.5, 1.0]
    * }}}
    */
  def sscal(N: Int, alpha: Float, x: js.typedarray.Float32Array, strideX: Int): Unit = js.native

  /** The Euclidean norm of `x`. The `Float` form of [[dnrm2]].
    *
    * {{{
    * import scala.scalajs.js.typedarray.*
    * vecxt.blas.snrm2(2, Float32Array.of(3.0f, 4.0f), 1) // => 5.0
    * }}}
    */
  def snrm2(N: Int, x: js.typedarray.Float32Array, strideX: Int): Float = js.native

  /** The dot product of `x` and `y`.
    *
    * {{{
    * import scala.scalajs.js.typedarray.*
    * vecxt.blas.sdot(2, Float32Array.of(1.0f, 2.0f), 1, Float32Array.of(3.0f, 4.0f), 1) // => 11.0
    * }}}
    */
  def sdot(N: Int, x: js.typedarray.Float32Array, strideX: Int, y: js.typedarray.Float32Array, strideY: Int): Float =
    js.native

end BlasArrayOps

/** `dgemm( ord, ta, tb, M, N, K, α, A, lda, B, ldb, β, C, ldc )`: the matrix product `C = α*op(A)*op(B) + β*C`, in
  * place.
  *
  * For a `Matrix`, use `@@` or `matmulInPlace!`, which do not go through this routine and need no copy to a typed
  * array.
  *
  * {{{
  * import scala.scalajs.js.typedarray.*
  * val a = Float64Array.of(1.0, 2.0, 3.0, 4.0, 5.0, 6.0) // [[1, 3, 5], [2, 4, 6]] by column
  * val c = new Float64Array(4)
  * vecxt.dgemm("column-major", "no-transpose", "transpose", 2, 2, 3, 1.0, a, 2, a, 2, 0.0, c, 2)
  * c.toArray // => [35.0, 44.0, 44.0, 56.0]
  * }}}
  */
@js.native
@JSImport("@stdlib/blas/base/dgemm/lib", JSImport.Default)
object dgemm extends js.Object:
  /** Writes the product into `c`.
    *
    * @param ord
    *   how all three matrices are stored: `"row-major"` or `"column-major"`
    * @param transA
    *   `"no-transpose"` or `"transpose"`, and the same for `transB`. Any other string throws.
    * @param m
    *   the rows of `op(A)` and of `C`
    * @param n
    *   the columns of `op(B)` and of `C`
    * @param k
    *   the columns of `op(A)`, equal to the rows of `op(B)`
    * @param lda
    *   the distance from one column of `a` to the next, or from one row to the next if `ord` is `"row-major"`. The same
    *   for `ldb` and `ldc`.
    */
  def apply(
      ord: String,
      transA: String,
      transB: String,
      m: Int,
      n: Int,
      k: Int,
      alpha: Double,
      a: Float64Array,
      lda: Int,
      b: Float64Array,
      ldb: Int,
      beta: Double,
      c: Float64Array,
      ldc: Int
  ): Unit = js.native

end dgemm

/** `sgemm( ord, ta, tb, M, N, K, α, A, lda, B, ldb, β, C, ldc )` — `C = α*op(A)*op(B) + β*C`. Single-precision twin of
  * [[dgemm]]; see its scaladoc, which carries over unchanged aside from element type.
  *
  * {{{
  * import scala.scalajs.js.typedarray.*
  * val a = Float32Array.of(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f)
  * val c = new Float32Array(4)
  * vecxt.sgemm("column-major", "no-transpose", "transpose", 2, 2, 3, 1.0f, a, 2, a, 2, 0.0f, c, 2)
  * c.toArray // => [35.0, 44.0, 44.0, 56.0]
  * }}}
  */
@js.native
@JSImport("@stdlib/blas/base/sgemm/lib", JSImport.Default)
object sgemm extends js.Object:
  /** Writes the product into `c`. The parameters are those of [[dgemm]]. */
  def apply(
      ord: String,
      transA: String,
      transB: String,
      m: Int,
      n: Int,
      k: Int,
      alpha: Float,
      a: Float32Array,
      lda: Int,
      b: Float32Array,
      ldb: Int,
      beta: Float,
      c: Float32Array,
      ldc: Int
  ): Unit = js.native

end sgemm

/** `dgemv( order, trans, M, N, α, A, LDA, x, sx, β, y, sy )`: the matrix-vector product `y = α*A*x + β*y`, or
  * `y = α*Aᵀ*x + β*y` when `trans` selects the transpose, in place.
  *
  * For a `Matrix`, use `m * vec`, which does not go through this routine.
  *
  * {{{
  * import scala.scalajs.js.typedarray.*
  * val a = Float64Array.of(1.0, 2.0, 3.0, 4.0, 5.0, 6.0) // [[1, 3, 5], [2, 4, 6]] by column
  * val y = new Float64Array(2)
  * vecxt.dgemv("column-major", "no-transpose", 2, 3, 1.0, a, 2, Float64Array.of(1.0, 0.0, 1.0), 1, 0.0, y, 1)
  * y.toArray // => [6.0, 8.0]
  * }}}
  */
@js.native
@JSImport("@stdlib/blas/base/dgemv/lib", JSImport.Default)
object dgemv extends js.Object:
  /** Writes the product into `c`.
    *
    * @param ord
    *   how `a` is stored: `"row-major"` or `"column-major"`
    * @param transA
    *   `"no-transpose"` or `"transpose"`
    * @param m
    *   the rows of `a`, before any transpose
    * @param n
    *   the columns of `a`, before any transpose
    * @param lda
    *   the distance from one column of `a` to the next, or from one row to the next if `ord` is `"row-major"`
    * @param b
    *   the vector `x`
    * @param ldb
    *   the stride of `x`
    * @param c
    *   the vector `y`, which is overwritten
    * @param ldc
    *   the stride of `y`
    */
  def apply(
      ord: String,
      transA: String,
      m: Int,
      n: Int,
      alpha: Double,
      a: Float64Array,
      lda: Int,
      b: Float64Array,
      ldb: Int,
      beta: Double,
      c: Float64Array,
      ldc: Int
  ): Unit = js.native

end dgemv

/** `sgemv( order, trans, M, N, α, A, LDA, x, sx, β, y, sy )` — `y = α*A*x + β*y`, or `y = α*Aᵀ*x + β*y` when `trans`
  * selects the transpose.
  *
  * Single-precision twin of [[dgemv]], and the same shape: `order` describes how `A` is laid out in memory, so a row-
  * or column-major operand can be expressed through `order` and `lda`, with `"no-transpose"` throughout. The parameter
  * names below follow stdlib's own signature — `x`/`sx` and `y`/`sy` are the vector and its stride, not a second and
  * third matrix, which the `b`/`ldb`/`c`/`ldc` naming carried over into [[dgemv]] rather obscures.
  *
  * {{{
  * import scala.scalajs.js.typedarray.*
  * val a = Float32Array.of(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f)
  * val y = new Float32Array(2)
  * vecxt.sgemv("row-major", "no-transpose", 2, 3, 1.0f, a, 3, Float32Array.of(1.0f, 0.0f, 1.0f), 1, 0.0f, y, 1)
  * y.toArray // => [4.0, 10.0]
  * }}}
  */
@js.native
@JSImport("@stdlib/blas/base/sgemv/lib", JSImport.Default)
object sgemv extends js.Object:
  /** Writes the product into `y`.
    *
    * @param lda
    *   the distance from one column of `a` to the next, or from one row to the next if `order` is `"row-major"`
    * @param sx
    *   the stride of `x`
    * @param sy
    *   the stride of `y`
    */
  def apply(
      order: String,
      trans: String,
      m: Int,
      n: Int,
      alpha: Float,
      a: Float32Array,
      lda: Int,
      x: Float32Array,
      sx: Int,
      beta: Float,
      y: Float32Array,
      sy: Int
  ): Unit = js.native

end sgemv
