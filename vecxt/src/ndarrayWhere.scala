package vecxt

import scala.reflect.ClassTag

import vecxt.broadcast.*
import vecxt.ndarray.*

/** Choosing between two values, element by element, with a mask.
  *
  * `where` always allocates. The result is dense and column-major, and shares no memory with its arguments, which may
  * have any layout.
  */
object NDArrayWhere:

  /** The element of `x` where `condition` is true, and the element of `y` where it is false.
    *
    * {{{
    * val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    * where(a > 2.0, a, a * 10.0) // => [[10.0, 20.0, 3.0], [4.0, 5.0, 6.0]]
    * where(a > 2.0, a, a.T) // throws ShapeMismatchException
    * }}}
    *
    * All three must have the same shape. They are not broadcast, not even a 0-d array: call `broadcastTo` first.
    *
    * {{{
    * val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    * val perColumn = NDArray(Array(7.0, 8.0, 9.0), Array(3))
    * where(a > 2.0, a, perColumn.broadcastTo(a.shape)) // => [[7.0, 8.0, 3.0], [4.0, 5.0, 6.0]]
    * }}}
    *
    * Both arrays are worked out in full before the choice. That is harmless for `where(a > 0.0, a.log, zeros)`, as the
    * NaNs are not chosen, but dividing by an `Int` array that holds a zero still throws.
    *
    * {{{
    * val a = NDArray(Array(6, 8), Array(2))
    * val b = NDArray(Array(3, 0), Array(2))
    * where(b !:= 0, a / b, a) // throws ArithmeticException
    * }}}
    *
    * @throws vecxt.broadcast.ShapeMismatchException
    *   if the three shapes are not the same
    */
  def where[A: ClassTag](
      condition: NDArray[Boolean],
      x: NDArray[A],
      y: NDArray[A]
  ): NDArray[A] =
    if !sameShape(condition.shape, x.shape) || !sameShape(condition.shape, y.shape) then
      throw ShapeMismatchException(
        "where requires all operands to have the same shape: " +
          s"condition=[${condition.shape.mkString(",")}], x=[${x.shape.mkString(",")}], y=[${y.shape.mkString(",")}]."
      )
    end if
    val out = new Array[A](condition.numel)
    WhereKernel(condition, x, y, out)
    mkNDArray(out, condition.shape.clone(), colMajorStrides(condition.shape), 0)
  end where

  // The scalar variants stay `inline` only so that storing the scalar sees a concrete `A` and does not box it.

  /** The number `x` where `condition` is true, and the element of `y` where it is false.
    *
    * {{{
    * val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    * where(a > 2.0, 0.0, a) // => [[1.0, 2.0, 0.0], [0.0, 0.0, 0.0]]
    * }}}
    *
    * `x` must have exactly the element type of `y`. `where(mask, 0, a)` with an `NDArray[Double]` compiles, but
    * currently picks the variant for two single values, and gives an array that holds the number 0 and the whole of `a`
    * as elements. Write `0.0`.
    *
    * {{{
    * val a = NDArray(Array(1.0, 2.0), Array(2))
    * where(a > 1.0, 0, a) // => [[1.0, 2.0], 0]
    * }}}
    *
    * @throws vecxt.broadcast.ShapeMismatchException
    *   if `condition` and `y` differ in shape
    */
  inline def where[A: ClassTag](
      condition: NDArray[Boolean],
      x: A,
      y: NDArray[A]
  ): NDArray[A] =
    val xs = new Array[A](1)
    xs(0) = x
    where(condition, stretched(xs, condition), y)
  end where

  /** The element of `x` where `condition` is true, and the number `y` where it is false.
    *
    * {{{
    * val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    * where(a > 2.0, a, 0.0) // => [[0.0, 0.0, 3.0], [4.0, 5.0, 6.0]]
    * }}}
    *
    * @throws vecxt.broadcast.ShapeMismatchException
    *   if `condition` and `x` differ in shape
    */
  inline def where[A: ClassTag](
      condition: NDArray[Boolean],
      x: NDArray[A],
      y: A
  ): NDArray[A] =
    val ys = new Array[A](1)
    ys(0) = y
    where(condition, x, stretched(ys, condition))
  end where

  /** `x` where `condition` is true, and `y` where it is false.
    *
    * {{{
    * val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    * where(a > 2.0, 1.0, -1.0) // => [[-1.0, -1.0, 1.0], [1.0, 1.0, 1.0]]
    * }}}
    *
    * Give both values the same type. `where(mask, 1.0, 2)` is not an `NDArray[Double]`: its elements are boxed, and a
    * mixture of `Double` and `Int`.
    */
  inline def where[A: ClassTag](
      condition: NDArray[Boolean],
      x: A,
      y: A
  ): NDArray[A] =
    val xs = new Array[A](1)
    xs(0) = x
    val ys = new Array[A](1)
    ys(0) = y
    where(condition, stretched(xs, condition), stretched(ys, condition))
  end where

  /** The one element of `value`, repeated over the shape of `like`. A view: every stride is 0. */
  private[vecxt] def stretched[A](value: Array[A], like: NDArray[?]): NDArray[A] =
    mkNDArray(value, like.shape, new Array[Int](like.ndim), 0)

end NDArrayWhere
