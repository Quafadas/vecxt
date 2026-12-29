package vecxt

import scala.reflect.ClassTag

import vecxt.broadcast.*
import vecxt.ndarray.*

object NDArrayWhere:

  /** Element-wise conditional: where(condition, x, y) → result where result(i) = x(i) if condition(i) else y(i). All
    * three must have the same shape.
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

  /** Scalar x variant: where(condition, x, y) with scalar x. */
  inline def where[A: ClassTag](
      condition: NDArray[Boolean],
      x: A,
      y: NDArray[A]
  ): NDArray[A] =
    val xs = new Array[A](1)
    xs(0) = x
    where(condition, stretched(xs, condition), y)
  end where

  /** Scalar y variant: where(condition, x, y) with scalar y. */
  inline def where[A: ClassTag](
      condition: NDArray[Boolean],
      x: NDArray[A],
      y: A
  ): NDArray[A] =
    val ys = new Array[A](1)
    ys(0) = y
    where(condition, x, stretched(ys, condition))
  end where

  /** Scalar x and y variant: where(condition, x, y) with scalar x and y. */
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

  /** The one element of `value`, repeated over the shape of `like`. */
  private[vecxt] def stretched[A](value: Array[A], like: NDArray[?]): NDArray[A] =
    mkNDArray(value, like.shape, new Array[Int](like.ndim), 0)

end NDArrayWhere
