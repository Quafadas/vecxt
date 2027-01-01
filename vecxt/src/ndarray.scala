package vecxt

import scala.annotation.publicInBinary
import scala.annotation.targetName

import vecxt.annotations.Thin
import vecxt.rangeExtender.MatrixRange.RangeExtender
import vecxt.rangeExtender.MatrixRange.SliceExtender

object ndarray:

  /** Don't mutate the shape or strides arrays after creating an NDArray. Dervived fields will be wrong.
    *
    * Make a new one
    *
    * @param data
    * @param shape
    * @param strides
    * @param offset
    */
  final class NDArray[A] @publicInBinary() private[ndarray] (
      val data: Array[A],
      val shape: Array[Int],
      val strides: Array[Int],
      val offset: Int
  ):

    val ndim: Int = shape.length

    /** True if this is a 0-dimensional (scalar) NDArray. */
    def isScalar: Boolean = shape.length == 0

    /** Runtime element type of the backing store - `double` for a specialised `NDArray[Double]`, `java.lang.Object` for
      * one whose data got boxed into an `Object[]`.
      *
      * Exists to make specialization observable (vecxt/issues/105). A boxed backing store is the one form of
      * despecialization that is *not* contained: unlike a generic loop, which is merely slow, an `Object[]` is
      * inherited by every downstream consumer of this array, including the Vector API kernels, and nothing later can
      * undo it.
      *
      * Deliberately a `def` here rather than a check in the constructor: `A` is erased by this point, so the
      * constructor cannot know what the component type *ought* to be, and a "must be primitive" assertion would reject
      * legitimate reference element types such as `NDArray[String]`. Asserting it in tests instead also covers whole
      * call chains rather than one construction site - see `specialisation.test.scala`.
      */
    def elementClass: Class[?] = data.getClass.getComponentType

    // Neither `.length` (ScalaRunTime$.array_length on an abstract element type, check C6a) nor `.size` (the same
    // call one frame down inside ArrayOps.size$extension, check C6b) - see genericArray (vecxt/issues/105).
    private val dataLength: Int = genericArray.length(data)

    val numel: Int =
      var prod = 1
      var i = 0
      while i < shape.length do
        prod *= shape(i)
        i += 1
      end while
      prod
    end numel

    def isColMajor: Boolean =
      // Column-major (F-order): strides = [1, shape(0), shape(0)*shape(1), ...]
      // whatever the stride of an axis of length 1, which is never stepped along,
      // and data.length == numel and offset == 0. The last two matter for 0-d views too: they may share a longer array.
      if offset != 0 then false
      else
        var expected = 1
        var result = true
        var i = 0
        while i < strides.length do
          if strides(i) != expected && shape(i) != 1 then result = false
          end if
          expected *= shape(i)
          i += 1
        end while
        result && dataLength == numel

    def isRowMajor: Boolean =
      // Row-major (C-order): strides = [..., shape(n-1), 1]
      if offset != 0 then false
      else
        var expected = 1
        var result = true
        var i = strides.length - 1
        while i >= 0 do
          if strides(i) != expected && shape(i) != 1 then result = false
          end if
          expected *= shape(i)
          i -= 1
        end while
        result && dataLength == numel

    def isContiguous: Boolean = isColMajor || isRowMajor

    def layout: String =
      s"ndim: $ndim, shape: [${shape.mkString(",")}], strides: [${strides.mkString(",")}], offset: $offset, data length: $dataLength"

    // `apply(mask)` and `update(mask, values)` are members, with no `using` clause, because the compiler rewrites
    // `a(mask) += x` to `a(mask) = a(mask) + x` only for members. As extension methods they would not take part.

    /** The elements where `mask` is true, as a new 1-d array, in column-major order. `mask` must have the same shape as
      * this array.
      *
      * The result is a copy, but `a(mask) += x` changes `a`, as do `-=`, `*=` and `/=`: see [[SelectedNDArray]].
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a(a > 1.0) // => [2.0, 3.0]
      * a(a > 1.0) += 10.0
      * a // => [1.0, 12.0, 13.0]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ
      */
    def apply(mask: NDArray[Boolean]): SelectedNDArray[A] = NDArrayBooleanIndexing.select(this, mask)

    /** Sets the elements where `mask` is true to `values`, in column-major order: the order in which `a(mask)` returns
      * them. Changes this array in place, which must be contiguous and have the same shape as `mask`.
      *
      * `values` is 1-d with one element for each true in `mask`, or 0-d, which sets them all to the same value. If it
      * does not fit, nothing is changed.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a(a > 1.0) = NDArray(Array(20.0, 30.0), Array(2))
      * a // => [1.0, 20.0, 30.0]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes of this array and `mask` differ, or `values` does not fit
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    def update(mask: NDArray[Boolean], values: NDArray[A]): Unit =
      NDArrayBooleanIndexing.assignSelected(this, mask, values)

    // The same for selections by position, for as many axes as `a(i, j, k, l)` allows. With only `Range` and `::` the
    // result is a view, on which the in-place operators already do the right thing.

    /** Selects along each axis, as a view: writing to it changes this array. An empty selection is a copy. */
    @targetName("slice2")
    def apply(s0: SliceExtender, s1: SliceExtender): NDArray[A] = ndarrayOps.select(this, Seq(s0, s1))

    /** Selects along each axis, where an `Array[Int]` picks any positions in any order. A view if those are
      * consecutive, else a copy.
      *
      * Either way `a(Array(0, 2), ::) += x` changes `a`, as do `-=`, `*=` and `/=`: see [[SelectedNDArray]]. A position
      * selected twice is changed once.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), Array(3, 2))
      * a(Array(0, 2), ::) += 10.0
      * a // => [[11.0, 14.0], [2.0, 5.0], [13.0, 16.0]]
      * }}}
      */
    @targetName("select2")
    def apply(s0: RangeExtender, s1: RangeExtender): SelectedNDArray[A] = ndarrayOps.select(this, Seq(s0, s1))

    /** Sets the selected elements to `values`, which has the shape of the selection, or is 0-d, which sets them all to
      * the same value. Changes this array in place, which must be contiguous. If `values` does not fit, nothing is
      * changed.
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if `values` does not fit
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("updateSelected2")
    def update(s0: RangeExtender, s1: RangeExtender, values: NDArray[A]): Unit =
      ndarrayOps.assignSelected(this, Seq(s0, s1), values)

    @targetName("slice3")
    def apply(s0: SliceExtender, s1: SliceExtender, s2: SliceExtender): NDArray[A] =
      ndarrayOps.select(this, Seq(s0, s1, s2))

    @targetName("select3")
    def apply(s0: RangeExtender, s1: RangeExtender, s2: RangeExtender): SelectedNDArray[A] =
      ndarrayOps.select(this, Seq(s0, s1, s2))

    @targetName("updateSelected3")
    def update(s0: RangeExtender, s1: RangeExtender, s2: RangeExtender, values: NDArray[A]): Unit =
      ndarrayOps.assignSelected(this, Seq(s0, s1, s2), values)

    @targetName("slice4")
    def apply(s0: SliceExtender, s1: SliceExtender, s2: SliceExtender, s3: SliceExtender): NDArray[A] =
      ndarrayOps.select(this, Seq(s0, s1, s2, s3))

    @targetName("select4")
    def apply(s0: RangeExtender, s1: RangeExtender, s2: RangeExtender, s3: RangeExtender): SelectedNDArray[A] =
      ndarrayOps.select(this, Seq(s0, s1, s2, s3))

    @targetName("updateSelected4")
    def update(s0: RangeExtender, s1: RangeExtender, s2: RangeExtender, s3: RangeExtender, values: NDArray[A]): Unit =
      ndarrayOps.assignSelected(this, Seq(s0, s1, s2, s3), values)

  end NDArray

  /** What `a(mask)` and `a(Array(0, 2), ::)` return: an ordinary `NDArray`, which may be a copy of the selected
    * elements.
    *
    * It has a type of its own only so that `a(mask) += x` can change `a`. The in-place operators do not compile on a
    * `SelectedNDArray`, and the compiler then rewrites `a(mask) += x` to `a(mask) = a(mask) + x`, evaluating `a` and
    * `mask` once.
    *
    * After `val s = a(mask)` there is nothing to rewrite, so `s += x` is a compile error, reported as an ambiguous
    * overload. To change only the copy, give it the type `NDArray`:
    *
    * {{{
    * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
    * val s: NDArray[Double] = a(a > 1.0)
    * s += 10.0
    * s // => [12.0, 13.0]
    * a // => [1.0, 2.0, 3.0]
    * }}}
    *
    * A selection by position is a view if its indices are consecutive, so there use `deepCopy` to be sure of a copy.
    */
  opaque type SelectedNDArray[A] <: NDArray[A] = NDArray[A]

  private[vecxt] object SelectedNDArray:
    def apply[A](a: NDArray[A]): SelectedNDArray[A] = a
  end SelectedNDArray

  object NDArray:

    // The factories are generic in signature only. They allocate `Array[A]` through `ClassTag` and build `Array[Int]`
    // shapes and strides; none of them reads or writes an element. The policy is explicit that these are different
    // questions — "a method taking `using ClassTag[A]` can *allocate* `Array[A]` without `inline`; reading `arr(i)`
    // with `A` abstract still boxes."
    //
    // The two checked overloads expand `strideNDArrayCheck` / `dimNDArrayCheck`, which are safe to bring along: both
    // read the data length through `genericArray.length`, an explicit type test, so neither routes through
    // `ScalaRunTime$.array_length` for an abstract element type. That is what makes de-inlining these two safe
    // rather than a gamble.
    //
    // Primary constructor — full control
    def apply[A](
        data: Array[A],
        shape: Array[Int],
        strides: Array[Int],
        offset: Int = 0
    ): NDArray[A] =
      strideNDArrayCheck(data, shape, strides, offset)
      new NDArray(data, shape, strides, offset)
    end apply

    def empty[A]()(using ct: scala.reflect.ClassTag[A]): NDArray[A] =
      new NDArray(Array.empty[A], Array(0), Array(1), 0)

    // Convenience: column-major from data + shape
    def apply[A](
        data: Array[A],
        shape: Array[Int]
    ): NDArray[A] =
      dimNDArrayCheck(data, shape)
      new NDArray(data, shape, colMajorStrides(shape), 0)
    end apply

    // 1D from flat array
    def fromArray[A](
        data: Array[A]
    ): NDArray[A] =
      new NDArray(data, Array(genericArray.length(data)), Array(1), 0)

    /** Create a 0-dimensional (scalar) NDArray holding a single value. */
    def scalar[A](value: A)(using ct: scala.reflect.ClassTag[A]): NDArray[A] =
      new NDArray(Array(value), Array.emptyIntArray, Array.emptyIntArray, 0)

    def zeros[A](
        shape: Array[Int]
    )(using oz: OneAndZero[A], ct: scala.reflect.ClassTag[A]): NDArray[A] =
      shapeCheck(shape)
      val n = shapeProduct(shape)
      val data = genericArray.filled[A](n, oz.zero)
      new NDArray(data, shape.clone(), colMajorStrides(shape), 0)
    end zeros

    def ones[A](
        shape: Array[Int]
    )(using oz: OneAndZero[A], ct: scala.reflect.ClassTag[A]): NDArray[A] =
      shapeCheck(shape)
      val n = shapeProduct(shape)
      val data = genericArray.filled[A](n, oz.one)
      new NDArray(data, shape.clone(), colMajorStrides(shape), 0)
    end ones

    def fill[A](
        shape: Array[Int],
        value: A
    )(using ct: scala.reflect.ClassTag[A]): NDArray[A] =
      shapeCheck(shape)
      val n = shapeProduct(shape)
      val data = genericArray.filled[A](n, value)
      new NDArray(data, shape.clone(), colMajorStrides(shape), 0)
    end fill

  end NDArray

  extension [A](arr: NDArray[A])
    @Thin
    def shapeArray: Array[Int] = arr.shape
  end extension

  /** Package-private factory — creates NDArray without bounds checking. Used by operations that have already validated
    * invariants (slice, transpose, etc.).
    */
  @Thin
  private[vecxt] def mkNDArray[A](
      data: Array[A],
      shape: Array[Int],
      strides: Array[Int],
      offset: Int
  ): NDArray[A] = new NDArray(data, shape, strides, offset)

  // Compute column-major strides for a given shape
  private[vecxt] def colMajorStrides(shape: Array[Int]): Array[Int] =
    val strides = new Array[Int](shape.length)
    if shape.length > 0 then
      strides(0) = 1
      var i = 1
      while i < shape.length do
        strides(i) = strides(i - 1) * shape(i - 1)
        i += 1
      end while
    end if
    strides
  end colMajorStrides

  // How far one step along each axis of `shape` moves through the column-major result of reducing away `axis`: 0 along
  // `axis` itself, so everything on that axis lands on the same output element.
  private[vecxt] def reducedStrides(shape: Array[Int], axis: Int): Array[Int] =
    val strides = new Array[Int](shape.length)
    var next = 1
    var i = 0
    while i < shape.length do
      if i != axis then
        strides(i) = next
        next *= shape(i)
      end if
      i += 1
    end while
    strides
  end reducedStrides

  // Product of shape elements
  private[vecxt] def shapeProduct(shape: Array[Int]): Int =
    var prod = 1
    var i = 0
    while i < shape.length do
      prod *= shape(i)
      i += 1
    end while
    prod
  end shapeProduct

end ndarray
