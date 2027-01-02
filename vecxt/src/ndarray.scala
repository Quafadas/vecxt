package vecxt

import scala.annotation.publicInBinary
import scala.annotation.targetName

import vecxt.annotations.Thin
import vecxt.rangeExtender.MatrixRange.RangeExtender
import vecxt.rangeExtender.MatrixRange.SliceExtender

/** The n-dimensional array type, [[NDArray]], and its factories. */
object ndarray:

  /** An n-dimensional array: a strided view of a flat array.
    *
    * The element at indices `i, j, ...` is `data(offset + i * strides(0) + j * strides(1) + ...)`. Slicing, transposing
    * and broadcasting make a new NDArray that shares `data` and only changes the other three fields, so a write through
    * one is visible in the others.
    *
    * Build one with the factories on the companion, such as `NDArray(data, shape)`. They lay elements out in
    * column-major order, so the first index varies fastest. That is the order of [[matrix.Matrix]], and the opposite of
    * numpy's default.
    *
    * {{{
    * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
    * a // => [[1, 3, 5], [2, 4, 6]]
    * a(1, 0) // => 2
    *
    * val t = a.T
    * t.shape // => [3, 2]
    * t.strides // => [2, 1]
    * t(0, 1) = 20
    * a(1, 0) // => 20
    * }}}
    *
    * In the examples an array is written as nested rows, with the last axis innermost.
    *
    * Don't mutate the shape or strides arrays after creating an NDArray. Derived fields will be wrong. Make a new one.
    *
    * `==` compares references, not elements. The number of elements must fit in an `Int`. A larger shape throws
    * `InvalidNDArray`, even for a broadcast view, which would need no memory.
    *
    * @param data
    *   the backing array, which may hold more elements than this array reaches
    * @param shape
    *   the size of each axis. Empty for a 0-dimensional array, which has one element.
    * @param strides
    *   how far one step along each axis moves through `data`. It may be negative for a reversed axis, and 0 for a
    *   broadcast one.
    * @param offset
    *   the position in `data` of the first element
    */
  final class NDArray[A] @publicInBinary() private[ndarray] (
      val data: Array[A],
      val shape: Array[Int],
      val strides: Array[Int],
      val offset: Int
  ):

    /** The number of axes: 0 for a scalar, 1 for a vector, 2 for a matrix.
      *
      * {{{
      * NDArray.zeros[Double](Array(2, 3, 4)).ndim // => 3
      * }}}
      */
    val ndim: Int = shape.length

    /** True if this is a 0-dimensional (scalar) NDArray.
      *
      * An array with one element but at least one axis is not a scalar.
      *
      * {{{
      * NDArray.scalar(5.0).isScalar // => true
      * NDArray.fromArray(Array(5.0)).isScalar // => false
      * }}}
      */
    def isScalar: Boolean = shape.length == 0

    /** Runtime element type of the backing store - `double` for a specialised `NDArray[Double]`, `java.lang.Object` for
      * one whose data got boxed into an `Object[]`.
      *
      * {{{
      * NDArray.fromArray(Array(1.0, 2.0)).elementClass == classOf[Double] // => true
      * }}}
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

    // Every NDArray is made by this constructor, so this is also what rejects a shape with too many elements.
    /** The number of elements: the product of `shape`, which is 1 for a scalar.
      *
      * For a view this is not the length of `data`.
      *
      * {{{
      * val a = NDArray.fromArray(Array(1, 2, 3, 4, 5))
      * a.slice(0, 1, 3).numel // => 2
      * a.slice(0, 1, 3).data.length // => 5
      * }}}
      */
    val numel: Int = shapeProduct(shape)

    /** Whether `data` holds exactly the elements of this array, in column-major order.
      *
      * False for a view of part of a longer array, even if its elements are adjacent. Any 1-D array with stride 1 that
      * covers its whole `data` is both column-major and row-major.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
      * a.isColMajor // => true
      * a.T.isColMajor // => false
      * a.slice(1, 0, 2).isColMajor // => false
      * }}}
      */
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

    /** Whether `data` holds exactly the elements of this array, in row-major order, with the last index varying
      * fastest.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
      * a.isRowMajor // => false
      * a.T.isRowMajor // => true
      * }}}
      */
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

    /** Whether `data` holds exactly the elements of this array, in either column-major or row-major order.
      *
      * The fastest path of most operations needs this. The in-place operators with a scalar, such as `a += 1.0`, throw
      * without it.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
      * a.T.isContiguous // => true
      * NDArray.zeros[Int](Array(2, 3, 4)).transpose(Array(1, 0, 2)).isContiguous // => false
      * a.slice(0, 0, 1).isContiguous // => false
      * }}}
      */
    def isContiguous: Boolean = isColMajor || isRowMajor

    /** A one-line description of the shape, strides and offset, for debugging. It does not show the elements.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
      * a.layout // => ndim: 2, shape: [2,3], strides: [1,2], offset: 0, data length: 6
      * }}}
      */
    def layout: String =
      s"ndim: $ndim, shape: [${shape.mkString(",")}], strides: [${strides.mkString(",")}], offset: $offset, data length: $dataLength"

    // `apply(mask)` is a member, with no `using` clause, because the compiler rewrites
    // `a(mask) += x` to `a(mask) = a(mask) + x` only for members. As an extension method it would not take part.

    /** The elements where `mask` is true, as a new 1-d array.
      *
      * They come in column-major order, whatever the layout of the array: down the first column, then the second. NumPy
      * would give them row by row. Transpose both the array and the mask for that order.
      *
      * {{{
      * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
      * a // => [[1, 2, 3], [4, 5, 6]]
      * val even = (a % 2) =:= 0
      * a(even) // => [4, 2, 6]
      * a.T(even.T) // => [2, 4, 6]
      * a(a > 6).shape // => [0]
      * a(even.T) // throws ShapeMismatchException
      * }}}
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
      * @param mask
      *   must have the shape of this array. It is not broadcast
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ
      */
    def apply(mask: NDArray[Boolean]): SelectedNDArray[A] = NDArrayBooleanIndexing.select(this, mask)

    // The same for selections by position, for as many axes as `a(i, j, k, l)` allows. With only `Range` and `::` the
    // result is a view, on which the in-place operators already do the right thing.

    /** Selects from a 1-d array, as a view: writing to it changes this array. An empty selection is a copy. */
    @targetName("slice1")
    def apply(s0: SliceExtender): NDArray[A] = ndarrayOps.select(this, Seq(s0))

    /** Selects from a 1-d array, where an `Array[Int]` picks any positions in any order, as a copy. The same as
      * `gather`, except that `v(Array(0, 2)) += x` changes `v`.
      *
      * {{{
      * val v = NDArray(Array(5.0, 6.0, 7.0), Array(3))
      * v(Array(2, 0)) // => [7.0, 5.0]
      * v(Array(0, 2)) += 10.0
      * v // => [15.0, 6.0, 17.0]
      * }}}
      *
      * To read one element by its coordinates, use `at`.
      */
    @targetName("select1")
    def apply(s0: RangeExtender): SelectedNDArray[A] = ndarrayOps.select(this, Seq(s0))

    /** Selects along each axis, as a view: writing to it changes this array. An empty selection is a copy. */
    @targetName("slice2")
    def apply(s0: SliceExtender, s1: SliceExtender): NDArray[A] = ndarrayOps.select(this, Seq(s0, s1))

    /** Selects along each axis, where an `Array[Int]` picks any positions in any order. The result is a copy, even if
      * they are consecutive.
      *
      * Still, `a(Array(0, 2), ::) += x` changes `a`, as do `-=`, `*=` and `/=`: see [[SelectedNDArray]]. A position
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

    @targetName("slice3")
    def apply(s0: SliceExtender, s1: SliceExtender, s2: SliceExtender): NDArray[A] =
      ndarrayOps.select(this, Seq(s0, s1, s2))

    @targetName("select3")
    def apply(s0: RangeExtender, s1: RangeExtender, s2: RangeExtender): SelectedNDArray[A] =
      ndarrayOps.select(this, Seq(s0, s1, s2))

    @targetName("slice4")
    def apply(s0: SliceExtender, s1: SliceExtender, s2: SliceExtender, s3: SliceExtender): NDArray[A] =
      ndarrayOps.select(this, Seq(s0, s1, s2, s3))

    @targetName("select4")
    def apply(s0: RangeExtender, s1: RangeExtender, s2: RangeExtender, s3: RangeExtender): SelectedNDArray[A] =
      ndarrayOps.select(this, Seq(s0, s1, s2, s3))

  end NDArray

  /** What `a(mask)` and `a(Array(0, 2), ::)` return: an ordinary `NDArray`, which is a copy of the selected elements.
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
    * It is a view only if what it was selected with has the type `RangeExtender`, and turns out to be a `Range` or
    * `::`.
    */
  opaque type SelectedNDArray[A] <: NDArray[A] = NDArray[A]

  private[vecxt] object SelectedNDArray:
    def apply[A](a: NDArray[A]): SelectedNDArray[A] = a
  end SelectedNDArray

  /** Factories for [[NDArray]].
    *
    * The `apply` overloads and [[fromArray]] wrap the array they are given without copying it. The others allocate. The
    * `shape` arguments are plain arrays, as in `NDArray.zeros[Double](Array(2, 3))`.
    */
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
    /** An NDArray with any strides and offset, sharing `data`.
      *
      * None of the arrays are copied, so do not change `shape` or `strides` afterwards. Writes to `data` are visible
      * here.
      *
      * {{{
      * val data = Array(1, 2, 3, 4, 5, 6)
      * NDArray(data, Array(2, 3), Array(3, 1)) // => [[1, 2, 3], [4, 5, 6]]
      * NDArray(data, Array(3), Array(-2), 5) // => [6, 4, 2]
      * NDArray(data, Array(2), Array(6)) // throws IndexOutOfBoundsException
      * }}}
      *
      * A stride of 0 repeats an element, as `broadcastTo` does. Strides that make several indices share an element are
      * accepted.
      *
      * @param strides
      *   how far one step along each axis moves through `data`: one entry for each entry of `shape`
      * @param offset
      *   the position in `data` of the first element
      * @throws vecxt.InvalidNDArray
      *   if `shape` and `strides` differ in length, or a dimension is not positive
      * @throws java.lang.IndexOutOfBoundsException
      *   if any element would fall outside `data`
      */
    def apply[A](
        data: Array[A],
        shape: Array[Int],
        strides: Array[Int],
        offset: Int = 0
    ): NDArray[A] =
      strideNDArrayCheck(data, shape, strides, offset)
      new NDArray(data, shape, strides, offset)
    end apply

    /** A 1-D array with no elements, of shape `[0]`.
      *
      * The other factories that take a shape reject dimensions of 0, except `NDArray(data, shape)`.
      *
      * {{{
      * NDArray.empty[Double]().shape // => [0]
      * NDArray.empty[Double]().sum // => 0.0
      * }}}
      */
    def empty[A]()(using ct: scala.reflect.ClassTag[A]): NDArray[A] =
      new NDArray(Array.empty[A], Array(0), Array(1), 0)

    // Convenience: column-major from data + shape
    /** An NDArray of the given shape, sharing `data`, whose elements are read in column-major order.
      *
      * Neither array is copied, so do not change `shape` afterwards. Writes to `data` are visible here.
      *
      * For data in row-major order, which is numpy's default, reverse the shape and transpose, or pass row-major
      * strides.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
      * a // => [[1, 3, 5], [2, 4, 6]]
      *
      * val rowMajor = NDArray(Array(1, 2, 3, 4, 5, 6), Array(3, 2)).T
      * rowMajor // => [[1, 2, 3], [4, 5, 6]]
      *
      * NDArray(Array(1, 2, 3), Array(2, 2)) // throws InvalidNDArray
      * }}}
      *
      * A dimension of 0 is allowed, for an empty array.
      *
      * @throws vecxt.InvalidNDArray
      *   if a dimension is negative, or the product of `shape` is not the length of `data`
      */
    def apply[A](
        data: Array[A],
        shape: Array[Int]
    ): NDArray[A] =
      dimNDArrayCheck(data, shape)
      new NDArray(data, shape, colMajorStrides(shape), 0)
    end apply

    // 1D from flat array
    /** A 1-D NDArray of all of `data`, without copying it.
      *
      * {{{
      * val data = Array(1.0, 2.0, 3.0)
      * val a = NDArray.fromArray(data)
      * data(0) = 10.0
      * a // => [10.0, 2.0, 3.0]
      * }}}
      */
    def fromArray[A](
        data: Array[A]
    ): NDArray[A] =
      new NDArray(data, Array(genericArray.length(data)), Array(1), 0)

    /** Create a 0-dimensional (scalar) NDArray holding a single value.
      *
      * Its shape is empty. Read the value back with `.scalar`.
      *
      * {{{
      * val s = NDArray.scalar(5.0)
      * s.ndim // => 0
      * s.numel // => 1
      * s.scalar // => 5.0
      * }}}
      */
    def scalar[A](value: A)(using ct: scala.reflect.ClassTag[A]): NDArray[A] =
      new NDArray(Array(value), Array.emptyIntArray, Array.emptyIntArray, 0)

    /** A new column-major array of the given shape, in which every element is zero.
      *
      * {{{
      * NDArray.zeros[Double](Array(2, 3)) // => [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
      * NDArray.zeros[Boolean](Array(2)) // => [false, false]
      * }}}
      *
      * `shape` is copied. An empty `shape` gives a scalar.
      *
      * @throws vecxt.InvalidNDArray
      *   if a dimension is not positive, or the product of `shape` does not fit in an `Int`
      */
    def zeros[A](
        shape: Array[Int]
    )(using oz: OneAndZero[A], ct: scala.reflect.ClassTag[A]): NDArray[A] =
      shapeCheck(shape)
      val n = shapeProduct(shape)
      val data = genericArray.filled[A](n, oz.zero)
      new NDArray(data, shape.clone(), colMajorStrides(shape), 0)
    end zeros

    /** A new column-major array of the given shape, in which every element is one. As [[zeros]] otherwise.
      *
      * {{{
      * NDArray.ones[Int](Array(2, 3)) // => [[1, 1, 1], [1, 1, 1]]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if a dimension is not positive, or the product of `shape` does not fit in an `Int`
      */
    def ones[A](
        shape: Array[Int]
    )(using oz: OneAndZero[A], ct: scala.reflect.ClassTag[A]): NDArray[A] =
      shapeCheck(shape)
      val n = shapeProduct(shape)
      val data = genericArray.filled[A](n, oz.one)
      new NDArray(data, shape.clone(), colMajorStrides(shape), 0)
    end ones

    /** A new column-major array of the given shape, in which every element is `value`. As [[zeros]] otherwise.
      *
      * `value` is evaluated once. If `A` is a mutable reference type, every element is the same object.
      *
      * {{{
      * NDArray.fill(Array(2, 2), 7.5) // => [[7.5, 7.5], [7.5, 7.5]]
      * NDArray.fill(Array(2, 0), 7.5) // throws InvalidNDArray
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if a dimension is not positive, or the product of `shape` does not fit in an `Int`
      */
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
    /** The shape of the array. This is `shape` itself and not a copy, so do not change it.
      *
      * {{{
      * NDArray.zeros[Double](Array(2, 3)).shapeArray // => [2, 3]
      * }}}
      */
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

  /** Column-major strides for `shape`, starting at 1. Each is the product of the dimensions before it. */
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

  /** How far one step along each axis of `shape` moves through the column-major result of reducing away `axis`: 0 along
    * `axis` itself, so everything on that axis lands on the same output element.
    */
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

  /** The number of elements in an array of this shape: the product of `shape`, which is 1 if it is empty.
    *
    * @throws vecxt.InvalidNDArray
    *   if a dimension is negative, or the product does not fit in an `Int`
    */
  private[vecxt] def shapeProduct(shape: Array[Int]): Int =
    var prod = 1
    var overflowed = false
    var i = 0
    while i < shape.length do
      val d = shape(i)
      if d < 0 then throw InvalidNDArray(s"Shape dimensions must not be negative, but shape($i) = $d")
      end if
      // Not thrown at once: a later dimension of 0 makes the product 0, whatever the order of the dimensions.
      if d != 0 && prod > Int.MaxValue / d then overflowed = true
      else prod *= d
      end if
      i += 1
    end while
    if overflowed && prod != 0 then
      throw InvalidNDArray(s"Shape [${shape.mkString(",")}] has more than ${Int.MaxValue} elements")
    end if
    prod
  end shapeProduct

end ndarray
