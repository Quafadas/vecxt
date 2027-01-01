package vecxt

/** Thrown when two arrays, or an array and a matrix, do not have the lengths that an operation needs.
  *
  * {{{
  * val a = Array(1.0, 2.0)
  * val b = Array(1.0, 2.0, 3.0)
  * a + b // throws VectorDimensionMismatch
  *
  * val message = try { a + b; "" } catch { case e: vecxt.VectorDimensionMismatch => e.getMessage }
  * message // => Expected Vector dimensions to match. First dimension was : 3, second was : 2 .
  * }}}
  *
  * Caveat: as the example shows, the message currently gives the two lengths the wrong way round. It calls the second
  * length the first, and the first the second.
  *
  * @param givenDimension
  *   the length of the first array
  * @param requiredDimension
  *   the length of the second array, or the length that was needed
  */
case class VectorDimensionMismatch(givenDimension: Int, requiredDimension: Int)
    extends Exception(
      s"Expected Vector dimensions to match. First dimension was : $requiredDimension, second was : $givenDimension ."
    )

/** Checks that an array has the length that an operation needs, and throws [[VectorDimensionMismatch]] if not. */
protected[vecxt] object dimCheckLen:
  /** Throws unless `a` has `b` elements. */
  inline def apply[A](a: Array[A], b: Int) =
    if a.length != b then throw VectorDimensionMismatch(a.length, b)
end dimCheckLen

/** Checks that an index is inside an array. Out of bounds access to an array is undefined behaviour in Scala.js, so it
  * may not fail on its own.
  *
  * Nothing in the library calls this at present, and there is no counterpart on the JVM or Native.
  */
protected[vecxt] object indexCheck:
  /** Throws `IndexOutOfBoundsException` unless `idx` is at least 0 and less than the length of `a`. */
  def apply[A](a: Array[Double], idx: Int) =
    if !(idx < a.length && idx >= 0) then
      throw java.lang.IndexOutOfBoundsException(s"Array of length : ${a.length} cannot be indexed at $idx")
end indexCheck

/** Checks that two arrays have the same length, and throws [[VectorDimensionMismatch]] if not. Elementwise operations
  * call it before they start, so a mismatch leaves their arguments unchanged.
  *
  * The version is chosen by the element types. They all do the same.
  */
protected[vecxt] object dimCheck:
  /** The check for an `Array[Double]` and a JavaScript array. */
  def apply[A](a: Array[Double], b: scala.scalajs.js.Array[A]) =
    if a.length != b.length then throw VectorDimensionMismatch(a.length, b.length)

  /** The check for an array of any element type and its mask. */
  inline def apply[A](a: Array[A], b: Array[Boolean]) =
    if a.length != b.length then throw VectorDimensionMismatch(a.length, b.length)

  /** The check for two `Array[Double]`. */
  def apply(a: Array[Double], b: Array[Double]) =
    if a.length != b.length then throw VectorDimensionMismatch(a.length, b.length)

  /** The check for two `Array[Int]`. */
  def apply(a: Array[Int], b: Array[Int]) =
    if a.length != b.length then throw VectorDimensionMismatch(a.length, b.length)

  /** The check for an `Array[Double]` and its mask. */
  def apply(a: Array[Double], b: Array[Boolean]) =
    if a.length != b.length then throw VectorDimensionMismatch(a.length, b.length)

  /** The check for an `Array[Int]` and its mask. */
  def apply(a: Array[Int], b: Array[Boolean]) =
    if a.length != b.length then throw VectorDimensionMismatch(a.length, b.length)

  /** The check for two `Array[Float]`. */
  def apply(a: Array[Float], b: Array[Float]) =
    if a.length != b.length then throw VectorDimensionMismatch(a.length, b.length)

  /** The check for an `Array[Float]` and its mask. */
  def apply(a: Array[Float], b: Array[Boolean]) =
    if a.length != b.length then throw VectorDimensionMismatch(a.length, b.length)

end dimCheck
