package vecxt

/** Formatting arrays as text. Import `vecxt.all.*` to use it. */
object arrayUtil:

  /** The elements as text, in square brackets and separated by commas, without spaces.
    *
    * It returns the text, and does not print it. The overloads for each element type give the same result.
    *
    * {{{
    * Array("a", "b").printArr // => [a,b]
    * }}}
    *
    * Caveat: an array inside the array is not expanded, so it appears as its type and hash code.
    */
  extension [A](d: Array[A]) def printArr: String = d.mkString("[", ",", "]")
  end extension

  // Concrete overloads (vecxt/issues/105, check C6a): a concretely-typed receiver resolves `.mkString`
  // through Predef's type-specific wrap (wrapDoubleArray etc.) instead of the generic fallback.
  /** The elements as text, in square brackets and separated by commas.
    *
    * {{{
    * Array(1.5, 2.0).printArr // => [1.5,2.0]
    * }}}
    */
  extension (d: Array[Double]) def printArr: String = d.mkString("[", ",", "]")
  end extension

  /** The elements as text, in square brackets and separated by commas.
    *
    * {{{
    * Array(0.5f, 2.0f).printArr // => [0.5,2.0]
    * }}}
    */
  extension (d: Array[Float]) def printArr: String = d.mkString("[", ",", "]")
  end extension

  /** The elements as text, in square brackets and separated by commas.
    *
    * {{{
    * Array(1, 2, 3).printArr // => [1,2,3]
    * }}}
    */
  extension (d: Array[Int]) def printArr: String = d.mkString("[", ",", "]")
  end extension

  /** The elements as text, in square brackets and separated by commas.
    *
    * {{{
    * Array(1L, 2L).printArr // => [1,2]
    * }}}
    */
  extension (d: Array[Long]) def printArr: String = d.mkString("[", ",", "]")
  end extension

  /** The elements as text, in square brackets and separated by commas.
    *
    * {{{
    * Array(true, false).printArr // => [true,false]
    * }}}
    */
  extension (d: Array[Boolean]) def printArr: String = d.mkString("[", ",", "]")
  end extension

end arrayUtil
