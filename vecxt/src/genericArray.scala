package vecxt

import scala.reflect.ClassTag

/** Length and constant-fill for an array whose element type is abstract, without the stdlib's boxing paths.
  *
  * {{{
  * import scala.reflect.ClassTag
  *
  * // In generic code like this, `xs.length` and `Array.fill` would go through the slower paths.
  * def like[A: ClassTag](xs: Array[A], value: A): Array[A] =
  *   vecxt.genericArray.filled(vecxt.genericArray.length(xs), value)
  *
  * like(Array(1.0, 2.0, 3.0), 0.5) // => [0.5, 0.5, 0.5]
  * }}}
  *
  * Exists because the two obvious spellings are both wrong, in ways bytecode check C6b (vecxt/issues/105) was written
  * to catch:
  *
  *   - `arr.size` goes through `ArrayOps.size$extension`, whose body is `ScalaRunTime.array_length` — on a *concrete*
  *     `Array[Double]` too, where `arr.length` is a single `arraylength` instruction. On an abstract `Array[A]`,
  *     `arr.length` compiles to `array_length` directly, which C6a reports; `.size` calls the very same thing one frame
  *     down, where C6a cannot see it.
  *   - `Array.fill(n)(x)` takes `x` by name, so it allocates a `Function0` and writes every element through
  *     `ScalaRunTime.array_update`, boxing each one.
  *
  * Both methods here type-test the array once and then do primitive work on the concrete branch. They are for code that
  * really is generic (the `Matrix` / `NDArray` constructors). Where the element type is known, write `arr.length` and
  * `new Array[T](n)` + `java.util.Arrays.fill` directly instead.
  *
  * Deliberately not `inline`: there is no closure, constant or concrete type for inlining to recover — the type is
  * recovered at runtime, once per call — so inlining would only spend the caller's bytecode budget.
  *
  * The nine cases are exhaustive over JVM array types: `Array[AnyRef]` covers every reference element type.
  */
object genericArray:

  /** The number of elements of an array of any type.
    *
    * {{{
    * vecxt.genericArray.length(Array(1.0, 2.0, 3.0)) // => 3
    * vecxt.genericArray.length(Array("a", "b")) // => 2
    * vecxt.genericArray.length(null) // throws NullPointerException
    * }}}
    *
    * @throws java.lang.NullPointerException
    *   if `arr` is null
    */
  def length(arr: Array[?]): Int =
    (arr: Any) match
      case a: Array[Double]  => a.length
      case a: Array[Float]   => a.length
      case a: Array[Int]     => a.length
      case a: Array[Long]    => a.length
      case a: Array[Boolean] => a.length
      case a: Array[Byte]    => a.length
      case a: Array[Short]   => a.length
      case a: Array[Char]    => a.length
      case a: Array[AnyRef]  => a.length
      case null              => throw new NullPointerException("array is null")
      case other             => throw new IllegalArgumentException(s"not an array: ${other.getClass}")
  end length

  /** A new `Array[A]` of length `n` with every element `value`. Equivalent to `Array.fill(n)(value)` for a value that
    * is evaluated once, so if `A` is a mutable reference type, every element is the same object.
    *
    * {{{
    * vecxt.genericArray.filled(3, 1.5) // => [1.5, 1.5, 1.5]
    * vecxt.genericArray.filled(2, "a") // => [a, a]
    * }}}
    *
    * A negative `n` throws `NegativeArraySizeException`, except on JS, where it is undefined behaviour. `Array.fill`
    * gives an empty array for it instead.
    */
  def filled[A](n: Int, value: A)(using ct: ClassTag[A]): Array[A] =
    val out = ct.newArray(n)
    (out: Any) match
      case a: Array[Double]  => java.util.Arrays.fill(a, value.asInstanceOf[Double])
      case a: Array[Float]   => java.util.Arrays.fill(a, value.asInstanceOf[Float])
      case a: Array[Int]     => java.util.Arrays.fill(a, value.asInstanceOf[Int])
      case a: Array[Long]    => java.util.Arrays.fill(a, value.asInstanceOf[Long])
      case a: Array[Boolean] => java.util.Arrays.fill(a, value.asInstanceOf[Boolean])
      case a: Array[Byte]    => java.util.Arrays.fill(a, value.asInstanceOf[Byte])
      case a: Array[Short]   => java.util.Arrays.fill(a, value.asInstanceOf[Short])
      case a: Array[Char]    => java.util.Arrays.fill(a, value.asInstanceOf[Char])
      case a: Array[AnyRef]  => java.util.Arrays.fill(a, value.asInstanceOf[AnyRef])
      case _                 => throw new IllegalStateException(s"ClassTag $ct did not produce an array")
    end match
    out
  end filled

end genericArray
