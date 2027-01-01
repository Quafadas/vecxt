package vecxt

/** The zero and the one of an element type, which `Matrix.zeros`, `Matrix.ones` and `Matrix.eye` need.
  *
  * Instances exist for `Boolean` and for every type with a `Numeric`. Define one to use those factories with another
  * type. Since the factories find instances by themselves, importing this is only needed to define one or to ask for
  * one.
  *
  * {{{
  * import vecxt.OneAndZero
  *
  * final case class Cents(value: Long)
  * given OneAndZero[Cents] with
  *   def zero = Cents(0)
  *   def one = Cents(100)
  *
  * Matrix.eye[Cents](2) // => [[Cents(100), Cents(0)], [Cents(0), Cents(100)]]
  * }}}
  */
trait OneAndZero[A]:
  /** The value that fills the matrix outside its diagonal in `Matrix.eye`, and all of it in `Matrix.zeros`. */
  def zero: A

  /** The value on the diagonal in `Matrix.eye`, and everywhere in `Matrix.ones`. */
  def one: A
end OneAndZero

/** The instances for `Boolean` and for numeric types. */
object OneAndZero:
  /** For `Boolean`, zero is false and one is true.
    *
    * {{{
    * Matrix.eye[Boolean](2) // => [[true, false], [false, true]]
    * }}}
    */
  given OneAndZero[Boolean] with
    def zero: Boolean = false
    def one: Boolean = true
  end given

  /** For any type with a `Numeric`, which includes `Double`, `Float`, `Int`, `Long`, `BigInt` and `BigDecimal`, the
    * values are those of the `Numeric`.
    *
    * {{{
    * Matrix.ones[Int]((1, 3)) // => [[1, 1, 1]]
    * Matrix.eye[BigInt](2) // => [[1, 0], [0, 1]]
    * }}}
    */
  given [A](using n: Numeric[A]): OneAndZero[A] with
    def zero: A = n.zero
    def one: A = n.one
  end given
end OneAndZero
