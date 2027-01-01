package vecxt

import scala.quoted.*

import vecxt.ndarray.NDArray

/** Evidence that `A` is the type of one element, and not what the compiler infers for two values that do not match.
  *
  * With a parameter list `(x: A, y: A)` alone, the compiler accepts any two values: 1.0 and 2 have `A = Double | Int`,
  * and an `NDArray[Double]` and an `NDArray[Float]` have an `NDArray` of an unknown type. Asking for this evidence
  * makes both a compile error. It exists for every `A` but a union type and an `NDArray`.
  */
sealed trait SingleValueType[A]

object SingleValueType:

  /** The only instance, for every `A`. Public because the given is expanded in the code of the caller. */
  object Instance extends SingleValueType[Any]

  inline given [A]: SingleValueType[A] = ${ check[A] }

  private def check[A: Type](using Quotes): Expr[SingleValueType[A]] =
    import quotes.reflect.*
    val tpe = TypeRepr.of[A].dealias
    val mixed = tpe match
      case OrType(_, _) => true
      case _            => tpe <:< TypeRepr.of[NDArray[?]]
    if mixed then
      report.errorAndAbort(
        "where needs values of the same type. Write a number with exactly the element type of the array, such as 0.0 " +
          "and not 0 for an NDArray[Double]. Two arrays must have the same element type."
      )
    else '{ Instance.asInstanceOf[SingleValueType[A]] }
    end if
  end check

end SingleValueType
