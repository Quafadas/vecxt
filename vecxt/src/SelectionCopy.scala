package vecxt

/** For the overloads which stop in-place operators compiling on a selection: see `vecxt.ndarray.SelectedNDArray`. */
object SelectionCopy:
  /** The error for an in-place operator on a selection which was given a name, where the compiler gets to report it. */
  inline val InPlace =
    "This selection may be a copy, so this would not change the original. Write a(selection) += x in one expression, or give the copy the type NDArray or Matrix."

  /** The error for an in-place method, such as `` `exp!` ``, on a selection which may be a copy. */
  inline val InPlaceMethod =
    "This selection may be a copy, so this may not change the original. To change the original, assign the result: a(selection) = a(selection).exp. To run it on the selection anyway, give that the type Matrix or NDArray first."

  /** No value has this type. An in-place operator that takes only one type of argument needs a second overload for
    * selections, taking a `Nowhere`. With only one, the compiler would choose it for its receiver, and report
    * [[InPlace]] instead of rewriting the assignment.
    */
  sealed trait Nowhere
end SelectionCopy
