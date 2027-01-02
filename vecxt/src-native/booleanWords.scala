package vecxt

import scala.scalanative.unsafe.*

/** Element-wise `&&` / `||` for Native, eight elements at a time.
  *
  * A `Boolean` is one byte holding 0 or 1, so `&` / `|` on a 64-bit word combines eight of them. Unlike a loop using
  * `&&`, the time does not depend on how predictable the masks are.
  */
private[vecxt] object BooleanWords:

  /** `a && b`, element by element, as a new array as long as `a`.
    *
    * @throws java.lang.ArrayIndexOutOfBoundsException
    *   if `b` is shorter than `a`. Extra elements of a longer `b` are ignored.
    */
  def and(a: Array[Boolean], b: Array[Boolean]): Array[Boolean] = combine(a, b)(_ & _, _ & _)

  /** `a || b`, element by element, as a new array as long as `a`.
    *
    * @throws java.lang.ArrayIndexOutOfBoundsException
    *   if `b` is shorter than `a`. Extra elements of a longer `b` are ignored.
    */
  def or(a: Array[Boolean], b: Array[Boolean]): Array[Boolean] = combine(a, b)(_ | _, _ | _)

  /** Applies `words` to eight elements at a time, then `elements` to each of the rest. The two must agree. */
  private inline def combine(a: Array[Boolean], b: Array[Boolean])(
      inline words: (Long, Long) => Long,
      inline elements: (Boolean, Boolean) => Boolean
  ): Array[Boolean] =
    val n = a.length
    // The reads below are not bounds-checked. A longer `b` is accepted, as it always has been.
    if b.length < n then throw ArrayIndexOutOfBoundsException(s"Index ${b.length} out of bounds for length ${b.length}")
    end if
    val out = new Array[Boolean](n)
    var i = 0
    if n >= 8 then
      val pa = a.at(0).asInstanceOf[Ptr[Byte]]
      val pb = b.at(0).asInstanceOf[Ptr[Byte]]
      val po = out.at(0).asInstanceOf[Ptr[Byte]]
      while i <= n - 8 do
        !(po + i).asInstanceOf[Ptr[Long]] = words(!(pa + i).asInstanceOf[Ptr[Long]], !(pb + i).asInstanceOf[Ptr[Long]])
        i += 8
      end while
    end if
    while i < n do
      out(i) = elements(a(i), b(i))
      i += 1
    end while
    out
  end combine
end BooleanWords
