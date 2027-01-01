package vecxt

/** Logic on masks, which are `Array[Boolean]`, as extension methods. Import `vecxt.all.*` to use them.
  *
  * A mask usually comes from comparing an array with a number, and goes to `mask`, which selects elements by it.
  *
  * {{{
  * val a = Array(4, 7, 1, 9)
  * val m = a > 3 && (a =:= 7).not
  * m // => [true, false, false, true]
  * a.mask(m) // => [4, 9]
  * }}}
  *
  * On JS and Native, `&&` and `||` are defined with the `Array[Double]` operations instead of here. The same import
  * brings them in.
  */
object BooleanArrays:

  extension (vec: Array[Boolean])

    /** Whether every element is true. An empty array gives `true`.
      *
      * {{{
      * Array(true, true).allTrue // => true
      * Array(true, false).allTrue // => false
      * Array.empty[Boolean].allTrue // => true
      * }}}
      */
    def allTrue = vec.forall(identity)

    /** Whether at least one element is true. An empty array gives `false`.
      *
      * {{{
      * Array(false, true).any // => true
      * Array(false, false).any // => false
      * Array.empty[Boolean].any // => false
      * }}}
      */
    def any: Boolean =
      var i = 0
      var any = false
      while i < vec.length && any == false do
        if vec(i) then any = true
        end if
        i += 1
      end while
      any
    end any

    /** The number of elements which are true.
      *
      * {{{
      * Array(true, false, true).trues // => 2
      * }}}
      */
    def trues: Int =
      var i = 0
      var sum = 0
      while i < vec.length do
        if vec(i) then sum += 1
        end if
        i += 1
      end while
      sum
    end trues

    /** Negates every element, into a new array.
      *
      * {{{
      * Array(true, false, true).not // => [false, true, false]
      * }}}
      */
    def not: Array[Boolean] =
      val result = new Array[Boolean](vec.length)
      var i = 0
      while i < vec.length do
        result(i) = !vec(i)
        i += 1
      end while
      result
    end not

    /** Negates every element, in place.
      *
      * {{{
      * val m = Array(true, false, true)
      * m.`not!`
      * m // => [false, true, false]
      * }}}
      */
    def `not!`: Unit =
      var i = 0
      while i < vec.length do
        vec(i) = !vec(i)
        i += 1
      end while
    end `not!`
  end extension
end BooleanArrays
