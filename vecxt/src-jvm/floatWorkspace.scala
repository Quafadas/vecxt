package vecxt

/** The size of a LAPACK workspace, from the `Float` which a single precision workspace query gives.
  *
  * A `Float` cannot hold every integer above 2^24, so the answer may have been rounded down. The next one up is enough.
  *
  * LAPACK reports the best size in the first element of the workspace, when it is called with a length of -1. A query
  * for `Double` needs no such care, because a `Double` holds every `Int` exactly.
  *
  * @param reported
  *   the first element of the workspace after the query, which was not rounded down by more than one step of `Float`
  * @return
  *   at least 1, and at least the size that LAPACK asked for. Normally it is one more than that.
  */
private[vecxt] def workspaceSize(reported: Float): Int =
  Math.max(1, Math.ceil(Math.nextUp(reported).toDouble).toInt)
