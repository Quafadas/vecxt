package vecxt_re

object Retentions:
  opaque type Retention = Double

  object Retention:
    def apply(d: Double): Retention = d
  end Retention

  extension (x: Retention) def retention: Double = x
  end extension

  extension (loss: Double)
    def -(l: Retention): Double = loss - l
    def <(l: Retention): Boolean = loss < l
  end extension
end Retentions

object Limits:
  import Retentions.Retention
  opaque type Limit = Double

  object Limit:
    def apply(d: Double): Limit = d
  end Limit

  extension (x: Limit) def limit: Double = x
  end extension

  extension (in: Double)
    def >(l: Limit): Boolean = in > l
    def +(l: Retention): Double = in + l.retention

  end extension
end Limits
