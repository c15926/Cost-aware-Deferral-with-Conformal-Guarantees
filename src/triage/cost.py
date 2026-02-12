
from dataclasses import dataclass
@dataclass
class CostMatrix:
    fn: float = 10.0
    fp: float = 1.0
    defer: float = 2.0
