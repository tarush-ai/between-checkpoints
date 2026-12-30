"""Apply the original competing encodings to one state of the 240-site panel."""
import sys
import torch
import mcells
import precision

data = torch.load(sys.argv[1], map_location="cuda", weights_only=True)
mask = data["eligible"]
assert mask.shape == (16, 1536) and mask.sum() == 23521
precision.set_population(mask)
mcells.set_population(precision.ids)
lex, copy = data["D"], data["C"]
assert lex.shape == (64, 23521) and copy.shape == (32, 23521)
assert lex.dtype == copy.dtype == torch.float32
lex, copy = lex.double(), copy.double()
result = {"precision": precision.ranked(precision.paired(lex, copy))}
if "basis" in data:
    result["codes"] = mcells.choose(mcells.codes(lex, copy, data["basis"].double()))
torch.save(result, "ranking.pt")
