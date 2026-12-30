from vector import *

m = Decoder(29052)
for style in [0, 1, 2]:
    for j in [0, 1, 2]:
        qual, trials = screen(m, j, style)
        print(style, j, qual, trials[0][:4], flush=True)
        write(f"fv_{style}_{j}", [qual, trials])
