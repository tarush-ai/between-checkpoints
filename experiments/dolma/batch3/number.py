from grammar import *

pairs = [
    v.split("/")
    for v in "alumna/alumnae alumnus/alumni addendum/addenda memorandum/memoranda symposium/symposia aquarium/aquaria stratum/strata millennium/millennia spectrum/spectra stadium/stadia forum/fora appendix/appendices vortex/vortices codex/codices apex/apices bacterium/bacteria stimulus/stimuli ovum/ova vertebra/vertebrae nebula/nebulae alga/algae octopus/octopuses hippopotamus/hippopotami bronchus/bronchi nucleus/nuclei synopsis/synopses neurosis/neuroses emphasis/emphases paralysis/paralyses dissertation/dissertations oasis/oases ellipsis/ellipses metamorphosis/metamorphoses prosthesis/prostheses".split()
]
pairs = [
    p for p in pairs if tuple(p) not in irr and p[0] not in ["dissertation", "octopus"]
]
regular2 = [(v, v + "s") for v in load("final_lock")[1]]
for step in [29052, 29042]:
    m = Decoder(step)
    res = [
        [morph(m, w, fmt, k) for w in [regular2, pairs]]
        for fmt, k in [
            ("Here we see the {}", (20695, -1)),
            ("Maybe the {} inside the building", load("syntax_lock")),
        ]
    ]
    print(step, res)
    write("number" + str(step), res)
