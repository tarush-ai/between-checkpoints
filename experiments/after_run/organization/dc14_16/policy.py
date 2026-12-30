"""Sampling dates and input folds used in the B2 gradient tests."""
seed=140016
late=(19680,23760)
published=(6480,11760,12000,19200,19680,23280,23760)
held=[2819,3765,18750,17817,26384,21236]
fits={"fit":[19680,23760],"fit2":[21240,29052,121250,129052]}
fresh=[5661,7169,16367,10827,22306,28349]
inputs={}
batches={"split":held+[11761],"split2":fresh}
for job,states in fits.items():
    for k in states:
        inputs["natural"+str(k)]=[job,"split"]
for k in (19680,23760,160,640,11760,129052,229901,338157):
    inputs["neighbor"+str(k)]=["split2"]+(["junction"+str(k)] if k>=19680 else [])
for k in (19680,23760,29052,129052):
    inputs["control"+str(k)]=["fit" if k in late else "fit2","natural"+str(k)]
inputs["pool"]=["natural19680","natural23760"]
inputs["pool2"]=list(k for k in inputs if k.startswith("natural"))
